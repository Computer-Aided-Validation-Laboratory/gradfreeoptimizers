"""Runs a Python objective on several cores, using worker processes.

A Python interpreter runs Python code on only one core at a time, because of
its global interpreter lock (GIL). To evaluate a Python objective on several
cores, this module starts several processes, the workers, each with its own
interpreter.

The swarm is stored in shared memory, which all processes can access directly.
A run has these steps:

1. The main program allocates the shared memory, and C++ writes the settings and
   the initial swarm to it. Every worker gets the name of the memory and a copy
   of the objective.
2. Every worker runs the optimization loop in C++. It takes a group of
   particles, moves them, evaluates them with its copy of the objective and
   stores the values, until no particles are left in this iteration. The last
   worker to finish updates the global best, and all continue with the next
   iteration.
3. The main program waits for all workers and reads the result from the shared
   memory.

The C++ part is in src/pso/pso_workers.hpp, which also explains how the workers
are synchronized. At the moment only the particle swarm optimizer uses workers.

Processes are kept alive and reused, in one pool per number of workers, so only
the first run has to wait for them to start.

The objective is copied with cloudpickle, including the variables and functions
it uses. This also works for lambdas, and scripts do not need an
``if __name__ == "__main__":`` guard. Objects that cannot be copied, like open
files, must be created in a separate module that the objective imports.
"""

import atexit
import math
import pickle
import signal
import sys
import threading
import traceback
from collections.abc import Callable
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from multiprocessing.context import SpawnProcess
from multiprocessing.shared_memory import SharedMemory
from types import ModuleType

import cloudpickle
import numpy as np

from gfo import _pso
from gfo.constants.worker_constants import (
    ABORT_ANSWER_TIMEOUT_S,
    POINTS_PER_CALL_NOT_VECTORIZED,
    PROCESS_EXIT_TIMEOUT_S,
)

Objective = Callable[[np.ndarray], float] | Callable[[np.ndarray], np.ndarray]
# Message of a worker after a run: None if it succeeded, otherwise the error and its
# traceback. The result of the run is in the shared memory.
Answer = tuple[BaseException, str] | None


class WorkerError(Exception):
    """Contains the traceback of an error that was raised in a worker process.

    It is set as the cause of the error that the main program raises, so the
    user sees where in the objective the error happened.
    """


def run_worker_process(connection: Connection) -> None:
    """Main function of a worker process.

    Waits for a run from the main program, takes part in it, reports back and
    waits for the next run. Ends when the main program closes the connection.

    The main program sends a tuple ``(name of the shared memory, pickled
    objective, vectorized)``. The worker answers with an ``Answer``. If a worker
    fails, it first marks the run as aborted in the shared memory, so that the
    other workers stop as well.

    Inputs
    ------
    connection : Connection
        This worker's end of the pipe to the main program.
    """
    # Ctrl+C is sent to all processes. Ignore it here: the main program handles it and
    # stops the workers through the shared memory.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Speeds up objectives with large temporary arrays (only has an effect on Linux).
    _pso.keep_freed_memory()

    while True:
        # 1. Wait for the next run. An error means that the main program has closed the
        #    connection or has ended.
        try:
            name, payload, vectorized = connection.recv()
        except (EOFError, OSError):
            return

        # 2. Open the shared memory of the run.
        memory = SharedMemory(name=name)
        answer: Answer = None
        try:
            # 3. Unpickle the objective. If this fails, stop the other workers, which
            #    would otherwise wait for this one forever.
            try:
                objective: Objective = pickle.loads(payload)
            except Exception:
                _pso.abort_worker_run(memory.buf)
                raise
            # 4. Run the optimization loop in C++, until the run is finished or aborted.
            #    If the objective raises an error, C++ stops the other workers.
            _pso.run_worker(memory.buf, objective, vectorized)
        except Exception as exc:
            # Report the error to the main program, and stay available for further runs.
            answer = (exc, traceback.format_exc())
        finally:
            memory.close()

        # 5. Report back. Some exceptions can be pickled but not unpickled, so test both
        #    here and send a RuntimeError with the same text for those.
        try:
            report: bytes = cloudpickle.dumps(answer)
            pickle.loads(report)
        except Exception:
            report = pickle.dumps((RuntimeError(repr(answer[0])), answer[1]))
        connection.send_bytes(report)


class WorkerPool:
    """A fixed number of worker processes that can be used for many runs.

    Attributes
    ----------
    connections : list of Connection
        Connection to each worker (the main program's end of the pipe).
    processes : list of SpawnProcess
        The worker processes, in the same order.
    """

    __slots__ = ("connections", "processes")

    def __init__(self, n_workers: int) -> None:
        """Start ``n_workers`` processes."""
        # "spawn" starts a new interpreter for every process. The alternative, "fork",
        # copies the main program including its locks, which can cause deadlocks.
        context = get_context("spawn")
        self.connections: list[Connection] = []
        self.processes: list[SpawnProcess] = []

        # multiprocessing normally imports the user's script in every new process, which
        # would run the script again. The workers do not need it, because the objective
        # is sent to them, so replace the main module with an empty one while they
        # start.
        script = sys.modules["__main__"]
        sys.modules["__main__"] = ModuleType("__main__")
        try:
            for _ in range(n_workers):
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=run_worker_process, args=(theirs,), daemon=True
                )
                process.start()
                # Only the worker uses this end. Closing it here lets both sides notice
                # when the other one is gone.
                theirs.close()
                self.connections.append(ours)
                self.processes.append(process)
        finally:
            sys.modules["__main__"] = script

    def run_pso(
        self,
        objective: Objective,
        d: int,
        lo: list[float],
        hi: list[float],
        settings: _pso.PSOSettings,
        points_per_group: int,
        threads_per_worker: int,
        *,
        vectorized: bool,
    ) -> _pso.PSOResult:
        """Run one particle swarm optimization on all workers of the pool.

        Allocates the shared memory, sends the run to the workers, waits for
        them and reads the result. The shared memory is always freed, and after
        an error the pool is closed.

        Inputs
        ------
        objective : callable
            Objective to minimize. Every worker gets a copy.
        d : int
            Number of dimensions.
        lo, hi : list of float
            Bounds, one entry per dimension.
        settings : _pso.PSOSettings
            Settings of the run.
        points_per_group : int
            Number of particles a worker takes at once.
        threads_per_worker : int
            Number of C++ threads that move the particles in each worker.
        vectorized : bool
            Whether the objective takes many points per call.

        Returns
        -------
        _pso.PSOResult
            The same result as a serial run with the same settings.

        Raises
        ------
        Exception
            The error raised by the objective, with the worker's traceback as its
            cause, or a RuntimeError if a worker process ended unexpectedly.
        """
        payload: bytes = cloudpickle.dumps(objective)
        n_workers: int = len(self.processes)
        size: int = _pso.worker_memory_size(settings, d, n_workers)
        memory = SharedMemory(create=True, size=size)
        try:
            # Calls prepare_run in src/pso/pso_workers.hpp.
            _pso.prepare_worker_run(
                memory.buf,
                d,
                lo,
                hi,
                settings,
                n_workers,
                threads_per_worker,
                points_per_group,
            )
            try:
                # Start the run: the workers are waiting for this message in
                # run_worker_process.
                for connection in self.connections:
                    connection.send((memory.name, payload, vectorized))
                self.wait_for_workers(memory)
            except BaseException:
                # Some workers may still be busy or have unread answers, so the pool
                # cannot be used for another run.
                _pso.abort_worker_run(memory.buf)
                self.close()
                raise
            # Calls collect_run in src/pso/pso_workers.hpp.
            return _pso.collect_worker_run(memory.buf)
        finally:
            memory.close()
            memory.unlink()

    def wait_for_workers(self, memory: SharedMemory) -> None:
        """Wait until all workers have answered, and stop them after an error.

        An error is an answer that contains one, a worker process that has
        ended, or Ctrl+C. After the first error the run is marked as aborted, so
        the other workers stop before their next group, and their answers are
        collected. A worker in a long call of the objective cannot react, so the
        remaining workers are given up if no answer arrives within
        ``ABORT_ANSWER_TIMEOUT_S`` seconds.

        Inputs
        ------
        memory : SharedMemory
            Shared memory of the run.

        Raises
        ------
        BaseException
            The first error: the one raised by the objective, a RuntimeError if
            a worker process ended, or KeyboardInterrupt.
        """
        # Workers that have not answered yet, as connection -> process.
        waiting = dict(zip(self.connections, self.processes, strict=True))
        error: BaseException | None = None
        while waiting:
            # 1. Wait until an answer arrives or a process ends (which sets its
            #    sentinel). There is no time limit unless an error has occurred.
            timeout: float | None = None if error is None else ABORT_ANSWER_TIMEOUT_S
            try:
                sentinels = [process.sentinel for process in waiting.values()]
                ready = wait([*waiting, *sentinels], timeout)
            except KeyboardInterrupt as exc:
                error = exc
                _pso.abort_worker_run(memory.buf)
                continue
            # Time limit reached after an error: give up on the remaining workers.
            if not ready:
                break

            # 2. Check every worker that has not answered yet.
            for connection, process in list(waiting.items()):
                failure: BaseException | None = None
                answer: Answer = None
                is_dead: bool = False
                # The connection of an ended process raises EOFError in recv_bytes on
                # Linux, and BrokenPipeError (an OSError) in poll on Windows.
                try:
                    has_answer: bool = connection.poll()
                    if has_answer:
                        answer = pickle.loads(connection.recv_bytes())
                    else:
                        is_dead = not process.is_alive()
                except (EOFError, OSError):
                    has_answer = False
                    is_dead = True
                # Still running.
                if not has_answer and not is_dead:
                    continue
                if is_dead:
                    # The exit code may only be available a moment later.
                    process.join(PROCESS_EXIT_TIMEOUT_S)
                    failure = RuntimeError(
                        f"A worker process died (exit code {process.exitcode}). "
                        "The objective may have crashed or ended it, or the "
                        "system ran out of memory."
                    )
                elif answer is not None:
                    # Error in the objective: attach the worker's traceback as its
                    # cause.
                    failure = answer[0]
                    failure.__cause__ = WorkerError(answer[1])
                # 3. This worker is done. After a failure stop the others. Only the
                #    first error is kept, because it often causes the later ones.
                del waiting[connection]
                if failure is not None:
                    _pso.abort_worker_run(memory.buf)
                    error = error or failure
        if error is not None:
            raise error

    def close(self) -> None:
        """Stop the worker processes and remove the pool from ``WORKER_POOLS``.

        Waits up to ``PROCESS_EXIT_TIMEOUT_S`` seconds for each process to end.
        """
        for connection in self.connections:
            connection.close()
        for process in self.processes:
            process.terminate()
            process.join(PROCESS_EXIT_TIMEOUT_S)
        WORKER_POOLS.pop(len(self.processes), None)


# Running pools by number of workers. They are kept between runs, because starting
# processes is slow.
WORKER_POOLS: dict[int, WorkerPool] = {}

# A pool can only handle one run at a time. Runs started from several threads wait for
# each other.
RUN_LOCK = threading.Lock()


def get_worker_pool(n_workers: int) -> WorkerPool:
    """Return a pool with ``n_workers`` processes, starting it if necessary.

    A pool in which a process has ended is replaced by a new one.
    """
    pool: WorkerPool | None = WORKER_POOLS.get(n_workers)
    if pool is not None and not all(p.is_alive() for p in pool.processes):
        pool.close()
        pool = None
    if pool is None:
        pool = WorkerPool(n_workers)
        WORKER_POOLS[n_workers] = pool
    return pool


def close_worker_pools() -> None:
    """Stop all worker processes. Called automatically when Python exits."""
    for pool in list(WORKER_POOLS.values()):
        pool.close()


atexit.register(close_worker_pools)


def run_pso_with_workers(
    objective: Objective,
    d: int,
    lo: list[float],
    hi: list[float],
    settings: _pso.PSOSettings,
    n_workers: int,
    threads_per_worker: int,
    groups_per_worker: int,
    *,
    vectorized: bool,
) -> _pso.PSOResult:
    """Run one particle swarm optimization on ``n_workers`` processes.

    A vectorized objective is called with groups of points: the particles that
    move at the same time (one swarm, or all swarms with ``parallel_swarms``)
    are split into about ``n_workers * groups_per_worker`` equal groups, and the
    last one may be smaller. An objective that takes one point is called once per
    particle.

    Inputs
    ------
    objective : callable
        Objective to minimize. It must be possible to copy it with cloudpickle.
    d : int
        Number of dimensions.
    lo, hi : list of float
        Bounds, one entry per dimension.
    settings : _pso.PSOSettings
        Settings of the run.
    n_workers : int
        Number of worker processes.
    threads_per_worker : int
        Number of C++ threads that move the particles in each worker. Must be 1
        if the objective is not vectorized.
    groups_per_worker : int
        Number of groups per worker. Only used for vectorized objectives.
    vectorized : bool
        Whether the objective takes many points per call.

    Returns
    -------
    _pso.PSOResult
        The same result as a serial run with the same settings.
    """
    points_per_group: int = POINTS_PER_CALL_NOT_VECTORIZED
    if vectorized:
        points_per_group = math.ceil(
            _pso.count_turn_particles(settings, d) / (n_workers * groups_per_worker)
        )
    with RUN_LOCK:
        return get_worker_pool(n_workers).run_pso(
            objective,
            d,
            lo,
            hi,
            settings,
            points_per_group,
            threads_per_worker,
            vectorized=vectorized,
        )
