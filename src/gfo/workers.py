"""Worker processes that evaluate a Python objective on several cores.

One Python interpreter runs Python code on only one core at a time (the GIL).
So a Python objective can only use several cores if every core has its own
interpreter, that is its own process: a worker.

How a run works:

1. The main program creates one block of shared memory, and C++ writes the
   settings and the starting population into it. Every worker gets the name
   of the block and a pickled copy of the objective.
2. Every worker attaches to the block and runs the algorithm's loop on it in
   C++. It takes the next free group of points, updates them, evaluates them
   with its copy of the objective and stores the results, until no group is
   left. A shared counter hands out the groups, so a fast worker just takes
   more of them. At the end of an iteration the workers wait for each other,
   and the last one to arrive does the part that needs every result.
3. When every worker has answered, the main program reads the result from the
   block.

A worker may also move the points of its group on several C++ threads
(nested parallelism, ``threads_per_worker``). The objective call stays on the
worker's own thread, because a process has one Python interpreter.

Only the block's name, the objective and the answers travel between processes:
the population stays in the shared block. The processes stay alive between
runs (one pool per number of workers), so only the first run pays for
starting them.

The objective is sent as code, with everything it uses (cloudpickle), and the
workers never import the user's script. So a script needs no
``if __name__ == "__main__":``, and lambdas work too. An objective defined in the
script must not use something that cannot be copied, like an open file. If it
does, move it to its own module: the workers import that.

At the moment only the particle swarm optimizer runs on workers: the loop of
step 2 is ``pso_workers::run_worker`` in src/pso/pso_workers.hpp.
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
# What a worker sends back when it is done with a run: None if all went well, else
# (error, traceback). Not the result of the run: the workers write that into the
# shared memory, and the main program reads it there (collect_worker_run).
Answer = tuple[BaseException, str] | None


class WorkerError(Exception):
    """The traceback of an error raised inside a worker process.

    Attached as the cause of the error the main program raises, so the user
    sees where in their objective the error happened.
    """


def run_worker_process(connection: Connection) -> None:
    """Entry point of a worker process: take part in every run it is sent.

    The process waits for a message from the main program, takes part in that
    run, answers, and waits for the next one. It ends when the main program
    closes the connection (or exits).

    A message is ``(name of the shared memory block, pickled objective, whether
    the objective is vectorized)``. The answer is ``None`` if the run finished
    or was stopped by someone else, or ``(error, traceback text)`` if this
    worker failed. A failing worker first marks the run as aborted in the
    shared block, so the other workers stop instead of waiting for it.

    Inputs
    ------
    connection : Connection
        This worker's end of the pipe to the main program.
    """
    # Ctrl+C reaches every process. Only the main program reacts to it: it tells the
    # workers to stop through the shared memory.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Reuse the memory of numpy's temporary arrays between calls (Linux only).
    _pso.keep_freed_memory()

    while True:
        # 1. Wait for the next run. Sleeps until a message arrives, so an idle worker
        #    uses no CPU. An error means the main program closed the pipe or is gone.
        try:
            name, payload, vectorized = connection.recv()
        except (EOFError, OSError):
            return

        # 2. Attach to the shared memory of this run. Nothing is copied: every worker
        #    sees the same swarm.
        memory = SharedMemory(name=name)
        answer: Answer = None
        try:
            # 3. Rebuild the user's objective in this process. If that fails, stop the
            #    other workers, or they would wait for this one forever.
            try:
                objective: Objective = pickle.loads(payload)
            except Exception:
                _pso.abort_worker_run(memory.buf)
                raise
            # 4. The whole PSO loop, in C++ (run_worker in src/pso/pso_workers.hpp).
            #    Returns when the run is finished or aborted. If the objective raises,
            #    it stops the other workers itself.
            _pso.run_worker(memory.buf, objective, vectorized)
        except Exception as exc:
            # Keep the error for the main program. This process stays alive.
            answer = (exc, traceback.format_exc())
        finally:
            memory.close()

        # 5. Tell the main program how it went. The result itself is already in the
        #    shared memory. Some errors cannot be rebuilt from their pickled form:
        #    try it here, and send only the text of those.
        try:
            report: bytes = cloudpickle.dumps(answer)
            pickle.loads(report)
        except Exception:
            report = pickle.dumps((RuntimeError(repr(answer[0])), answer[1]))
        connection.send_bytes(report)


class WorkerPool:
    """A fixed number of worker processes that wait for runs.

    Attributes
    ----------
    connections : list of Connection
        The main program's end of the pipe to every worker.
    processes : list of SpawnProcess
        The worker processes, in the same order.
    """

    __slots__ = ("connections", "processes")

    def __init__(self, n_workers: int) -> None:
        """Start ``n_workers`` processes, each waiting for its first run."""
        # "spawn" starts every process with a fresh interpreter on every
        # system. Forking would copy the main program's threads and locks.
        context = get_context("spawn")
        self.connections: list[Connection] = []
        self.processes: list[SpawnProcess] = []

        # A new process imports the user's script again, unless there is none to find.
        # The workers don't need it (the objective is sent as code), so hide it while
        # they start. Scripts then need no ``if __name__ == "__main__":``.
        script = sys.modules["__main__"]
        sys.modules["__main__"] = ModuleType("__main__")
        try:
            for _ in range(n_workers):
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=run_worker_process, args=(theirs,), daemon=True
                )
                process.start()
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
        """Run one particle swarm optimization on every worker of the pool.

        Creates the shared memory block, lets C++ write the settings and the
        starting swarm into it, sends every worker the run, waits for all of
        them and reads the result. The block is removed afterwards, also
        after an error.

        Inputs
        ------
        objective : callable
            The user's objective. Every worker gets a pickled copy.
        d : int
            Number of dimensions.
        lo, hi : list of float
            Bounds, one entry per dimension.
        settings : _pso.PSOSettings
            Checked algorithm settings (particles, iterations, seed, ...).
        points_per_group : int
            Particles a worker takes, moves and evaluates at once.
        threads_per_worker : int
            C++ threads that move a group's particles in every worker.
        vectorized : bool
            Whether the objective takes all points of a group in one call.

        Returns
        -------
        _pso.PSOResult
            The same result as a serial run with the same settings.

        Raises
        ------
        Exception
            Whatever the objective raised in a worker, with the worker's
            traceback as its cause, or a RuntimeError if a worker died.
        """
        payload: bytes = cloudpickle.dumps(objective)
        n_workers: int = len(self.processes)
        size: int = _pso.worker_memory_size(settings, d, n_workers)
        memory = SharedMemory(create=True, size=size)
        try:
            # In C++: prepare_run in src/pso/pso_workers.hpp.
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
                # This starts the run: every worker is waiting for this message in
                # run_worker_process, and then calls _pso.run_worker, the PSO loop.
                for connection in self.connections:
                    connection.send((memory.name, payload, vectorized))
                self.wait_for_workers(memory)
            except BaseException:
                # Workers may still be in this run, or their answers unread, so
                # these processes cannot be used again.
                _pso.abort_worker_run(memory.buf)
                self.close()
                raise
            # In C++: collect_run in src/pso/pso_workers.hpp.
            return _pso.collect_worker_run(memory.buf)
        finally:
            memory.close()
            memory.unlink()

    def wait_for_workers(self, memory: SharedMemory) -> None:
        """Wait until every worker has answered, and stop them all on an error.

        The main program watches two things per worker at once: its pipe (the
        answer) and its process (which signals when the process dies). It
        reacts to whatever happens first:

        - An answer ``None``: the worker is done.
        - An error answer or a dead process: the run is marked as aborted in
          the shared block, so the other workers stop at their next group,
          and their answers are collected.
        - Ctrl+C: the same as an error.

        After an abort, a worker inside a long objective call may not answer
        for a while. The main program then waits ``ABORT_ANSWER_TIMEOUT_S``
        for the next answer, and gives up on the rest if none comes. Then the
        first error is raised, and ``run_pso`` closes the pool.

        Inputs
        ------
        memory : SharedMemory
            The block of the run, needed to mark the run as aborted.

        Raises
        ------
        BaseException
            The first error: the objective's error, a RuntimeError for a dead
            worker, or KeyboardInterrupt.
        """
        # Pipe -> process of every worker that has not answered yet.
        waiting = dict(zip(self.connections, self.processes, strict=True))
        error: BaseException | None = None
        while waiting:
            # 1. Sleep until an answer arrives or a process dies (its sentinel). Without
            #    an error, wait as long as the run takes.
            timeout: float | None = None if error is None else ABORT_ANSWER_TIMEOUT_S
            try:
                sentinels = [process.sentinel for process in waiting.values()]
                ready = wait([*waiting, *sentinels], timeout)
            except KeyboardInterrupt as exc:
                error = exc
                _pso.abort_worker_run(memory.buf)
                continue
            # No answer in time after an error: the rest are inside a long objective
            # call. Give up on them.
            if not ready:
                break

            # 2. Something happened. Look at every worker that has not answered yet.
            for connection, process in list(waiting.items()):
                failure: BaseException | None = None
                answer: Answer = None
                is_dead: bool = False
                # A dead worker's pipe raises: on Linux EOFError in recv(), on
                # Windows BrokenPipeError (an OSError) already in poll().
                try:
                    has_answer: bool = connection.poll()
                    if has_answer:
                        answer = pickle.loads(connection.recv_bytes())
                    else:
                        is_dead = not process.is_alive()
                except (EOFError, OSError):
                    has_answer = False
                    is_dead = True
                # Still working on the run.
                if not has_answer and not is_dead:
                    continue
                if is_dead:
                    # The pipe can close just before the exit code is known.
                    process.join(PROCESS_EXIT_TIMEOUT_S)
                    failure = RuntimeError(
                        f"A worker process died (exit code {process.exitcode}). "
                        "The objective may have crashed or ended it, or the "
                        "system ran out of memory."
                    )
                elif answer is not None:
                    # The objective's error, with the worker's traceback as its cause.
                    failure = answer[0]
                    failure.__cause__ = WorkerError(answer[1])
                # 3. This worker is done. If it failed, stop the others and keep the
                #    first error: later ones are often caused by it.
                del waiting[connection]
                if failure is not None:
                    _pso.abort_worker_run(memory.buf)
                    error = error or failure
        if error is not None:
            raise error

    def close(self) -> None:
        """Stop the worker processes and forget this pool.

        Closing the pipes ends the workers' wait for the next run, and every
        process is also terminated in case it is stuck. A process that has
        not exited after ``PROCESS_EXIT_TIMEOUT_S`` is left to the system.
        """
        for connection in self.connections:
            connection.close()
        for process in self.processes:
            process.terminate()
            process.join(PROCESS_EXIT_TIMEOUT_S)
        WORKER_POOLS.pop(len(self.processes), None)


# The live pool of every number of workers used so far. Kept between runs, so
# only the first run with a given number of workers starts processes.
WORKER_POOLS: dict[int, WorkerPool] = {}

# Runs share the worker processes, so only one run can use them at a time. A run
# started from another thread waits for its turn.
RUN_LOCK = threading.Lock()


def get_worker_pool(n_workers: int) -> WorkerPool:
    """Get the pool with ``n_workers`` processes, starting it if needed.

    A pool with a dead worker is replaced."""
    pool: WorkerPool | None = WORKER_POOLS.get(n_workers)
    if pool is not None and not all(p.is_alive() for p in pool.processes):
        pool.close()
        pool = None
    if pool is None:
        pool = WorkerPool(n_workers)
        WORKER_POOLS[n_workers] = pool
    return pool


def close_worker_pools() -> None:
    """Stop every worker process. Runs automatically when Python exits."""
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

    A vectorized objective is called with a group of points: the swarm is
    split into about ``n_workers * groups_per_worker`` equal groups, the last
    one possibly smaller. An objective that takes one point is called once
    per particle. The pool of ``n_workers`` processes is started on first use
    and reused afterwards.

    Inputs
    ------
    objective : callable
        The user's objective. Anything cloudpickle can copy.
    d : int
        Number of dimensions.
    lo, hi : list of float
        Bounds, one entry per dimension.
    settings : _pso.PSOSettings
        Checked algorithm settings.
    n_workers : int
        Worker processes, at least 2 (one is a serial run).
    threads_per_worker : int
        C++ threads that move a group's particles in every worker, 1 unless
        the objective is vectorized.
    groups_per_worker : int
        Vectorized objectives only: groups per worker.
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
            settings.particles / (n_workers * groups_per_worker)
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
