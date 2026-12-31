"""Process pools a user would build by hand for pymoo and pygmo.

Neither library evaluates a vectorized Python objective in parallel by itself.
A user who wants that can split every call into groups and send them to a
process pool, inside pymoo's ``_evaluate`` or pygmo's ``batch_fitness``.
``PooledEvaluator`` is that code, written the way a careful user would: the
pool is started once per (problem, d), outside the timed runs, every process
gets the problem once, and only points and values travel. The groups are the
same as those of gfo's workers.

For one point per call, pymoo's own ``StarmapParallelization`` uses a plain
``multiprocessing`` pool, made here by ``start_plain_pool``.
"""

import math
from multiprocessing import get_context
from multiprocessing.pool import Pool

import numpy as np

# The problem, in every pool process. Set once when the process starts.
PROCESS_PROBLEM: object | None = None
# In the main program: the pool of the (problem, d) that is running. Set by
# execution.py. Libraries reach it through a PoolHandle, because pygmo
# deep-copies its problems and a pool cannot be copied.
ACTIVE_POOL: "PooledEvaluator | None" = None


def set_process_problem(problem: object) -> None:
    """Pool process start-up: keep the problem for every later call."""
    global PROCESS_PROBLEM
    PROCESS_PROBLEM = problem


def evaluate_group(points: np.ndarray) -> np.ndarray:
    """Pool process: evaluate one group of points, shape (m, d) to (m,)."""
    return PROCESS_PROBLEM.evaluate(points)


def count_groups(n: int, processes: int, groups_per_process: int) -> int:
    """Count the groups gfo's workers split ``n`` particles into."""
    points_per_group: int = math.ceil(n / (processes * groups_per_process))
    return math.ceil(n / points_per_group)


class PooledEvaluator:
    """Evaluates a call's points in groups, in a pool of processes.

    Attributes
    ----------
    groups : int
        Groups every call is split into (fewer if a call has fewer points).
    pool : Pool
        The processes, each holding a copy of the problem.
    """

    __slots__ = ("groups", "pool")

    def __init__(
        self, problem: object, d: int, n: int, processes: int, groups_per_process: int
    ) -> None:
        self.groups: int = count_groups(n, processes, groups_per_process)
        self.pool: Pool = get_context("spawn").Pool(
            processes, set_process_problem, (problem,)
        )
        # Every process has started and imported numpy before the clock starts.
        self.evaluate(np.zeros((self.groups * processes, d)))

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Evaluate points of shape (n, d) in the pool, returns shape (n,)."""
        groups = np.array_split(points, min(self.groups, len(points)))
        return np.concatenate(self.pool.map(evaluate_group, groups, chunksize=1))

    def close(self) -> None:
        """Stop the pool's processes."""
        self.pool.close()
        self.pool.join()


class PoolHandle:
    """Stands in for the active pool: ``evaluate`` sends to ``ACTIVE_POOL``.

    Holds no state, so a library may copy it (pygmo deep-copies its problems).
    """

    __slots__ = ()

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Evaluate points of shape (n, d) in the active pool."""
        return ACTIVE_POOL.evaluate(points)


def start_plain_pool(processes: int) -> Pool:
    """Start a plain pool for pymoo's ``StarmapParallelization``.

    Its first map waits until every process has started, so the clock never
    includes starting them.
    """
    pool: Pool = get_context("spawn").Pool(processes)
    pool.map(abs, range(processes), chunksize=1)
    return pool
