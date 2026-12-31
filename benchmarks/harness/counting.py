"""The wrapper every Python objective goes through: counts points, times calls.

Every setup with a Python objective, of every library, calls the problem
through a ``CountedObjective``, so any cost the wrapper adds is the same for
all of them. After a run, the points it counted must equal the budget.

Objectives that run in other processes (gfo's workers, pygmo's process pool,
pymoo's process pool) are counted and timed in those processes, where the main
program cannot see them. For those setups only the library's own evaluation
count is checked.
"""

import math
import time

import numpy as np


class CountedObjective:
    """Counts the points a Python objective evaluates, and times the calls.

    Attributes
    ----------
    problem : object
        What evaluates the points: ``problem.evaluate(points)``, shape (n, d)
        to (n,). A problem, or a hand-built pool (``pools.PooledEvaluator``).
    time_calls : bool
        Whether to time every call (adds two clock reads per call).
    points : int
        Points evaluated so far in this process.
    seconds : float
        Time spent inside the objective so far in this process.
    """

    __slots__ = ("problem", "time_calls", "points", "seconds")

    def __init__(self, problem: object, *, time_calls: bool) -> None:
        self.problem = problem
        self.time_calls = time_calls
        self.points = 0
        self.seconds = 0.0

    def evaluate_batch(self, points: np.ndarray) -> np.ndarray:
        """Evaluate points of shape (n, d), returns shape (n,)."""
        self.points += points.shape[0]
        if not self.time_calls:
            return self.problem.evaluate(points)
        start: float = time.perf_counter()
        values: np.ndarray = self.problem.evaluate(points)
        self.seconds += time.perf_counter() - start
        return values

    def evaluate_point(self, point: np.ndarray) -> float:
        """Evaluate one point of shape (d,)."""
        return float(self.evaluate_batch(point[np.newaxis, :])[0])


def read_counts(counted: CountedObjective | None) -> tuple[int, float]:
    """Read the points and the time of ``counted``.

    Returns
    -------
    int, float
        Points evaluated and seconds inside the objective. (-1, NaN) for None,
        an objective this process cannot see. NaN seconds if calls are not
        timed.
    """
    if counted is None:
        return -1, math.nan
    return counted.points, counted.seconds if counted.time_calls else math.nan
