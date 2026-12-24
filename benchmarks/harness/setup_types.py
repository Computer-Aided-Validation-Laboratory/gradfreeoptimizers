"""What a setup is (``SetupSpec``), and what one run of it returns.

A setup is one way of running a library's PSO: which library, how the
objective is called, and on how many cores. Every setup is a function with the
same signature, so the code that times and checks runs (``execution.py``) is
the same for every library. The functions live in ``setups_gfo.py``,
``setups_pymoo.py`` and ``setups_pygmo.py``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from multiprocessing.pool import Pool

import numpy as np

from harness.counting import CountedObjective
from harness.pools import PooledEvaluator
from harness.problems import BenchmarkCase
from harness.settings import BenchmarkSettings


class EObjectiveKind(Enum):
    """How a setup calls the objective. Setups are only compared within one."""

    CPP = "cpp"  # A C++ problem: no Python in the loop.
    VECTORIZED = "vectorized"  # Python, many points per call.
    POINT = "point"  # Python, one point per call.


@dataclass(slots=True)
class CaseResources:
    """Process pools for one (problem, d), started before its timed runs.

    Attributes
    ----------
    pooled : PooledEvaluator or None
        The hand-built pool of the pymoo and pygmo pool setups.
    plain_pool : Pool or None
        The pool of pymoo's ``StarmapParallelization``.
    """

    pooled: PooledEvaluator | None = None
    plain_pool: Pool | None = None


@dataclass(slots=True)
class LibraryRun:
    """What a setup reports about one run.

    Attributes
    ----------
    best_val : float
        Best value found.
    evaluations : int
        Evaluations as reported by the library.
    best_so_far : np.ndarray
        Best value after every iteration, shape (iterations,). Empty if the
        library does not report it without extra cost (pygmo).
    objective_points : int
        Points the ``CountedObjective`` evaluated, -1 if it cannot see them
        (a C++ objective, or a Python objective in other processes).
    objective_seconds : float
        Time inside the objective, NaN if not measured.
    """

    best_val: float
    evaluations: int
    best_so_far: np.ndarray
    objective_points: int
    objective_seconds: float


SetupRunner = Callable[
    [BenchmarkCase, CountedObjective, int, int, BenchmarkSettings, CaseResources],
    LibraryRun,
]


@dataclass(slots=True)
class SetupSpec:
    """One way of running a library's PSO.

    Attributes
    ----------
    name : str
        Name in the results, e.g. ``"pygmo-gen-pool"``.
    library : str
        ``"gfo"``, ``"pymoo"`` or ``"pygmo"``.
    kind : EObjectiveKind
        How the objective is called.
    description : str
        What exactly runs, for the report.
    run : SetupRunner
        ``run(case, counted, seed, iterations, settings, resources)``: one run.
        Only the library's work happens inside, the caller times it.
    needs_cpp_twin : bool
        Needs gfo's C++ version of the problem.
    needs_pygmo_twin : bool
        Needs pygmo's built-in version of the problem.
    needs_pooled : bool
        Needs ``resources.pooled``.
    needs_plain_pool : bool
        Needs ``resources.plain_pool``.
    prepare : callable or None
        ``prepare(settings)``: called before the warm-up and before every
        (problem, d), outside the timed runs (e.g. to start a library's own
        process pool).
    """

    name: str
    library: str
    kind: EObjectiveKind
    description: str
    run: SetupRunner
    needs_cpp_twin: bool = False
    needs_pygmo_twin: bool = False
    needs_pooled: bool = False
    needs_plain_pool: bool = False
    prepare: Callable[[BenchmarkSettings], None] | None = None
