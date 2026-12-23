"""pymoo's setups: how its PSO is configured to match gfo's.

pymoo's ``PSO`` gets the same coefficients, swarm size and velocity clamp, with
``adaptive=False`` (fixed coefficients) and ``pertube_best=False`` (no extra
mutation of the best particle), and uniform random initial positions like gfo.
``n_gen=iterations``: pymoo evaluates the initial swarm as generation 1, so the
budget is n * iterations, checked after every run.

Differences that remain, inherent to the two implementations: initial
velocities (gfo: uniform in +/- initial_velocity_rate, pymoo: uniform in
[0, V_max)), the first evaluation (gfo moves the swarm once before it, pymoo
evaluates the initial positions), and the walls (gfo clamps the position and
reflects the velocity, pymoo resamples and then repairs).

pymoo runs its own loop in Python on one thread. It parallelizes only one
point per call (``StarmapParallelization``). For a vectorized objective a user
has to split the calls into a pool themselves: ``pymoo-pool``.
"""

import numpy as np
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.core.callback import Callback
from pymoo.core.problem import ElementwiseProblem, Problem
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.parallelization import StarmapParallelization

from harness.constants import (
    ACCELERATION1,
    ACCELERATION2,
    INERTIA,
    MAX_VELOCITY_RATE,
)
from harness.counting import CountedObjective, read_counts
from harness.problems import BenchmarkCase
from harness.settings import BenchmarkSettings
from harness.setup_types import CaseResources, EObjectiveKind, LibraryRun, SetupSpec


# pymoo needs subclasses of its problem and callback classes, the only
# inheritance in the benchmark (required by pymoo's API).
class PymooVectorizedProblem(Problem):
    """pymoo problem that evaluates the whole population in one call."""

    def __init__(self, counted: CountedObjective, d: int, lo: float, hi: float) -> None:
        super().__init__(n_var=d, n_obj=1, xl=np.full(d, lo), xu=np.full(d, hi))
        self.counted = counted

    def _evaluate(
        self,
        x: np.ndarray,
        out: dict[str, np.ndarray],
        *args: object,
        **kwargs: object,
    ) -> None:
        """pymoo's hook: evaluate the population ``x``, shape (n, d)."""
        out["F"] = self.counted.evaluate_batch(x)


class PymooPointProblem(ElementwiseProblem):
    """pymoo problem that evaluates one point per call."""

    def __init__(
        self,
        counted: CountedObjective,
        d: int,
        lo: float,
        hi: float,
        runner: StarmapParallelization | None = None,
    ) -> None:
        options: dict[str, object] = {}
        if runner is not None:
            options["elementwise_runner"] = runner
        super().__init__(
            n_var=d, n_obj=1, xl=np.full(d, lo), xu=np.full(d, hi), **options
        )
        self.counted = counted

    def _evaluate(
        self,
        x: np.ndarray,
        out: dict[str, float],
        *args: object,
        **kwargs: object,
    ) -> None:
        """pymoo's hook: evaluate one point ``x``, shape (d,)."""
        out["F"] = self.counted.evaluate_point(x)


class BestSoFarCallback(Callback):
    """Records pymoo's best value after every generation.

    It only reads pymoo's current best, a negligible cost next to a generation.
    """

    def __init__(self) -> None:
        super().__init__()
        self.best: list[float] = []

    def notify(self, algorithm: PSO) -> None:
        """pymoo's hook, called after every generation."""
        self.best.append(float(np.min(algorithm.opt.get("F"))))


def run_pymoo(
    problem: Problem,
    case: BenchmarkCase,
    seed: int,
    iterations: int,
    *,
    counted: CountedObjective | None,
) -> LibraryRun:
    """Run pymoo's PSO once on ``problem`` with the benchmark's settings.

    Inputs
    ------
    problem : Problem
        A pymoo problem around the ``CountedObjective``.
    case : BenchmarkCase
        Dimensions and swarm size.
    seed : int
        Seed of this run.
    iterations : int
        Generations, the initial one included.
    counted : CountedObjective or None
        The objective's counter if the objective runs in this process, else
        None (pymoo's process pool).

    Returns
    -------
    LibraryRun
        Best value, pymoo's evaluation count and the best value per generation.
    """
    callback = BestSoFarCallback()
    algorithm = PSO(
        pop_size=case.n,
        sampling=FloatRandomSampling(),
        w=INERTIA,
        c1=ACCELERATION1,
        c2=ACCELERATION2,
        max_velocity_rate=MAX_VELOCITY_RATE,
        adaptive=False,
        pertube_best=False,
    )
    result = minimize(
        problem,
        algorithm,
        termination=("n_gen", iterations),
        seed=seed,
        callback=callback,
        verbose=False,
    )
    objective_points, objective_seconds = read_counts(counted)
    return LibraryRun(
        best_val=float(np.atleast_1d(result.F)[0]),
        evaluations=int(result.algorithm.evaluator.n_eval),
        best_so_far=np.array(callback.best),
        objective_points=objective_points,
        objective_seconds=objective_seconds,
    )


def run_vectorized(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pymoo and pymoo-pool: the whole population in one call.

    For pymoo-pool, ``counted`` wraps the hand-built pool, so the points are
    counted here, before they are sent.
    """
    problem = PymooVectorizedProblem(counted, case.d, case.lo, case.hi)
    return run_pymoo(problem, case, seed, iterations, counted=counted)


def run_point(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pymoo-point: one point per call, one thread."""
    problem = PymooPointProblem(counted, case.d, case.lo, case.hi)
    return run_pymoo(problem, case, seed, iterations, counted=counted)


def run_point_pool(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pymoo-point-pool: one point per call, pymoo's StarmapParallelization."""
    runner = StarmapParallelization(resources.plain_pool.starmap)
    problem = PymooPointProblem(counted, case.d, case.lo, case.hi, runner)
    return run_pymoo(problem, case, seed, iterations, counted=None)


PYMOO_SETUPS: tuple[SetupSpec, ...] = (
    SetupSpec(
        "pymoo", "pymoo", EObjectiveKind.VECTORIZED,
        "pymoo's PSO with a vectorized Problem: one call per generation with "
        "the whole population, one thread.",
        run_vectorized,
    ),
    SetupSpec(
        "pymoo-pool", "pymoo", EObjectiveKind.VECTORIZED,
        "As pymoo, but _evaluate splits every call into the same groups as "
        "gfo-py-workers and evaluates them in a hand-built pool of cores "
        "processes, started before the timed runs.",
        run_vectorized, needs_pooled=True,
    ),
    SetupSpec(
        "pymoo-point", "pymoo", EObjectiveKind.POINT,
        "pymoo's PSO with an ElementwiseProblem: one call per point, one "
        "thread.",
        run_point,
    ),
    SetupSpec(
        "pymoo-point-pool", "pymoo", EObjectiveKind.POINT,
        "As pymoo-point, with pymoo's StarmapParallelization on a pool of cores "
        "processes, started before the timed runs. pymoo sends the problem with "
        "every point.",
        run_point_pool, needs_plain_pool=True,
    ),
)
