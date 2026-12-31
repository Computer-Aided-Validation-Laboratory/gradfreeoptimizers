"""pygmo's setups: how its PSO is configured to match gfo's.

pygmo (pagmo2, C++) gets gfo's update rule: the inertia weight variant with
the global best topology (``variant=1``, ``neighb_type=1``), the same
coefficients (``omega``, ``eta1``, ``eta2``) and velocity clamp (``max_vel``,
a fraction of the domain width). ``gen=iterations - 1``: pygmo evaluates the
initial population when it is created, which counts as the first iteration,
so the budget is n * iterations, checked after every run.

Two algorithms: ``pso_gen`` moves the whole swarm, then evaluates it (as gfo
does), and can use a batch evaluator (bfe) for parallel evaluation. ``pso``
moves and evaluates one particle at a time and has no bfe. A known difference:
pygmo sets the velocity to zero at a wall, gfo reflects it.

pygmo's PyPI wheel 2.19.5 passes wrong numbers to Python objectives under
NumPy 2 without any error, so ``check_pygmo_arrays`` runs before every
benchmark. The best value after every iteration is not recorded: pygmo only
logs it with ``verbosity``, which would add work to pygmo's runs alone.
"""

import math

import numpy as np
import pygmo as pg

from harness.constants import (
    ACCELERATION1,
    ACCELERATION2,
    INERTIA,
    MAX_VELOCITY_RATE,
)
from harness.counting import CountedObjective
from harness.problems import BenchmarkCase
from harness.settings import BenchmarkSettings
from harness.setup_types import CaseResources, EObjectiveKind, LibraryRun, SetupSpec

NOT_RECORDED = np.empty(0)


class PygmoPythonProblem:
    """pygmo user-defined problem around the ``CountedObjective``.

    pygmo calls ``fitness`` for one point and ``batch_fitness`` for a batch
    (with ``member_bfe``). ``pg.problem`` deep-copies this object, so the
    points are counted in pygmo's copy, read back with ``extract``.
    """

    def __init__(self, counted: CountedObjective, d: int, lo: float, hi: float) -> None:
        self.counted = counted
        self.d = d
        self.lo = lo
        self.hi = hi

    def fitness(self, x: np.ndarray) -> list[float]:
        """pygmo's hook: evaluate one point, shape (d,)."""
        return [self.counted.evaluate_point(np.asarray(x))]

    def batch_fitness(self, dvs: np.ndarray) -> np.ndarray:
        """pygmo's hook: evaluate a batch, flattened to shape (n * d,)."""
        return self.counted.evaluate_batch(np.asarray(dvs).reshape(-1, self.d))

    def get_bounds(self) -> tuple[list[float], list[float]]:
        """pygmo's hook: the bounds, one entry per dimension."""
        return [self.lo] * self.d, [self.hi] * self.d


def check_pygmo_arrays() -> None:
    """Raise if pygmo hands wrong numbers to Python objectives.

    The PyPI wheel of pygmo 2.19.5 does so under NumPy 2, without any error:
    every entry of the array equals the first one. Install "numpy<2".

    Raises
    ------
    RuntimeError
        If the points pygmo passes on differ from the points it was given.
    """
    received: list[list[float]] = []

    class Recorder:
        """Records what pygmo passes on."""

        def fitness(self, x: np.ndarray) -> list[float]:
            received.append(np.asarray(x).tolist())
            return [0.0]

        def batch_fitness(self, dvs: np.ndarray) -> np.ndarray:
            received.append(np.asarray(dvs).tolist())
            return np.zeros(len(dvs) // 2)

        def get_bounds(self) -> tuple[list[float], list[float]]:
            return [0.0, 0.0], [9.0, 9.0]

    problem = pg.problem(Recorder())
    sent = [1.0, 2.0, 3.0, 4.0]
    problem.fitness(sent[:2])
    problem.batch_fitness(sent)
    if received != [sent[:2], sent]:
        raise RuntimeError(
            f"pygmo corrupts arrays (numpy {np.__version__}): {received}"
        )


def run_pygmo(
    problem: pg.problem,
    case: BenchmarkCase,
    seed: int,
    iterations: int,
    *,
    algorithm: type,
    bfe: pg.bfe | None,
) -> tuple[LibraryRun, pg.population]:
    """Run pygmo's PSO once on ``problem`` with the benchmark's settings.

    Inputs
    ------
    problem : pg.problem
        A built-in problem or a ``PygmoPythonProblem``.
    case : BenchmarkCase
        Swarm size.
    seed : int
        Seed of this run (algorithm and initial population).
    iterations : int
        Iterations, the initial evaluation included.
    algorithm : type
        ``pg.pso_gen`` or ``pg.pso``.
    bfe : pg.bfe or None
        Batch evaluator (``pso_gen`` only), None to evaluate one by one.

    Returns
    -------
    LibraryRun, pg.population
        The result (without point counts) and the final population.
    """
    uda = algorithm(
        gen=iterations - 1,
        omega=INERTIA,
        eta1=ACCELERATION1,
        eta2=ACCELERATION2,
        max_vel=MAX_VELOCITY_RATE,
        variant=1,
        neighb_type=1,
        seed=seed,
    )
    if bfe is None:
        population = pg.population(problem, size=case.n, seed=seed)
    else:
        uda.set_bfe(bfe)
        population = pg.population(problem, size=case.n, b=bfe, seed=seed)
    population = pg.algorithm(uda).evolve(population)
    run = LibraryRun(
        best_val=float(population.champion_f[0]),
        evaluations=int(population.problem.get_fevals()),
        best_so_far=NOT_RECORDED,
        objective_points=-1,
        objective_seconds=math.nan,
    )
    return run, population


def read_python_counts(run: LibraryRun, population: pg.population) -> LibraryRun:
    """Copy the points and time of pygmo's copy of the Python problem into ``run``."""
    counted: CountedObjective = population.problem.extract(PygmoPythonProblem).counted
    run.objective_points = counted.points
    run.objective_seconds = counted.seconds if counted.time_calls else math.nan
    return run


def make_builtin_problem(case: BenchmarkCase) -> pg.problem:
    """Make pygmo's built-in C++ version of the case's problem."""
    return pg.problem(getattr(pg, case.pygmo_name)(case.d))


def make_python_problem(case: BenchmarkCase, counted: CountedObjective) -> pg.problem:
    """Make a pygmo problem around the case's counted Python objective."""
    return pg.problem(PygmoPythonProblem(counted, case.d, case.lo, case.hi))


def run_pso(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pygmo-pso: pso on the built-in problem, one particle at a time."""
    problem = make_builtin_problem(case)
    run, _ = run_pygmo(problem, case, seed, iterations, algorithm=pg.pso, bfe=None)
    return run


def run_gen(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pygmo-gen: pso_gen on the built-in problem, one thread."""
    problem = make_builtin_problem(case)
    run, _ = run_pygmo(problem, case, seed, iterations, algorithm=pg.pso_gen, bfe=None)
    return run


def run_gen_threads(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pygmo-gen-threads: pso_gen on the built-in problem, thread_bfe."""
    bfe = pg.bfe(pg.thread_bfe())
    problem = make_builtin_problem(case)
    run, _ = run_pygmo(problem, case, seed, iterations, algorithm=pg.pso_gen, bfe=bfe)
    return run


def run_gen_batch(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pygmo-gen-batch and pygmo-gen-pool: pso_gen, member_bfe, batch_fitness.

    For pygmo-gen-pool, ``counted`` wraps the hand-built pool.
    """
    bfe = pg.bfe(pg.member_bfe())
    problem = make_python_problem(case, counted)
    run, population = run_pygmo(
        problem, case, seed, iterations, algorithm=pg.pso_gen, bfe=bfe
    )
    return read_python_counts(run, population)


def run_point(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pygmo-point: pso_gen without bfe, one call per point."""
    problem = make_python_problem(case, counted)
    run, population = run_pygmo(
        problem, case, seed, iterations, algorithm=pg.pso_gen, bfe=None
    )
    return read_python_counts(run, population)


def run_point_pool(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """pygmo-point-pool: pso_gen with pygmo's process pool, mp_bfe.

    One chunk of n / cores points per process: the better of the two chunk
    sizes measured in the parallelization experiment.
    """
    bfe = pg.bfe(pg.mp_bfe(chunksize=math.ceil(case.n / settings.cores)))
    problem = make_python_problem(case, counted)
    run, _ = run_pygmo(problem, case, seed, iterations, algorithm=pg.pso_gen, bfe=bfe)
    return run


def start_pygmo_pool(settings: BenchmarkSettings) -> None:
    """Start pygmo's process pool with ``settings.cores`` processes."""
    pg.mp_bfe.init_pool(settings.cores)
    pg.mp_bfe.resize_pool(settings.cores)


PYGMO_SETUPS: tuple[SetupSpec, ...] = (
    SetupSpec(
        "pygmo-pso", "pygmo", EObjectiveKind.CPP,
        "pygmo's pso on its built-in C++ problem: moves and evaluates one "
        "particle at a time, one thread.",
        run_pso, needs_pygmo_twin=True,
    ),
    SetupSpec(
        "pygmo-gen", "pygmo", EObjectiveKind.CPP,
        "pygmo's pso_gen on its built-in C++ problem: moves the whole swarm, "
        "then evaluates it, one thread.",
        run_gen, needs_pygmo_twin=True,
    ),
    SetupSpec(
        "pygmo-gen-threads", "pygmo", EObjectiveKind.CPP,
        "As pygmo-gen, the evaluation on all threads with thread_bfe (TBB, "
        "pygmo's own choice of thread count).",
        run_gen_threads, needs_pygmo_twin=True,
    ),
    SetupSpec(
        "pygmo-gen-batch", "pygmo", EObjectiveKind.VECTORIZED,
        "pygmo's pso_gen with member_bfe: one batch_fitness call per iteration "
        "with the whole swarm, one thread.",
        run_gen_batch,
    ),
    SetupSpec(
        "pygmo-gen-pool", "pygmo", EObjectiveKind.VECTORIZED,
        "As pygmo-gen-batch, but batch_fitness splits every call into the same "
        "groups as gfo-py-workers and evaluates them in a hand-built pool of "
        "cores processes, started before the timed runs.",
        run_gen_batch, needs_pooled=True,
    ),
    SetupSpec(
        "pygmo-point", "pygmo", EObjectiveKind.POINT,
        "pygmo's pso_gen without bfe: one fitness call per point, one thread.",
        run_point,
    ),
    SetupSpec(
        "pygmo-point-pool", "pygmo", EObjectiveKind.POINT,
        "pygmo's pso_gen with mp_bfe, pygmo's own pool of cores processes "
        "(started before the timed runs): one fitness call per point, chunks of "
        "n / cores points, the problem sent with every chunk.",
        run_point_pool, prepare=start_pygmo_pool,
    ),
)
