"""gfo's setups: how ``gfo.pso`` is called in each.

Every setup calls ``gfo.pso`` with the benchmark's coefficients, swarm size,
iterations and seed. They differ only in the objective (C++ twin, vectorized
Python, one point per call) and in ``parallel=``. Serial and parallel setups
of the same objective visit exactly the same points.
"""

import numpy as np

import gfo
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


def run_gfo(
    objective: object,
    case: BenchmarkCase,
    seed: int,
    iterations: int,
    *,
    vectorized: bool,
    parallel_settings: gfo.ParallelSettings | None,
    counted: CountedObjective | None,
) -> LibraryRun:
    """Run ``gfo.pso`` once with the benchmark's settings.

    Inputs
    ------
    objective : object
        A C++ problem, or a Python callable (a ``CountedObjective`` method).
    case : BenchmarkCase
        Problem, dimensions, swarm size and bounds.
    seed : int
        Seed of this run.
    iterations : int
        Iterations of this run.
    vectorized : bool
        Whether a Python objective takes many points per call.
    parallel_settings : gfo.ParallelSettings or None
        None for a serial run.
    counted : CountedObjective or None
        The objective's counter if the objective runs in this process, else
        None (C++ objective, worker processes).

    Returns
    -------
    LibraryRun
        Best value, evaluation count and gfo's loss history.
    """
    result = gfo.pso(
        objective,
        case.lo,
        case.hi,
        d=case.d,
        n_particles=case.n,
        iterations=iterations,
        inertia=INERTIA,
        acceleration1=ACCELERATION1,
        acceleration2=ACCELERATION2,
        max_velocity_rate=MAX_VELOCITY_RATE,
        seed=seed,
        vectorized=vectorized,
        parallel=parallel_settings,
    )
    objective_points, objective_seconds = read_counts(counted)
    return LibraryRun(
        best_val=float(result.best_val),
        evaluations=int(result.evaluations),
        best_so_far=np.asarray(result.loss_history),
        objective_points=objective_points,
        objective_seconds=objective_seconds,
    )


def run_cpp(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-cpp: the C++ twin, serial. The whole run stays in C++."""
    return run_gfo(
        case.cpp_problem, case, seed, iterations,
        vectorized=True, parallel_settings=None, counted=None,
    )


def run_cpp_threads(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-cpp-threads: the C++ twin on ``settings.cores`` threads."""
    parallel_settings = gfo.ParallelSettings(threads_per_worker=settings.cores)
    return run_gfo(
        case.cpp_problem, case, seed, iterations,
        vectorized=True, parallel_settings=parallel_settings, counted=None,
    )


def run_python(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-py: vectorized Python objective, serial, one call per iteration."""
    return run_gfo(
        counted.evaluate_batch, case, seed, iterations,
        vectorized=True, parallel_settings=None, counted=counted,
    )


def run_python_threads(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-py-threads: one process, the swarm moved on ``cores`` C++ threads."""
    parallel_settings = gfo.ParallelSettings(
        workers=1, threads_per_worker=settings.cores
    )
    return run_gfo(
        counted.evaluate_batch, case, seed, iterations,
        vectorized=True, parallel_settings=parallel_settings, counted=counted,
    )


def run_python_workers(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-py-workers: ``cores`` worker processes, default groups (4 each)."""
    parallel_settings = gfo.ParallelSettings(workers=settings.cores)
    return run_gfo(
        counted.evaluate_batch, case, seed, iterations,
        vectorized=True, parallel_settings=parallel_settings, counted=None,
    )


def run_python_workers_one_group(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-py-workers-g1: ``cores`` worker processes, one group each."""
    parallel_settings = gfo.ParallelSettings(
        workers=settings.cores, groups_per_worker=1
    )
    return run_gfo(
        counted.evaluate_batch, case, seed, iterations,
        vectorized=True, parallel_settings=parallel_settings, counted=None,
    )


def run_python_nested(
    case: BenchmarkCase,
    settings: BenchmarkSettings,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    *,
    threads: int,
) -> LibraryRun:
    """Nested: ``cores / threads`` worker processes with ``threads`` threads each."""
    # Every setup must use the same cores, so an uneven split is an error.
    if settings.cores % threads:
        raise ValueError(
            f"cores ({settings.cores}) must be a multiple of {threads} for the "
            f"nested setup with {threads} threads per worker"
        )
    parallel_settings = gfo.ParallelSettings(
        workers=settings.cores // threads, threads_per_worker=threads
    )
    return run_gfo(
        counted.evaluate_batch, case, seed, iterations,
        vectorized=True, parallel_settings=parallel_settings, counted=None,
    )


def run_python_nested_two_threads(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-py-nested-t2: cores / 2 worker processes, 2 threads each."""
    return run_python_nested(case, settings, counted, seed, iterations, threads=2)


def run_python_nested_four_threads(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-py-nested-t4: cores / 4 worker processes, 4 threads each."""
    return run_python_nested(case, settings, counted, seed, iterations, threads=4)


def run_point(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-point: one point per call, serial."""
    return run_gfo(
        counted.evaluate_point, case, seed, iterations,
        vectorized=False, parallel_settings=None, counted=counted,
    )


def run_point_workers(
    case: BenchmarkCase,
    counted: CountedObjective,
    seed: int,
    iterations: int,
    settings: BenchmarkSettings,
    resources: CaseResources,
) -> LibraryRun:
    """gfo-point-workers: one point per call in ``cores`` worker processes."""
    parallel_settings = gfo.ParallelSettings(workers=settings.cores)
    return run_gfo(
        counted.evaluate_point, case, seed, iterations,
        vectorized=False, parallel_settings=parallel_settings, counted=None,
    )


GFO_SETUPS: tuple[SetupSpec, ...] = (
    SetupSpec(
        "gfo-cpp", "gfo", EObjectiveKind.CPP,
        "gfo.pso with the C++ twin of the problem, serial: the whole run stays "
        "in C++.",
        run_cpp, needs_cpp_twin=True,
    ),
    SetupSpec(
        "gfo-cpp-threads", "gfo", EObjectiveKind.CPP,
        "gfo.pso with the C++ twin, ParallelSettings(threads_per_worker=cores): "
        "every thread moves and evaluates its share of the particles (OpenMP).",
        run_cpp_threads, needs_cpp_twin=True,
    ),
    SetupSpec(
        "gfo-py", "gfo", EObjectiveKind.VECTORIZED,
        "gfo.pso with the vectorized Python objective, serial: one call per "
        "iteration with the whole swarm.",
        run_python,
    ),
    SetupSpec(
        "gfo-py-threads", "gfo", EObjectiveKind.VECTORIZED,
        "gfo.pso, vectorized, ParallelSettings(workers=1, "
        "threads_per_worker=cores): one call per iteration, the particles moved "
        "on cores C++ threads.",
        run_python_threads,
    ),
    SetupSpec(
        "gfo-py-workers", "gfo", EObjectiveKind.VECTORIZED,
        "gfo.pso, vectorized, ParallelSettings(workers=cores): worker processes "
        "on a swarm in shared memory, 4 groups of particles per worker, one call "
        "per group.",
        run_python_workers,
    ),
    SetupSpec(
        "gfo-py-workers-g1", "gfo", EObjectiveKind.VECTORIZED,
        "As gfo-py-workers with groups_per_worker=1: one call per worker and "
        "iteration.",
        run_python_workers_one_group,
    ),
    SetupSpec(
        "gfo-py-nested-t2", "gfo", EObjectiveKind.VECTORIZED,
        "gfo.pso, vectorized, ParallelSettings(workers=cores / 2, "
        "threads_per_worker=2): worker processes, each moving its groups (4 per "
        "worker) on 2 "
        "C++ threads and evaluating each group in one call.",
        run_python_nested_two_threads,
    ),
    SetupSpec(
        "gfo-py-nested-t4", "gfo", EObjectiveKind.VECTORIZED,
        "As gfo-py-nested-t2 with threads_per_worker=4: cores / 4 worker "
        "processes with 4 threads each.",
        run_python_nested_four_threads,
    ),
    SetupSpec(
        "gfo-point", "gfo", EObjectiveKind.POINT,
        "gfo.pso with vectorized=False, serial: one call per particle.",
        run_point,
    ),
    SetupSpec(
        "gfo-point-workers", "gfo", EObjectiveKind.POINT,
        "gfo.pso with vectorized=False, ParallelSettings(workers=cores): worker "
        "processes, each moving, evaluating and remembering one particle at a "
        "time.",
        run_point_workers,
    ),
)
