"""Running the setups: the only place where runs are timed and checked.

The same code runs every setup of every library, so they are measured the same
way:

- Every setup first runs once on a small problem (warm-up), so imports, caches
  and process pools are ready before the clock starts.
- Process pools of a (problem, d) are started before its first timed run and
  closed after its last.
- Within a (problem, d), the setups take turns run by run, and their order
  rotates every run, so no setup always runs first or last. Every run of every
  setup uses seed ``seed_base + run``.
- Garbage is collected before every timed run, and the clock measures only
  the call of the setup's function, the library's work.
- After every run, the library's evaluation count and the points the objective
  counted (where it can see them) must equal the budget, n * iterations.
"""

import gc
import math
import time
from dataclasses import dataclass

import numpy as np

from harness import pools
from harness.counting import CountedObjective
from harness.problems import BenchmarkCase, make_case
from harness.results import RunRecord
from harness.settings import BenchmarkSettings
from harness.setup_types import CaseResources, SetupSpec
from harness.constants import (
    MIN_SECONDS,
    POOL_GROUPS_PER_PROCESS,
    WARMUP_DIMENSION,
    WARMUP_ITERATIONS,
)


@dataclass(slots=True)
class CaseResult:
    """Everything one (problem, d) produced.

    Attributes
    ----------
    records : list of RunRecord
        One per run and setup.
    convergence : dict of str to np.ndarray
        Per setup, the error of the best value after every iteration, shape
        (runs, iterations). Setups without it are missing.
    """

    records: list[RunRecord]
    convergence: dict[str, np.ndarray]


def check_setup_applies(spec: SetupSpec, case: BenchmarkCase) -> bool:
    """Check whether ``case`` has every version of the problem ``spec`` needs."""
    if spec.needs_cpp_twin and case.cpp_problem is None:
        return False
    return not (spec.needs_pygmo_twin and case.pygmo_name is None)


def start_resources(
    case: BenchmarkCase, specs: tuple[SetupSpec, ...], settings: BenchmarkSettings
) -> CaseResources:
    """Start the process pools the setups need for ``case``, before timing.

    Also calls every setup's ``prepare`` (a library's own pool).
    """
    resources = CaseResources()
    for spec in specs:
        if spec.prepare is not None:
            spec.prepare(settings)
    if any(spec.needs_pooled for spec in specs):
        resources.pooled = pools.PooledEvaluator(
            case.py_problem, case.d, case.n, settings.cores, POOL_GROUPS_PER_PROCESS
        )
        pools.ACTIVE_POOL = resources.pooled
    if any(spec.needs_plain_pool for spec in specs):
        resources.plain_pool = pools.start_plain_pool(settings.cores)
    return resources


def close_resources(resources: CaseResources) -> None:
    """Stop the process pools of a (problem, d)."""
    if resources.pooled is not None:
        resources.pooled.close()
        pools.ACTIVE_POOL = None
    if resources.plain_pool is not None:
        resources.plain_pool.close()
        resources.plain_pool.join()


def make_counted(
    spec: SetupSpec, case: BenchmarkCase, settings: BenchmarkSettings
) -> CountedObjective:
    """Make a fresh counter around the case's Python objective (or the pool)."""
    target: object = pools.PoolHandle() if spec.needs_pooled else case.py_problem
    return CountedObjective(target, time_calls=settings.time_objective)


def warm_up(
    specs: tuple[SetupSpec, ...],
    settings: BenchmarkSettings,
    *,
    problem: str,
    shifted: bool,
) -> None:
    """Run every setup once on a small problem, untimed."""
    case: BenchmarkCase = make_case(problem, WARMUP_DIMENSION, shifted=shifted)
    applicable = tuple(spec for spec in specs if check_setup_applies(spec, case))
    resources: CaseResources = start_resources(case, applicable, settings)
    try:
        for spec in applicable:
            counted = make_counted(spec, case, settings)
            seed: int = settings.seed_base
            spec.run(case, counted, seed, WARMUP_ITERATIONS, settings, resources)
    finally:
        close_resources(resources)


def run_case(
    case: BenchmarkCase,
    specs: tuple[SetupSpec, ...],
    settings: BenchmarkSettings,
    *,
    runs: int,
    verbose: bool,
) -> CaseResult:
    """Run every applicable setup ``runs`` times on ``case``, taking turns.

    Inputs
    ------
    case : BenchmarkCase
        The (problem, d).
    specs : tuple of SetupSpec
        The setups; those the case lacks a problem version for are skipped.
    settings : BenchmarkSettings
        Iterations, seeds, cores, tolerance.
    runs : int
        Runs per setup.
    verbose : bool
        Print a line per run (lines with a budget mismatch are always printed).

    Returns
    -------
    CaseResult
        Every run's record, and the convergence of the setups that report it.
    """
    applicable = tuple(spec for spec in specs if check_setup_applies(spec, case))
    expected: int = case.n * settings.iterations
    records: list[RunRecord] = []
    curves: dict[str, list[np.ndarray]] = {}
    resources: CaseResources = start_resources(case, applicable, settings)
    try:
        for run in range(runs):
            seed: int = settings.seed_base + run
            shift: int = run % len(applicable)
            for spec in applicable[shift:] + applicable[:shift]:
                counted = make_counted(spec, case, settings)
                gc.collect()
                start: float = time.perf_counter()
                library_run = spec.run(
                    case, counted, seed, settings.iterations, settings, resources
                )
                seconds: float = time.perf_counter() - start

                error: float = library_run.best_val - case.f_opt
                points_ok: bool = library_run.objective_points in (-1, expected)
                budget_ok: bool = library_run.evaluations == expected and points_ok
                records.append(
                    RunRecord(
                        group=settings.group,
                        problem=case.name,
                        d=case.d,
                        n=case.n,
                        shifted=case.shifted,
                        run=run,
                        seed=seed,
                        setup=spec.name,
                        library=spec.library,
                        best_val=library_run.best_val,
                        error=error,
                        success=bool(error < settings.tolerance),
                        seconds=seconds,
                        objective_seconds=library_run.objective_seconds,
                        evaluations=library_run.evaluations,
                        objective_points=library_run.objective_points,
                        expected_evaluations=expected,
                        budget_ok=budget_ok,
                    )
                )
                if library_run.best_so_far.size:
                    errors: np.ndarray = library_run.best_so_far - case.f_opt
                    curves.setdefault(spec.name, []).append(errors)
                if verbose or not budget_ok:
                    budget_text = "" if budget_ok else (
                        f"  !! evaluations {library_run.evaluations}, objective saw "
                        f"{library_run.objective_points}, expected {expected}"
                    )
                    print(
                        f"  [run {run + 1:2d}/{runs}] {spec.name:<18}| best = "
                        f"{library_run.best_val:11.4e} | error = {error:10.2e} | "
                        f"time = {seconds:8.3f}s{budget_text}",
                        flush=True,
                    )
    finally:
        close_resources(resources)
    convergence = {name: np.stack(rows) for name, rows in curves.items()}
    return CaseResult(records, convergence)


def summarize_case(
    result: CaseResult, specs: tuple[SetupSpec, ...], *, reference: str
) -> list[str]:
    """Make one console line per setup: successes, errors, time and speedup.

    The speedup is the reference setup's median time over the setup's.
    """
    runs_of: dict[str, list[RunRecord]] = {}
    for record in result.records:
        runs_of.setdefault(record.setup, []).append(record)
    medians: dict[str, float] = {}
    for name, mine in runs_of.items():
        medians[name] = float(np.median([record.seconds for record in mine]))

    lines: list[str] = []
    for spec in specs:
        mine = runs_of.get(spec.name)
        if not mine:
            continue
        successes: int = sum(record.success for record in mine)
        median_error = float(np.median([record.error for record in mine]))
        speedup: float = math.nan
        if reference in medians:
            speedup = medians[reference] / max(medians[spec.name], MIN_SECONDS)
        is_budget_ok: bool = all(record.budget_ok for record in mine)
        budget_text = "" if is_budget_ok else "  !! BUDGET MISMATCH"
        lines.append(
            f"  {spec.name:<18}| success = {successes:2d}/{len(mine)} | median error = "
            f"{median_error:9.2e} | median time = {medians[spec.name]:8.3f}s | "
            f"speedup over {reference} x{speedup:7.2f}{budget_text}"
        )
    return lines
