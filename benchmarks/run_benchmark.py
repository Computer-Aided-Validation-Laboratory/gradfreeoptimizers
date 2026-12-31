"""Benchmark gfo's PSO against pymoo's and pygmo's: one comparison group per run.

    python benchmarks/run_benchmark.py --group vectorized --output results/vectorized
    python benchmarks/run_benchmark.py --group cpp --dims 10 30 --output results/cpp
    python benchmarks/run_benchmark.py --group point --quick --output results/smoke

Every setup of the group takes turns on every (problem, d); see
``harness/__init__.py`` for what is kept equal and how. Results are saved after
every (problem, d). Run the same command again to continue an interrupted
benchmark: finished (problem, d) are skipped. pygmo runs on Linux only (WSL on
Windows), with NumPy < 2.

The script stops before the first timed run if a check fails: the versions of a
problem disagree, a problem misses its known minimum, or pygmo passes wrong
numbers to Python objectives.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from gfo.parallel_settings import count_physical_cores
from harness.constants import LINE_WIDTH
from harness.environment import describe_environment, read_power
from harness.execution import run_case, summarize_case, warm_up
from harness.problems import CURVE_FIT, check_problem_versions, make_case
from harness.registry import GROUPS, choose_reference, find_library, load_setups
from harness.results import check_case_saved, make_case_stem, save_case
from harness.settings import BenchmarkSettings

QUICK_ITERATIONS = 50
QUICK_RUNS = 2
QUICK_DIMS = (2, 10)


def parse_settings(argv: list[str] | None) -> tuple[BenchmarkSettings, Path, bool]:
    """Read the command line into settings, the output folder and verbosity."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--group", choices=list(GROUPS), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Results folder.")
    parser.add_argument("--setups", nargs="+", help="A subset of the group's setups.")
    parser.add_argument("--problems", nargs="+", help="A subset of the problems.")
    parser.add_argument("--dims", type=int, nargs="+", help="Default: 2 10 30 50.")
    parser.add_argument("--iterations", type=int, help="Per run (default 1000).")
    parser.add_argument("--runs", type=int, help="Per problem and d (default 10).")
    parser.add_argument("--heavy-runs", type=int, help="Runs for CurveFit (default 5).")
    parser.add_argument("--cores", type=int, help="Default: physical cores.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Smoke test: {QUICK_ITERATIONS} iterations, {QUICK_RUNS} runs, "
        f"d = {QUICK_DIMS}.",
    )
    parser.add_argument(
        "--no-objective-timing",
        action="store_true",
        help="Do not time objective calls (removes two clock reads per call).",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="No line per run.")
    args = parser.parse_args(argv)

    group = GROUPS[args.group]
    setups: tuple[str, ...] = tuple(args.setups or group.setups)
    problems: tuple[str, ...] = tuple(args.problems or group.problems)
    outside_group = [name for name in setups if name not in group.setups]
    outside_group += [name for name in problems if name not in group.problems]
    if outside_group:
        parser.error(f"not part of group {args.group}: {outside_group}")

    settings = BenchmarkSettings(group=args.group, setups=setups, problems=problems)
    if args.quick:
        settings.iterations = QUICK_ITERATIONS
        settings.runs = QUICK_RUNS
        settings.heavy_runs = QUICK_RUNS
        settings.dims = QUICK_DIMS
    if args.dims:
        settings.dims = tuple(args.dims)
    if args.iterations is not None:
        settings.iterations = args.iterations
    if args.runs is not None:
        settings.runs = args.runs
    if args.heavy_runs is not None:
        settings.heavy_runs = args.heavy_runs
    settings.cores = args.cores or count_physical_cores()
    settings.time_objective = not args.no_objective_timing

    counts = (settings.iterations, settings.runs, settings.heavy_runs)
    has_invalid_count: bool = min(counts) < 1
    if has_invalid_count or min(settings.dims) < 1 or settings.cores < 2:
        parser.error("iterations, runs and dims must be >= 1, cores >= 2")
    if CURVE_FIT in problems and any(d % 2 for d in settings.dims):
        parser.error("CurveFit needs even dimensions")
    return settings, args.output, not args.quiet


def main(argv: list[str] | None = None) -> int:
    """Run one benchmark. Returns 1 if a run used a different budget."""
    settings, output, verbose = parse_settings(argv)
    group = GROUPS[settings.group]
    specs = load_setups(settings.setups)
    libraries: tuple[str, ...] = tuple(
        dict.fromkeys(find_library(name) for name in settings.setups)
    )

    print("-" * LINE_WIDTH)
    print(f"BENCHMARK, group {settings.group}: {', '.join(settings.setups)}")
    print(
        f"Iterations = {settings.iterations} | runs = {settings.runs} (CurveFit "
        f"{settings.heavy_runs}) | d = {list(settings.dims)} | cores of parallel "
        f"setups = {settings.cores} | problems "
        f"{'shifted' if group.shifted else 'unshifted'}"
    )
    print("-" * LINE_WIDTH)

    if not check_problem_versions(settings.problems, shifted=group.shifted):
        print("STOPPED: the versions of a problem disagree (see above).")
        return 1
    if "pygmo" in libraries:
        from harness.setups_pygmo import check_pygmo_arrays

        check_pygmo_arrays()

    output.mkdir(parents=True, exist_ok=True)
    session: dict[str, object] = {
        "settings": asdict(settings),
        "setups": {spec.name: spec.description for spec in specs},
        "environment": describe_environment(libraries),
    }
    stamp: str = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_text: str = json.dumps(session, indent=2, default=str)
    (output / f"session_{stamp}.json").write_text(session_text)

    print("Warming up every setup...", flush=True)
    warm_up(specs, settings, problem=settings.problems[0], shifted=group.shifted)

    start: float = time.perf_counter()
    budgets_ok = True
    for d in settings.dims:
        for name in settings.problems:
            stem: str = make_case_stem(settings.group, name, d)
            if check_case_saved(output, stem):
                print(f"\n--- {name}, d = {d}: already saved, skipped ---")
                continue
            case = make_case(name, d, shifted=group.shifted)
            runs: int = settings.heavy_runs if name == CURVE_FIT else settings.runs
            budget: int = case.n * settings.iterations
            print(f"\n--- {name}, d = {d}, n = {case.n}, budget = {budget} ---")
            power_before = read_power()
            case_start: float = time.perf_counter()
            result = run_case(case, specs, settings, runs=runs, verbose=verbose)
            case_info: dict[str, object] = {
                "session": stamp,
                "seconds": time.perf_counter() - case_start,
                "optimum_check": case.optimum_check,
                "lo": case.lo,
                "hi": case.hi,
                "power_before": power_before,
                "power_after": read_power(),
            }
            save_case(output, stem, result.records, result.convergence, case_info)
            is_case_ok: bool = all(record.budget_ok for record in result.records)
            budgets_ok = budgets_ok and is_case_ok
            reference: str = choose_reference(settings.group, settings.setups)
            for line in summarize_case(result, specs, reference=reference):
                print(line, flush=True)

    print("-" * LINE_WIDTH)
    budget_text = "all equal" if budgets_ok else "MISMATCH (see !! lines)"
    print(
        f"FINISHED in {time.perf_counter() - start:.1f} s | budgets: {budget_text} | "
        f"saved in {output.resolve()}"
    )
    return 0 if budgets_ok else 1


if __name__ == "__main__":
    sys.exit(main())
