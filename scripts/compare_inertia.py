"""Compare every inertia method: how well it solves problems, and what it costs.

Usage (after building the extension):

    python scripts/compare_inertia.py
    python scripts/compare_inertia.py --seeds 10 --iterations 1000

Runs every method of gfo.InertiaSettings with its default parameters on the
built-in C++ problems, and prints three Markdown tables:

1. Per method: how often it solved a problem in 2, 10 and 30 dimensions, and
   its mean place among all methods (1 = always the smallest median error).
2. The median error on every problem in 10 dimensions.
3. The time of one iteration, serial and with worker processes.

This is a quick comparison on a few test functions with one budget, not a
benchmark study: another budget or problem can change the order.
"""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import gfo
from gfo import _pso
from gfo.parallel_settings import count_physical_cores

PROBLEMS = (
    "Sphere",
    "Ellipsoid",
    "Rosenbrock",
    "Rastrigin",
    "Ackley",
    "Griewank",
    "Schwefel",
)
DIMENSIONS = (2, 10, 30)
TABLE_DIMENSION = 10
# A run counts as solved when its error is below this.
SOLVED_ERROR = 1e-8

TIMING_PARTICLES = 1000
TIMING_DIMENSION = 10
TIMING_ITERATIONS = 500
TIMING_REPEATS = 15


def calc_error(method: str, name: str, d: int, seed: int, iterations: int) -> float:
    """Final error of one run: best value minus the known minimum."""
    problem = getattr(gfo.cpp_problems, name)()
    result = gfo.pso(
        problem,
        problem.lo,
        problem.hi,
        d=d,
        n_particles=20 + 2 * d,
        iterations=iterations,
        seed=seed,
        inertia=gfo.InertiaSettings(method),
    )
    return result.best_val - problem.f_opt


def evaluate_sphere(points: np.ndarray) -> np.ndarray:
    """A cheap vectorized Python objective, so the optimizer's own time shows."""
    return np.sum(points * points, axis=1)


def measure_iteration_times(methods: list[str], workers: int) -> dict[str, float]:
    """Fastest time of one iteration in microseconds, for every method.

    The methods take turns, so a slow moment of the machine does not hit only
    one of them.
    """
    parallel_settings = None if workers == 1 else gfo.ParallelSettings(workers=workers)
    fastest: dict[str, float] = dict.fromkeys(methods, np.inf)
    for _, method in itertools.product(range(TIMING_REPEATS), methods):
        result = gfo.pso(
            evaluate_sphere,
            -5.12,
            5.12,
            d=TIMING_DIMENSION,
            n_particles=TIMING_PARTICLES,
            iterations=TIMING_ITERATIONS,
            inertia=gfo.InertiaSettings(method),
            parallel=parallel_settings,
        )
        time_us: float = 1e6 * result.diagnostics.total_s / TIMING_ITERATIONS
        fastest[method] = min(fastest[method], time_us)
    return fastest


def print_table(header: list[str], rows: list[list[str]]) -> None:
    """Print a Markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def main() -> None:
    """Run the comparison and print the tables."""
    parser = argparse.ArgumentParser(description="Compare the inertia methods.")
    parser.add_argument("--seeds", type=int, default=30, help="Runs per case.")
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    methods: list[str] = list(_pso.inertia_methods())
    cores: int = count_physical_cores()

    # errors: shape=(method, problem, dimension, seed). A C++ run releases the
    # GIL, so plain threads use all cores.
    cases = list(
        itertools.product(methods, PROBLEMS, DIMENSIONS, range(args.seeds))
    )
    with ThreadPoolExecutor(cores) as pool:
        flat = list(pool.map(lambda case: calc_error(*case, args.iterations), cases))
    errors: np.ndarray = np.array(flat).reshape(
        len(methods), len(PROBLEMS), len(DIMENSIONS), args.seeds
    )
    solved: np.ndarray = 100.0 * np.mean(errors < SOLVED_ERROR, axis=(1, 3))
    # Errors below the solved limit count as equal, so nobody wins by rounding.
    medians: np.ndarray = np.maximum(np.median(errors, axis=3), SOLVED_ERROR)
    # Place of every method per problem and dimension, ties share their mean.
    is_better: np.ndarray = medians[:, np.newaxis] > medians[np.newaxis]
    is_equal: np.ndarray = medians[:, np.newaxis] == medians[np.newaxis]
    places: np.ndarray = is_better.sum(axis=1) + (is_equal.sum(axis=1) + 1) / 2

    print(
        f"{args.iterations} iterations, 20 + 2 d particles, {args.seeds} seeds, "
        f"{len(PROBLEMS)} problems, solved = error < {SOLVED_ERROR:g}\n"
    )
    print_table(
        ["Method", *(f"solved, d = {d}" for d in DIMENSIONS), "mean place"],
        [
            [f"`{method}`", *(f"{value:.0f} %" for value in solved[ii])]
            + [f"{places[ii].mean():.1f}"]
            for ii, method in enumerate(methods)
        ],
    )

    column: int = DIMENSIONS.index(TABLE_DIMENSION)
    raw_medians: np.ndarray = np.median(errors[:, :, column], axis=2)
    print(f"Median error, d = {TABLE_DIMENSION}\n")
    print_table(
        ["Method", *PROBLEMS],
        [
            [f"`{method}`", *(f"{value:.1e}" for value in raw_medians[ii])]
            for ii, method in enumerate(methods)
        ],
    )

    print(
        f"Time of one iteration, {TIMING_PARTICLES} particles, "
        f"d = {TIMING_DIMENSION}, cheap Python objective\n"
    )
    serial: dict[str, float] = measure_iteration_times(methods, 1)
    parallel: dict[str, float] = measure_iteration_times(methods, cores)
    print_table(
        ["Method", "serial", f"{cores} workers"],
        [
            [f"`{method}`", f"{serial[method]:.0f} us", f"{parallel[method]:.0f} us"]
            for method in methods
        ],
    )


if __name__ == "__main__":
    main()
