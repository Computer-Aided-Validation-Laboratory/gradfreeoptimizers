"""Validation: does the optimizer actually solve problems, and as expected?

The verification tests show the engine computes what it should. These show
the result is a working optimizer:

- It reliably solves the problems PSO is known to solve, and converges at
  the expected (linear) rate.
- It beats random search with the same budget by a wide margin.
- It solves textbook problems written independently of gfo.problems, with
  literature minima.
- It scales the right way with the swarm size, contracts onto the optimum,
  handles optima on the boundary, badly scaled dimensions, noise and
  plateaus.

Every performance threshold comes from validation_targets.py, measured per
algorithm with a margin, so a change of random number generator should not
trip them while a real loss of performance does. ALGORITHM picks the entry.
The pymoo comparison is in test_pso_vs_pymoo.py.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

import gfo
from pso_testing import SwarmRecorder
from tolerances import ROUNDING_ATOL
from validation_targets import (
    COMPREHENSIVE_ITERATIONS,
    COMPREHENSIVE_SOLVED_CASES,
    COOPERATIVE_ITERATIONS,
    COOPERATIVE_TOLERANCE,
    DIMENSIONAL_SOLVED_CASES,
    ENHANCED_SOLVED_CASES,
    VALIDATION_TARGETS,
    EAlgorithm,
    HardCase,
    SolvedCase,
)

pytestmark = pytest.mark.validation

SEEDS = range(10)
ITERATIONS = 500
# The algorithm under test and its measured targets.
ALGORITHM = EAlgorithm.STANDARD_GBEST
TARGETS = VALIDATION_TARGETS[ALGORITHM]


def calc_swarm_size(d: int) -> int:
    """Swarm size used by the benchmarks: 20 + 2 d (pymoo's rule of thumb)."""
    return 20 + 2 * d


def calc_errors(
    name: str, d: int, iterations: int = ITERATIONS, **settings: object
) -> np.ndarray:
    """Final error of the C++ problem ``name`` for every seed in SEEDS.

    ``settings`` are further arguments of gfo.pso, none for the default run.
    """
    problem = getattr(gfo.cpp_problems, name)()
    errors = [
        gfo.pso(
            problem,
            problem.lo,
            problem.hi,
            d=d,
            n_particles=calc_swarm_size(d),
            iterations=iterations,
            seed=seed,
            **settings,
        ).best_val
        - problem.f_opt
        for seed in SEEDS
    ]
    return np.array(errors)


@pytest.mark.parametrize(
    "case",
    TARGETS.solved_cases,
    ids=[f"{case.problem}-d{case.d}" for case in TARGETS.solved_cases],
)
def test_reliably_solves_the_problems_pso_should_solve(case: SolvedCase) -> None:
    """Problems a standard PSO solves at this budget are solved in most runs.

    Over 10 seeds, the number of runs within the tolerance must reach
    min_solved. No run may end below the known minimum, which would point to
    a wrong problem or a wrong result.
    """
    errors = calc_errors(case.problem, case.d)

    assert np.all(errors >= -ROUNDING_ATOL), "below the known minimum"
    assert np.count_nonzero(errors < case.tolerance) >= case.min_solved


@pytest.mark.parametrize(
    "case",
    TARGETS.hard_cases,
    ids=[f"{case.problem}-d{case.d}" for case in TARGETS.hard_cases],
)
def test_hard_problems_stay_within_the_expected_error(case: HardCase) -> None:
    """Hard problems end within about twice their measured median error.

    No plain PSO solves these at this budget, so success rates say nothing;
    the median error catches a real loss of performance instead.
    """
    assert np.median(calc_errors(case.problem, case.d)) < case.max_median


@pytest.mark.parametrize(
    "case",
    COMPREHENSIVE_SOLVED_CASES,
    ids=[f"{case.problem}-d{case.d}" for case in COMPREHENSIVE_SOLVED_CASES],
)
def test_comprehensive_learning_solves_problems_with_many_minima(
    case: SolvedCase,
) -> None:
    """CLPSO with the paper's inertia weight finds the global minimum where the
    standard PSO gets stuck (Rastrigin and Schwefel, compared at the same
    budget and inertia weight)."""
    inertia = gfo.InertiaSettings("linear")
    errors = calc_errors(
        case.problem,
        case.d,
        COMPREHENSIVE_ITERATIONS,
        inertia=inertia,
        learning=gfo.LearningSettings("comprehensive"),
    )

    assert np.all(errors >= -ROUNDING_ATOL), "below the known minimum"
    assert np.count_nonzero(errors < case.tolerance) >= case.min_solved
    if case.problem in ("Rastrigin", "Schwefel"):
        standard = calc_errors(
            case.problem, case.d, COMPREHENSIVE_ITERATIONS, inertia=inertia
        )
        assert np.median(errors) < 1e-3 * np.median(standard)


@pytest.mark.parametrize(
    "case",
    ENHANCED_SOLVED_CASES,
    ids=[f"{case.problem}-d{case.d}" for case in ENHANCED_SOLVED_CASES],
)
def test_enhanced_comprehensive_learning_is_more_precise(case: SolvedCase) -> None:
    """ECLPSO solves the problems of CLPSO with a smaller error, at the same
    budget and inertia weight."""
    errors, comprehensive = (
        calc_errors(
            case.problem,
            case.d,
            COMPREHENSIVE_ITERATIONS,
            inertia=gfo.InertiaSettings("linear"),
            learning=gfo.LearningSettings(method),
        )
        for method in ("enhanced_comprehensive", "comprehensive")
    )

    assert np.all(errors >= -ROUNDING_ATOL), "below the known minimum"
    assert np.count_nonzero(errors < case.tolerance) >= case.min_solved
    assert np.median(errors) < 1e-2 * np.median(comprehensive)


@pytest.mark.parametrize(
    "case",
    DIMENSIONAL_SOLVED_CASES,
    ids=[f"{case.problem}-d{case.d}" for case in DIMENSIONAL_SOLVED_CASES],
)
def test_dimensional_learning_solves_simple_problems(case: SolvedCase) -> None:
    """DLS solves what the standard PSO solves as well."""
    errors = calc_errors(
        case.problem, case.d, learning=gfo.LearningSettings("dimensional")
    )

    assert np.all(errors >= -ROUNDING_ATOL), "below the known minimum"
    assert np.count_nonzero(errors < case.tolerance) >= case.min_solved


def test_shared_trials_solve_separable_problems_with_many_minima() -> None:
    """DLS improves one dimension at a time and shares good trials, which finds
    the minimum of Rastrigin. The standard PSO gets stuck there."""
    learning = gfo.LearningSettings("dimensional")

    assert np.median(calc_errors("Rastrigin", 10, learning=learning)) < 1e-6
    assert np.median(calc_errors("Rastrigin", 10)) > 1.0


@pytest.mark.parametrize("parallel_swarms", [False, True])
@pytest.mark.parametrize("method", list(COOPERATIVE_ITERATIONS))
def test_cooperative_swarms_solve_separable_problems(
    method: str, parallel_swarms: bool
) -> None:
    """With one dimension per swarm, CPSO always finds the minimum of Rastrigin.
    The standard PSO gets stuck with as many evaluations."""
    multiswarm = gfo.MultiSwarmSettings(
        method, n_swarms=10, parallel_swarms=parallel_swarms
    )
    iterations = COOPERATIVE_ITERATIONS[method]
    errors = calc_errors("Rastrigin", 10, iterations, multiswarm=multiswarm)

    assert np.all(errors >= -ROUNDING_ATOL), "below the known minimum"
    assert np.max(errors) < COOPERATIVE_TOLERANCE
    assert np.median(calc_errors("Rastrigin", 10)) > 1.0


def calc_random_search_errors(name: str, d: int) -> np.ndarray:
    """Random search with the PSO budget: error for every seed in SEEDS."""
    problem = gfo.problems.EXAMPLE_PROBLEMS[name]()
    n_points = calc_swarm_size(d) * ITERATIONS
    errors = []
    for seed in SEEDS:
        points = np.random.default_rng(seed).uniform(
            problem.lo, problem.hi, size=(n_points, d)
        )
        errors.append(problem.evaluate(points).min() - problem.f_opt)
    return np.array(errors)


# Every example problem in 2D and 10D, except the ones the algorithm's
# targets exempt (with the reason in validation_targets.py).
RANDOM_SEARCH_CASES = [
    (name, d)
    for name in gfo.problems.EXAMPLE_PROBLEMS
    for d in (2, 10)
    if name not in TARGETS.random_search_exempt
]


@pytest.mark.parametrize(
    ("name", "d"),
    RANDOM_SEARCH_CASES,
    ids=[f"{name}-d{d}" for name, d in RANDOM_SEARCH_CASES],
)
def test_beats_random_search_with_the_same_budget(name: str, d: int) -> None:
    """PSO beats random search with the same number of evaluations by far.

    The weakest useful check of an optimizer: its median error must be at
    most random_search_ratio times the median error of random search.
    """
    pso_median = np.median(calc_errors(name, d))
    random_median = np.median(calc_random_search_errors(name, d))

    assert pso_median <= TARGETS.random_search_ratio * random_median


def test_schwefel_beats_random_search_in_ten_dimensions() -> None:
    """Schwefel 10D: PSO beats random search, if only slightly.

    Schwefel is exempt from the test above (see validation_targets.py); in 10D
    PSO still wins, just not by the same margin.
    """
    assert np.median(calc_errors("Schwefel", 10)) < np.median(
        calc_random_search_errors("Schwefel", 10)
    )


def test_converges_linearly_on_a_sphere() -> None:
    """On a sphere the error falls linearly on a log scale.

    For every seed, the error must fall by min_decades_per_100_iterations
    every 100 iterations and end below sphere_final_error.
    """
    problem = gfo.cpp_problems.Sphere()
    for seed in SEEDS:
        loss = gfo.pso(
            problem, problem.lo, problem.hi, d=5, iterations=300, seed=seed
        ).loss_history
        decades = np.log10(loss[[99, 199, 299]])

        assert np.all(np.diff(decades) < -TARGETS.min_decades_per_100_iterations)
        assert loss[-1] < TARGETS.sphere_final_error


@pytest.mark.parametrize(("name", "d"), [("Sphere", 50), ("Ellipsoid", 30)])
def test_solves_high_dimensional_convex_problems(name: str, d: int) -> None:
    """Convex problems are solved in high dimensions too (Sphere 50D,
    Ellipsoid 30D), to the value and to the position."""
    problem = getattr(gfo.cpp_problems, name)()
    for seed in range(3):
        result = gfo.pso(
            problem,
            problem.lo,
            problem.hi,
            d=d,
            n_particles=calc_swarm_size(d),
            iterations=1000,
            seed=seed,
        )

        assert result.best_val < TARGETS.high_dim_error
        np.testing.assert_allclose(
            result.best_pos,
            problem.calc_x_opt(d),
            atol=TARGETS.high_dim_position_atol,
        )


def test_more_particles_find_better_minima() -> None:
    """A bigger swarm finds better minima on a multimodal problem.

    Median error on Rastrigin 5D over 20 seeds must fall from 5 to 20 to 80
    particles. Measured medians: 6.0, 2.5 and 0.50.
    """
    problem = gfo.cpp_problems.Rastrigin()
    medians = []
    for n_particles in (5, 20, 80):
        errors = [
            gfo.pso(
                problem,
                problem.lo,
                problem.hi,
                d=5,
                n_particles=n_particles,
                iterations=300,
                seed=seed,
            ).best_val
            for seed in range(20)
        ]
        medians.append(np.median(errors))

    assert medians[0] > medians[1] > medians[2]


def test_swarm_contracts_onto_the_optimum() -> None:
    """The whole swarm, not just its best, contracts onto the optimum.

    The spread of the particles must shrink by contraction_ratio and the
    swarm must end centred on the optimum.
    """
    centre = 0.3
    recorder = SwarmRecorder(lambda points: np.sum((points - centre) ** 2, axis=1))
    result = gfo.pso(recorder.evaluate, 0.0, 1.0, d=5, iterations=200, seed=0)
    points = recorder.stack_points()
    spread = points.std(axis=1).mean(axis=1)

    assert spread[0] > 0.2
    assert spread[-1] < TARGETS.contraction_ratio * spread[0]
    np.testing.assert_allclose(
        points[-1].mean(axis=0), centre, atol=TARGETS.contraction_centre_atol
    )
    np.testing.assert_allclose(
        result.best_pos, centre, atol=TARGETS.contraction_best_atol
    )


@dataclass(slots=True)
class TextbookProblem:
    """A 2D test function from the optimization literature.

    Written here independently of gfo.problems, with literature minima.

    Attributes
    ----------
    evaluate : callable
        Points of shape (n, d) -> (n,) values.
    lo, hi : list of float
        Search domain, per dimension.
    f_opt : float
        Global minimum value.
    x_opts : list of tuple of float
        Every global minimizer.
    """

    evaluate: Callable[[np.ndarray], np.ndarray]
    lo: list[float]
    hi: list[float]
    f_opt: float
    x_opts: list[tuple[float, ...]]


def evaluate_booth(x: np.ndarray) -> np.ndarray:
    """Booth function. Minimum 0 at (1, 3). One point per row of x."""
    return (x[:, 0] + 2 * x[:, 1] - 7) ** 2 + (2 * x[:, 0] + x[:, 1] - 5) ** 2


def evaluate_matyas(x: np.ndarray) -> np.ndarray:
    """Matyas function. Minimum 0 at (0, 0). One point per row of x."""
    return 0.26 * (x[:, 0] ** 2 + x[:, 1] ** 2) - 0.48 * x[:, 0] * x[:, 1]


def evaluate_himmelblau(x: np.ndarray) -> np.ndarray:
    """Himmelblau's function. Minimum 0 at four points, e.g. (3, 2)."""
    return (x[:, 0] ** 2 + x[:, 1] - 11) ** 2 + (x[:, 0] + x[:, 1] ** 2 - 7) ** 2


def evaluate_goldstein_price(x: np.ndarray) -> np.ndarray:
    """Goldstein-Price function. Minimum 3 at (0, -1). One point per row of x."""
    a, b = x[:, 0], x[:, 1]
    first = 1 + (a + b + 1) ** 2 * (
        19 - 14 * a + 3 * a**2 - 14 * b + 6 * a * b + 3 * b**2
    )
    second = 30 + (2 * a - 3 * b) ** 2 * (
        18 - 32 * a + 12 * a**2 + 48 * b - 36 * a * b + 27 * b**2
    )
    return first * second


def evaluate_beale(x: np.ndarray) -> np.ndarray:
    """Beale function. Minimum 0 at (3, 0.5). One point per row of x."""
    a, b = x[:, 0], x[:, 1]
    return (
        (1.5 - a + a * b) ** 2
        + (2.25 - a + a * b**2) ** 2
        + (2.625 - a + a * b**3) ** 2
    )


def evaluate_mccormick(x: np.ndarray) -> np.ndarray:
    """McCormick function. Minimum -1.9133 at (-0.54719, -1.54719)."""
    a, b = x[:, 0], x[:, 1]
    return np.sin(a + b) + (a - b) ** 2 - 1.5 * a + 2.5 * b + 1


def evaluate_three_hump_camel(x: np.ndarray) -> np.ndarray:
    """Three-hump camel function. Minimum 0 at (0, 0). One point per row of x."""
    a, b = x[:, 0], x[:, 1]
    return 2 * a**2 - 1.05 * a**4 + a**6 / 6 + a * b + b**2


def evaluate_levi13(x: np.ndarray) -> np.ndarray:
    """Levi function N.13. Minimum 0 at (1, 1). One point per row of x."""
    a, b = x[:, 0], x[:, 1]
    return (
        np.sin(3 * np.pi * a) ** 2
        + (a - 1) ** 2 * (1 + np.sin(3 * np.pi * b) ** 2)
        + (b - 1) ** 2 * (1 + np.sin(2 * np.pi * b) ** 2)
    )


def evaluate_easom(x: np.ndarray) -> np.ndarray:
    """Easom function. Minimum -1 at (pi, pi). One point per row of x."""
    a, b = x[:, 0], x[:, 1]
    return -np.cos(a) * np.cos(b) * np.exp(-((a - np.pi) ** 2 + (b - np.pi) ** 2))


# McCormick's minimizer is x = 1/2 - pi/3, y = x - 1.
MCCORMICK_X = 0.5 - np.pi / 3.0
TEXTBOOK_PROBLEMS: dict[str, TextbookProblem] = {
    "booth": TextbookProblem(evaluate_booth, [-10, -10], [10, 10], 0.0, [(1, 3)]),
    "matyas": TextbookProblem(evaluate_matyas, [-10, -10], [10, 10], 0.0, [(0, 0)]),
    "himmelblau": TextbookProblem(
        evaluate_himmelblau,
        [-5, -5],
        [5, 5],
        0.0,
        [
            (3.0, 2.0),
            (-2.805118, 3.131312),
            (-3.779310, -3.283186),
            (3.584428, -1.848126),
        ],
    ),
    "goldstein_price": TextbookProblem(
        evaluate_goldstein_price, [-2, -2], [2, 2], 3.0, [(0, -1)]
    ),
    "beale": TextbookProblem(evaluate_beale, [-4.5, -4.5], [4.5, 4.5], 0.0, [(3, 0.5)]),
    "mccormick": TextbookProblem(
        evaluate_mccormick,
        [-1.5, -3],
        [4, 4],
        np.sin(2 * MCCORMICK_X - 1) + 1 - 1.5 * MCCORMICK_X + 2.5 * (MCCORMICK_X - 1)
        + 1,
        [(MCCORMICK_X, MCCORMICK_X - 1)],
    ),
    "three_hump_camel": TextbookProblem(
        evaluate_three_hump_camel, [-5, -5], [5, 5], 0.0, [(0, 0)]
    ),
    "levi13": TextbookProblem(evaluate_levi13, [-10, -10], [10, 10], 0.0, [(1, 1)]),
    "easom": TextbookProblem(
        evaluate_easom, [-100, -100], [100, 100], -1.0, [(np.pi, np.pi)]
    ),
}


@pytest.mark.parametrize("name", list(TEXTBOOK_PROBLEMS))
def test_solves_textbook_problems(name: str) -> None:
    """Literature test functions are solved to their published minima.

    Written in this file, independently of gfo.problems, so a mistake in the
    example problems cannot hide a mistake in the optimizer.
    """
    problem = TEXTBOOK_PROBLEMS[name]
    for seed in range(5):
        result = gfo.pso(
            problem.evaluate,
            problem.lo,
            problem.hi,
            n_particles=40,
            iterations=300,
            seed=seed,
        )
        distances = [
            np.abs(result.best_pos - np.array(x_opt)).max() for x_opt in problem.x_opts
        ]

        assert result.best_val == pytest.approx(
            problem.f_opt, abs=TARGETS.textbook_f_atol
        )
        assert min(distances) < TARGETS.textbook_x_atol


def test_finds_every_minimum_of_himmelblau_across_seeds() -> None:
    """Across seeds, PSO finds each of Himmelblau's four global minima.

    A swarm biased towards one region would keep finding the same minimum;
    over 20 seeds all four must turn up.
    """
    problem = TEXTBOOK_PROBLEMS["himmelblau"]
    found = set()
    for seed in range(20):
        result = gfo.pso(
            problem.evaluate,
            problem.lo,
            problem.hi,
            n_particles=40,
            iterations=200,
            seed=seed,
        )
        distances = [
            np.abs(result.best_pos - np.array(x_opt)).max() for x_opt in problem.x_opts
        ]
        found.add(int(np.argmin(distances)))

    assert found == {0, 1, 2, 3}


def test_ends_on_a_stationary_minimum_of_styblinski_tang() -> None:
    """Every coordinate ends on one of Styblinski-Tang's two 1D minima.

    Separable with two minima per dimension, only one of them global: PSO does
    not always find the global one (measured 2 of 10 in 5D), but it must never
    stop between minima.
    """
    minima_1d = np.array([-2.903534027771178, 2.746802732850583])
    for seed in range(5):
        result = gfo.pso(
            lambda x: 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x, axis=1),
            -5.0,
            5.0,
            d=5,
            n_particles=40,
            iterations=300,
            seed=seed,
        )
        distance = np.abs(result.best_pos[:, np.newaxis] - minima_1d).min(axis=1)

        assert np.all(distance < TARGETS.stationary_atol)


@pytest.mark.parametrize(
    ("target", "expected"),
    [([4.9, -4.9, 4.9], [4.9, -4.9, 4.9]), ([10.0, -10.0, 10.0], [5.0, -5.0, 5.0])],
    ids=["near_corner", "outside_the_box"],
)
def test_finds_optima_on_or_beyond_the_boundary(
    target: list[float], expected: list[float]
) -> None:
    """Optima near a corner, or outside the box, are found at the boundary.

    With the optimum outside the bounds, the best feasible point is the
    nearest corner, which the reflecting walls must let the swarm reach.
    """
    goal = np.array(target)
    result = gfo.pso(
        lambda x: np.sum((x - goal) ** 2, axis=1), -5.0, 5.0, d=3, iterations=300
    )

    np.testing.assert_allclose(
        result.best_pos, expected, rtol=0.0, atol=TARGETS.boundary_atol
    )


def test_linear_objective_ends_exactly_on_the_lower_corner() -> None:
    """A linear objective ends exactly on the lower corner, bit for bit.

    Reflection sets a particle exactly onto the wall, so the corner itself is
    evaluated and must come back as best_pos with no rounding.
    """
    lo = np.array([-1.0, 2.0, -300.0])
    hi = np.array([3.0, 2.5, 100.0])
    result = gfo.pso(lambda x: np.sum(x, axis=1), lo, hi, iterations=200)

    np.testing.assert_array_equal(result.best_pos, lo)


def test_badly_scaled_dimensions_are_solved_in_their_own_units() -> None:
    """Bounds spanning 9 orders of magnitude are solved equally well.

    The search runs in the unit box, so every dimension is solved to the same
    relative accuracy, whatever its physical width.
    """
    lo = np.array([0.0, -1e3, 5.0, -1e-6])
    hi = np.array([1e-3, 1e3, 6.0, 1e-6])
    width = hi - lo
    optimum = lo + np.array([0.31, 0.62, 0.17, 0.83]) * width
    result = gfo.pso(
        lambda x: np.sum(((x - optimum) / width) ** 2, axis=1),
        lo,
        hi,
        n_particles=30,
        iterations=300,
    )

    np.testing.assert_allclose(
        (result.best_pos - optimum) / width, 0.0, atol=TARGETS.scaled_atol
    )


@pytest.mark.parametrize(
    ("noise", "max_error"),
    TARGETS.noise_max_errors,
    ids=[f"{noise:g}" for noise, _ in TARGETS.noise_max_errors],
)
def test_noisy_objective_still_lands_near_the_optimum(
    noise: float, max_error: float
) -> None:
    """With noise on the objective, PSO still ends near the optimum.

    The best value is then partly luck, so only the position is checked.
    """
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        result = gfo.pso(
            lambda x: np.sum((x - 1.0) ** 2, axis=1) + rng.normal(0.0, noise, len(x)),
            -5.0,
            5.0,
            d=3,
            n_particles=30,
            iterations=300,
            seed=seed,
        )

        assert np.abs(result.best_pos - 1.0).max() < max_error


def test_finds_the_bottom_plateau_of_a_staircase() -> None:
    """On a piecewise constant objective, PSO finds the lowest step.

    There is no slope anywhere, only the comparisons between values. The
    bottom step is |x_k - 0.3| < 0.1 for every k.
    """
    for seed in range(5):
        result = gfo.pso(
            lambda x: np.sum(np.floor(np.abs(x - 0.3) * 10.0), axis=1),
            -5.0,
            5.0,
            d=4,
            n_particles=30,
            iterations=200,
            seed=seed,
        )

        assert result.best_val == 0.0
        assert np.abs(result.best_pos - 0.3).max() < 0.1
