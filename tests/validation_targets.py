"""Expected performance of every optimizer variant, used by the validation tests.

tolerances.py holds the numerical limits of floating point, the same for
every algorithm. This file holds what each algorithm is expected to achieve:
how often it solves a problem, how large its error may be, how fast it
converges. Those differ between variants (a ring topology converges slower
on a sphere but gets stuck less on Rastrigin), so each variant gets its own
ValidationTargets entry in VALIDATION_TARGETS, measured for that variant.

How the numbers are set: run the variant over more seeds than the tests use
(e.g. 20 instead of 10), record what it achieves, then set each target with
a margin, so a change of random numbers does not trip it but a real loss of
performance does. Write the measured value next to every target.

Adding a variant:

1. Add it to EAlgorithm.
2. Measure it as above and add its ValidationTargets to VALIDATION_TARGETS.
3. Point the validation tests at it (for now the ALGORITHM constant in
   test_pso_validation.py and test_pso_vs_pymoo.py; later the tests can be
   parametrized over every entry).

Algorithm-independent sanity checks stay as they are: every variant must
beat random search (random_search_ratio sets by how much) and must not
solve problems significantly less often than pymoo's PSO.
"""

from dataclasses import dataclass
from enum import Enum


class EAlgorithm(Enum):
    """Optimizer variants with measured validation targets."""

    # Standard PSO: global best topology and Clerc-Kennedy coefficients, the
    # defaults of gfo.pso.
    STANDARD_GBEST = "standard_gbest"


@dataclass(frozen=True, slots=True)
class SolvedCase:
    """A problem the algorithm should solve in most runs.

    Attributes
    ----------
    problem : str
        Name in gfo.problems.EXAMPLE_PROBLEMS.
    d : int
        Dimension.
    tolerance : float
        A run counts as solved when f - f_opt is below this.
    min_solved : int
        Runs out of 10 seeds that must be solved.
    """

    problem: str
    d: int
    tolerance: float
    min_solved: int


@dataclass(frozen=True, slots=True)
class HardCase:
    """A problem the algorithm is not expected to solve at this budget.

    Attributes
    ----------
    problem : str
        Name in gfo.problems.EXAMPLE_PROBLEMS.
    d : int
        Dimension.
    max_median : float
        Median of f - f_opt over 10 seeds must stay below this.
    """

    problem: str
    d: int
    max_median: float


@dataclass(frozen=True, slots=True)
class SolvableCase:
    """A problem compared with pymoo's PSO by success rate.

    Attributes
    ----------
    problem : str
        Name in gfo.problems.EXAMPLE_PROBLEMS.
    d : int
        Dimension.
    tolerance : float
        A run counts as solved when f - f_opt is below this.
    """

    problem: str
    d: int
    tolerance: float


@dataclass(frozen=True, slots=True)
class ValidationTargets:
    """Every performance target of one algorithm.

    Attributes
    ----------
    solved_cases : tuple of SolvedCase
        Problems solved in most runs (test_reliably_solves_...).
    hard_cases : tuple of HardCase
        Problems with a bounded median error (test_hard_problems_...).
    random_search_ratio : float
        Median error / median error of random search with the same budget
        must be below this.
    random_search_exempt : tuple of str
        Problems left out of the random search comparison, with the reason
        next to the value.
    min_decades_per_100_iterations : float
        Sphere 5D: the error must fall by at least this many powers of ten
        every 100 iterations.
    sphere_final_error : float
        Sphere 5D: error after 300 iterations must be below this.
    high_dim_error : float
        Sphere 50D, Ellipsoid 30D: final error must be below this.
    high_dim_position_atol : float
        ... and best_pos within this of the minimum.
    contraction_ratio : float
        Final spread of the swarm / initial spread must be below this.
    contraction_centre_atol : float
        Mean of the final swarm within this of the optimum.
    contraction_best_atol : float
        best_pos within this of the optimum.
    textbook_f_atol : float
        Textbook problems: best_val within this of the literature minimum.
    textbook_x_atol : float
        ... and best_pos within this of a literature minimizer.
    stationary_atol : float
        Styblinski-Tang: every coordinate within this of a 1D minimum.
    boundary_atol : float
        Optima on or beyond the boundary found to within this.
    scaled_atol : float
        Badly scaled bounds: position error / width below this.
    noise_max_errors : tuple of (float, float)
        (noise level, largest allowed position error) pairs.
    pymoo_solvable_cases : tuple of SolvableCase
        Problems compared with pymoo by success rate.
    pymoo_median_ratio : float
        Hard problems: median error / pymoo's median error below this.
    """

    solved_cases: tuple[SolvedCase, ...]
    hard_cases: tuple[HardCase, ...]
    random_search_ratio: float
    random_search_exempt: tuple[str, ...]
    min_decades_per_100_iterations: float
    sphere_final_error: float
    high_dim_error: float
    high_dim_position_atol: float
    contraction_ratio: float
    contraction_centre_atol: float
    contraction_best_atol: float
    textbook_f_atol: float
    textbook_x_atol: float
    stationary_atol: float
    boundary_atol: float
    scaled_atol: float
    noise_max_errors: tuple[tuple[float, float], ...]
    pymoo_solvable_cases: tuple[SolvableCase, ...]
    pymoo_median_ratio: float


#### STANDARD PSO, GLOBAL BEST ####
# Measured on 2026-11-18, still valid for the random number generator introduced on
# 2026-12-04 (wyrand).
STANDARD_GBEST_TARGETS = ValidationTargets(
    # Measured on 20 seeds: every case solved 19 or 20 times out of 20,
    # Griewank 2D 12 of 20 (a local minimum at 7.4e-3 next to the global
    # one).
    solved_cases=(
        SolvedCase("Sphere", 2, 1e-12, 10),
        SolvedCase("Sphere", 10, 1e-12, 10),
        SolvedCase("Ellipsoid", 2, 1e-12, 10),
        SolvedCase("Ellipsoid", 10, 1e-12, 10),
        SolvedCase("Rosenbrock", 2, 1e-8, 10),
        SolvedCase("Rastrigin", 2, 1e-8, 8),
        SolvedCase("Ackley", 2, 1e-8, 10),
        SolvedCase("Ackley", 10, 1e-8, 10),
        SolvedCase("Griewank", 2, 1e-8, 3),
    ),
    # About twice the measured median: Rosenbrock 2.5, Rastrigin 9.0,
    # Griewank 0.065, Schwefel 1450.
    hard_cases=(
        HardCase("Rosenbrock", 10, 6.0),
        HardCase("Rastrigin", 10, 20.0),
        HardCase("Griewank", 10, 0.15),
        HardCase("Schwefel", 10, 2500.0),
    ),
    # Measured worst case 0.13 (Rastrigin 10D), most cases 1e-3 or far below.
    random_search_ratio=0.25,
    # Schwefel's minimum sits in a corner far from the next best basin, which
    # traps PSO. In 2D random search beats PSO and pymoo's PSO alike (median
    # 118 vs 2.5); in 10D PSO wins only slightly (ratio 0.83), checked by
    # test_schwefel_beats_random_search_in_ten_dimensions instead.
    random_search_exempt=("Schwefel",),
    # Measured about 7 decades per 100 iterations.
    min_decades_per_100_iterations=4.0,
    sphere_final_error=1e-15,
    high_dim_error=1e-10,
    high_dim_position_atol=1e-5,
    # Measured: the spread shrinks from 0.28 to 1.6e-7 of the domain width.
    contraction_ratio=1e-4,
    contraction_centre_atol=1e-4,
    contraction_best_atol=1e-6,
    textbook_f_atol=1e-9,
    # Himmelblau's minimizers are only given to 6 decimals in the literature.
    textbook_x_atol=1e-5,
    stationary_atol=1e-6,
    boundary_atol=1e-9,
    scaled_atol=1e-8,
    # Measured worst position error over 5 seeds: 0.013 and 0.044.
    noise_max_errors=((1e-3, 0.05), (1e-2, 0.1)),
    pymoo_solvable_cases=(
        SolvableCase("Sphere", 2, 1e-12),
        SolvableCase("Sphere", 10, 1e-8),
        SolvableCase("Ellipsoid", 2, 1e-12),
        SolvableCase("Ellipsoid", 10, 1e-7),
        SolvableCase("Rosenbrock", 2, 1e-6),
        SolvableCase("Rastrigin", 2, 1e-6),
        SolvableCase("Ackley", 2, 1e-6),
        SolvableCase("Ackley", 10, 1e-3),
        SolvableCase("Griewank", 2, 1e-6),
        SolvableCase("Schwefel", 2, 1e-3),
    ),
    # Measured 0.6-1.1.
    pymoo_median_ratio=2.0,
)

VALIDATION_TARGETS: dict[EAlgorithm, ValidationTargets] = {
    EAlgorithm.STANDARD_GBEST: STANDARD_GBEST_TARGETS,
}


#### COMPREHENSIVE LEARNING (CLPSO) ####
# A learning method, combined with a falling inertia weight as in its paper.
# It is slower than the standard PSO on simple problems by design, so it is
# only asked for what it is made for: problems with many minima.
# Measured on 2026-12-25 on 40 seeds, 40 particles, 1500 iterations. Largest
# error: Sphere 1.2e-13, Rastrigin 4.6e-6, Ackley 7.8e-6, Schwefel 2.0e-7.
# The standard PSO with the same inertia weight and budget solves Rastrigin
# once in 40 runs and Schwefel never.
COMPREHENSIVE_ITERATIONS = 1500
COMPREHENSIVE_SOLVED_CASES: tuple[SolvedCase, ...] = (
    SolvedCase("Sphere", 10, 1e-10, 10),
    SolvedCase("Rastrigin", 10, 1e-4, 9),
    SolvedCase("Ackley", 10, 1e-4, 10),
    SolvedCase("Schwefel", 10, 1e-5, 9),
)


#### ENHANCED COMPREHENSIVE LEARNING (ECLPSO) ####
# Same budget and inertia weight as for CLPSO. It is more precise, because the
# swarm searches closely once it agrees on a dimension.
# Measured on 2026-12-31 on 40 seeds. Largest error: Sphere 0, Rastrigin
# 3.4e-8, Ackley 4.4e-16. Schwefel: 39 of 40 solved, the other one 1.2e2.
ENHANCED_SOLVED_CASES: tuple[SolvedCase, ...] = (
    SolvedCase("Sphere", 10, 1e-20, 10),
    SolvedCase("Rastrigin", 10, 1e-6, 9),
    SolvedCase("Ackley", 10, 1e-13, 10),
    SolvedCase("Schwefel", 10, 1e-5, 8),
)


#### SEVERAL SWARMS (CPSO-S_K and CPSO-H_K) ####
# One dimension per swarm, which suits separable problems. About as many
# evaluations as the standard PSO with 500 iterations: 10 swarms with 50, and
# 11 swarms with 45 iterations.
# Measured on 2027-01-02 on 40 seeds, Rastrigin in 10 dimensions, 40 particles
# per swarm. Largest error: cooperative 1.2e-6, cooperative_hybrid 2.3e-6. The
# standard PSO has a median of 9.5. With parallel_swarms: 6.7e-6 and 4.5e-6.
COOPERATIVE_ITERATIONS: dict[str, int] = {"cooperative": 50, "cooperative_hybrid": 45}
COOPERATIVE_TOLERANCE = 1e-4


#### DIMENSIONAL LEARNING (DLS) ####
# Default inertia weight, 500 iterations.
# Measured on 2026-12-31 on 40 seeds. Largest error: Sphere 0, Ackley 4.4e-16.
# Rastrigin: 27 of 40 solved, none without share_trials.
DIMENSIONAL_SOLVED_CASES: tuple[SolvedCase, ...] = (
    SolvedCase("Sphere", 10, 1e-20, 10),
    SolvedCase("Ackley", 10, 1e-13, 10),
)
