"""Pure-Python version of the comprehensive learning method (CLPSO): the oracle
of the learning tests.

Written from the rules in src/pso/learning/README.md, not translated from the
C++. The exemplars of an iteration are calculated from every value evaluated so
far, without keeping any state in between: when a particle last chose, and what
the personal bests were at that moment, is worked out again each time. The
engine counts and updates step by step, so a mistake in that bookkeeping shows.
"""

import math

import numpy as np

from reference_engine import MASK_64, calc_cell
from reference_inertia import draw_unit

# The learning numbers start here in the run's stream, 3 d + 2 per iteration
# and particle.
FIRST_LEARNING_DRAW = (1 << 63) + (1 << 62)


def calc_learning_probability(
    parameters: dict[str, float], n_particles: int
) -> np.ndarray:
    """Pc of every particle, shape (n,): from pc_min to pc_max."""
    pc_min, pc_max = parameters["pc_min"], parameters["pc_max"]
    rises = [
        (math.exp(10.0 * jj / (n_particles - 1)) - 1.0) / (math.exp(10.0) - 1.0)
        for jj in range(n_particles)
    ]
    return np.array([pc_min + (pc_max - pc_min) * rise for rise in rises])


def calc_pbest_values(values: np.ndarray) -> np.ndarray:
    """Personal best values after these iterations, shape (k, n) -> (n,).

    NaN is never a best, and without any value the best is inf.
    """
    comparable: np.ndarray = np.where(np.isnan(values), np.inf, values)
    return np.min(comparable, axis=0, initial=np.inf)


def find_last_choice(values: np.ndarray, particle: int, refreshing_gap: float) -> int:
    """Iteration in which a particle last chose its exemplars.

    Inputs
    ------
    values : np.ndarray
        Values of all iterations before the current one, shape (k, n), k >= 1.
    particle : int
        The particle.
    refreshing_gap : float
        Failures in a row before it chooses again.
    """
    last_choice: int = 1
    failures: int = 0
    for ii in range(1, len(values)):
        # Did iteration ii improve on everything before it?
        best_before: float = calc_pbest_values(values[:ii])[particle]
        failures = 0 if values[ii, particle] < best_before else failures + 1
        if failures >= refreshing_gap:
            last_choice, failures = ii + 1, 0
    return last_choice


def choose_reference_exemplars(
    particle: int,
    iteration: int,
    pbest_values: np.ndarray,
    probability: float,
    *,
    d: int,
    seed: int,
) -> list[int]:
    """The particle to follow in every dimension, chosen in ``iteration``."""
    n: int = len(pbest_values)
    start: int = FIRST_LEARNING_DRAW + (3 * d + 2) * calc_cell(iteration, particle)

    def draw_from(candidates: list[int], place: int) -> int:
        """Pick one of the candidates with one random number."""
        unit: float = draw_unit(seed, (start + place) & MASK_64)
        return candidates[int(unit * len(candidates))]

    others: list[int] = [jj for jj in range(n) if jj != particle]
    exemplars: list[int] = [particle] * d
    for kk in range(d):
        if draw_unit(seed, (start + 3 * kk) & MASK_64) >= probability:
            continue
        first: int = draw_from(others, 3 * kk + 1)
        second: int = draw_from([jj for jj in others if jj != first], 3 * kk + 2)
        is_first_better: bool = pbest_values[first] < pbest_values[second]
        exemplars[kk] = first if is_first_better else second
    if exemplars == [particle] * d:
        exemplars[draw_from(list(range(d)), 3 * d)] = draw_from(others, 3 * d + 1)
    return exemplars


def calc_reference_exemplars(
    parameters: dict[str, float], values: np.ndarray, *, d: int, seed: int
) -> np.ndarray:
    """The exemplars every particle uses in the iteration after ``values``.

    Inputs
    ------
    parameters : dict of str to float
        Every parameter of the comprehensive method.
    values : np.ndarray
        Values of all iterations so far, shape (iteration, n).
    d, seed : int
        The gfo.pso settings of the same names.

    Returns
    -------
    np.ndarray
        Particle numbers, shape (n, d).
    """
    n: int = values.shape[1]
    probabilities: np.ndarray = calc_learning_probability(parameters, n)
    rows: list[list[int]] = []
    for jj in range(n):
        chosen_in: int = find_last_choice(values, jj, parameters["refreshing_gap"])
        rows.append(
            choose_reference_exemplars(
                jj,
                chosen_in,
                calc_pbest_values(values[:chosen_in]),
                probabilities[jj],
                d=d,
                seed=seed,
            )
        )
    return np.array(rows)
