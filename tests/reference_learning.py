"""Pure-Python versions of the learning methods: the oracle of the learning tests.

Written from the rules in src/pso/learning/README.md, not translated from the
C++. The engine counts and updates step by step. Here, as much as possible is
calculated again in every iteration from every value evaluated so far, without
keeping any state in between: when a particle last chose, and what the personal
bests were at that moment. So a mistake in that bookkeeping shows.

Each method has a function that builds the ``learning`` argument of
``run_reference_pso``.
"""

import importlib.util
import math
import sys
from collections.abc import Callable
from unittest import mock

import numpy as np

from reference_engine import MASK_64, ReferenceSwarm, ReferenceTargets, calc_cell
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
    total_d: int | None = None,
    first_particle: int = 0,
) -> list[int]:
    """The particle to follow in every dimension, chosen in ``iteration``.

    With several swarms, ``total_d`` is the number of dimensions of the problem, and
    ``first_particle`` the number of the swarm's first particle in the run.
    """
    n: int = len(pbest_values)
    numbers_per_cell: int = 3 * (total_d or d) + 2
    cell: int = calc_cell(iteration, first_particle + particle)
    start: int = FIRST_LEARNING_DRAW + numbers_per_cell * cell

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
    parameters: dict[str, float],
    values: np.ndarray,
    *,
    d: int,
    seed: int,
    total_d: int | None = None,
    first_particle: int = 0,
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
    total_d, first_particle : int
        See ``choose_reference_exemplars``.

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
                total_d=total_d,
                first_particle=first_particle,
            )
        )
    return np.array(rows)


def build_comprehensive_rule(
    parameters: dict[str, float],
    *,
    d: int,
    seed: int,
    total_d: int | None = None,
    first_particle: int = 0,
) -> Callable[[ReferenceSwarm], ReferenceTargets]:
    """CLPSO: every dimension follows the personal best of its exemplar."""

    def choose_targets(swarm: ReferenceSwarm) -> ReferenceTargets:
        """Targets of one iteration."""
        exemplars = calc_reference_exemplars(
            parameters,
            swarm.values,
            d=d,
            seed=seed,
            total_d=total_d,
            first_particle=first_particle,
        )
        learned = np.take_along_axis(swarm.pbest_pos, exemplars, axis=0)
        return ReferenceTargets(learned=learned, has_social=False)

    return choose_targets


#### ECLPSO ####


def load_pure_python_inv_cdf() -> Callable[[float], float]:
    """``NormalDist().inv_cdf`` of the standard library, without its C version.

    Python replaces this function by one in C, where the compiler may use fused
    multiply-add (it does in Python 3.15 for macOS on ARM). That changes the last
    bits. In pure Python, every operation is rounded on its own, as in the engine.
    """
    spec = importlib.util.find_spec("statistics")
    statistics = importlib.util.module_from_spec(spec)
    # None makes the import of the C version fail, and the Python version stays.
    with mock.patch.dict(sys.modules, {"_statistics": None}):
        spec.loader.exec_module(statistics)
    return statistics.NormalDist().inv_cdf


calc_inv_cdf: Callable[[float], float] = load_pure_python_inv_cdf()


def calc_ranks(pbest_values: np.ndarray) -> list[int]:
    """Rank of every particle, 1 is the best. Ties go to the lower index."""
    order: list[int] = sorted(
        range(len(pbest_values)), key=lambda jj: (pbest_values[jj], jj)
    )
    ranks: list[int] = [0] * len(order)
    for place, jj in enumerate(order):
        ranks[jj] = place + 1
    return ranks


def calc_ranked_probability(
    parameters: dict[str, float], rank: int, *, n: int, d: int, n_exploited: int
) -> float:
    """Learning probability of the particle with this rank.

    ``n_exploited`` is the number of dimensions that have ever been exploited.
    """
    start, end = parameters["pc_max_start"], parameters["pc_max_end"]
    progress: float = math.log(n_exploited + 1) / math.log(d + 1)
    highest: float = start + (end - start) * progress
    rise = (math.exp(10.0 * (rank - 1) / (n - 1)) - 1.0) / (math.exp(10.0) - 1.0)
    return parameters["pc_min"] + (highest - parameters["pc_min"]) * rise


def build_enhanced_rule(
    parameters: dict[str, float],
    *,
    d: int,
    seed: int,
    width: float,
    total_d: int | None = None,
    first_particle: int = 0,
) -> Callable[[ReferenceSwarm], ReferenceTargets]:
    """ECLPSO. ``width`` is the width of the search range, for exploit_bound."""
    was_exploited: list[np.ndarray] = [np.zeros(d, dtype=bool)]
    n_exploited_before: list[int] = [0]
    # Personal bests and ranks at the start of every iteration.
    history: dict[int, tuple[np.ndarray, list[int]]] = {}

    def choose_targets(swarm: ReferenceSwarm) -> ReferenceTargets:
        """Targets of one iteration."""
        n: int = len(swarm.pbest_val)
        lowest: np.ndarray = np.min(swarm.pbest_pos, axis=0)
        highest: np.ndarray = np.max(swarm.pbest_pos, axis=0)
        interval: np.ndarray = highest - lowest
        is_exploited: np.ndarray = (interval <= parameters["exploit_ratio"]) & (
            interval * width <= parameters["exploit_bound"]
        )
        # Without a personal best for every particle, nothing is known.
        if np.any(np.isinf(swarm.pbest_val) & (swarm.pbest_val > 0)):
            is_exploited = np.zeros(d, dtype=bool)
        was_exploited.append(was_exploited[-1] | is_exploited)
        n_exploited_before.append(int(np.count_nonzero(was_exploited[-1])))

        exemplars: list[list[int]] = []
        for jj in range(n):
            # The probability of the moment when the particle last chose.
            chosen_in: int = find_last_choice(
                swarm.values, jj, parameters["refreshing_gap"]
            )
            if chosen_in not in history:
                bests: np.ndarray = calc_pbest_values(swarm.values[:chosen_in])
                history[chosen_in] = (bests, calc_ranks(bests))
            bests, ranks = history[chosen_in]
            probability: float = (
                calc_ranked_probability(
                    parameters,
                    ranks[jj],
                    n=n,
                    d=d,
                    n_exploited=n_exploited_before[chosen_in],
                )
                if parameters["ranked_probabilities"]
                else calc_learning_probability(parameters, n)[jj]
            )
            exemplars.append(
                choose_reference_exemplars(
                    jj,
                    chosen_in,
                    bests,
                    probability,
                    d=d,
                    seed=seed,
                    total_d=total_d,
                    first_particle=first_particle,
                )
            )
        learned = np.take_along_axis(swarm.pbest_pos, np.array(exemplars), axis=0)
        if not parameters["perturbation"]:
            return ReferenceTargets(learned=learned, has_social=False)

        center: np.ndarray = (lowest + highest) / 2.0
        for jj, kk in zip(*np.nonzero(np.broadcast_to(is_exploited, (n, d)))):
            uniform: float = swarm.r2[jj, kk]
            deviation: float = calc_inv_cdf(uniform) if uniform > 0 else -10.0
            deviation = min(max(deviation, -10.0), 10.0)
            eta: float = 1.0 + parameters["perturbation_std"] * deviation
            learned[jj, kk] = learned[jj, kk] + eta * (center[kk] - learned[jj, kk])
        weight = np.where(is_exploited, parameters["perturbation_inertia"], np.nan)
        return ReferenceTargets(learned=learned, has_social=False, weight=weight)

    return choose_targets


#### DLS ####


def build_dimensional_exemplar(
    evaluate_one: Callable[[np.ndarray], float],
    pbest_pos: np.ndarray,
    pbest_val: float,
    gbest_pos: np.ndarray,
) -> tuple[np.ndarray, float]:
    """One particle learns from the global best, one dimension after the other.

    Returns
    -------
    exemplar : np.ndarray
        The best point found, shape (d,).
    value : float
        Its value.
    """
    exemplar: np.ndarray = pbest_pos.copy()
    value: float = pbest_val
    for kk in range(len(exemplar)):
        if exemplar[kk] == gbest_pos[kk]:
            continue
        trial: np.ndarray = exemplar.copy()
        trial[kk] = gbest_pos[kk]
        trial_value: float = evaluate_one(trial)
        if trial_value < value:
            exemplar, value = trial, trial_value
    return exemplar, value


def build_dimensional_rule(
    evaluate_one: Callable[[np.ndarray], float],
) -> Callable[[ReferenceSwarm], ReferenceTargets]:
    """DLS. ``evaluate_one`` is the objective of one point in the unit box."""
    exemplars: dict[int, np.ndarray] = {}

    def choose_targets(swarm: ReferenceSwarm) -> ReferenceTargets:
        """Targets of one iteration, after the learn step."""
        best_pos, best_val = None, np.inf
        last_values: np.ndarray = swarm.values[-1]
        bests_before: np.ndarray = calc_pbest_values(swarm.values[:-1])
        for jj in range(len(swarm.pbest_val)):
            exemplars.setdefault(jj, swarm.pbest_pos[jj])
            if not last_values[jj] < bests_before[jj]:
                continue
            exemplars[jj], value = build_dimensional_exemplar(
                evaluate_one,
                swarm.pbest_pos[jj],
                swarm.pbest_val[jj],
                swarm.gbest_pos,
            )
            if value < best_val:
                best_pos, best_val = exemplars[jj], value
        learned = np.array([exemplars[jj] for jj in range(len(swarm.pbest_val))])
        return ReferenceTargets(
            learned=learned, has_social=True, trial_pos=best_pos, trial_val=best_val
        )

    return choose_targets
