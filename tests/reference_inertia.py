"""Pure-Python versions of every inertia method: the oracle of the inertia tests.

Written from the formulas in src/pso/inertia/README.md, not translated from the
C++. Two functions, one per kind of method:

- calc_reference_schedule: the weights known before the run, all iterations at
  once.
- calc_reference_weights: the weights that depend on the swarm, for one
  iteration. Calculated from every value evaluated so far, without keeping any
  state in between. The engine updates its ranking and personal bests step by
  step, so a mistake in that bookkeeping shows.
"""

import math

import numpy as np

from reference_engine import MASK_64, MIX, STEP, calc_stream_start, mix, to_unit

# Methods whose weights are calculated at the end of every iteration.
SWARM_METHODS = ("success_rate", "global_best", "iteration_fitness", "rank")
# Methods that use exp, log10 or cos. Those differ in the last bit between math
# libraries, so their weights are only compared to rounding.
TRANSCENDENTAL_METHODS = (
    "exponential_1",
    "exponential_2",
    "exponential_regulated",
    "logarithmic",
    "oscillating",
)
# The inertia numbers start here in the run's stream, two per iteration.
FIRST_INERTIA_DRAW = 1 << 63
# The logistic map stops being chaotic from these.
FROZEN_CHAOS = (0.0, 0.25, 0.5, 0.75, 1.0)


def draw_unit(seed: int, position: int) -> float:
    """Read one number of the run's stream, as a double on [0, 1)."""
    state: int = (calc_stream_start(seed) + (position + 1) * STEP) & MASK_64
    return to_unit(mix(state, state ^ MIX))


def calc_chaotic_sequence(seed: int, iterations: int) -> np.ndarray:
    """The chaotic number z of every iteration, shape (iterations,)."""
    sequence: np.ndarray = np.full(iterations, np.nan)
    z: float = draw_unit(seed, FIRST_INERTIA_DRAW + 1)
    for ii in range(1, iterations):
        if z in FROZEN_CHAOS:
            z = draw_unit(seed, FIRST_INERTIA_DRAW + 2 * ii + 1)
        z = 4.0 * z * (1.0 - z)
        sequence[ii] = z
    return sequence


def calc_reference_schedule(
    method: str, parameters: dict[str, float], *, iterations: int, seed: int
) -> np.ndarray:
    """Weights of a method that is known before the run.

    Inputs
    ------
    method : str
        Any method that is not in SWARM_METHODS.
    parameters : dict of str to float
        Every parameter of the method.
    iterations, seed : int
        The gfo.pso settings of the same names.

    Returns
    -------
    np.ndarray
        Weight of every iteration, shape (iterations,). NaN for iteration 0.
    """
    p: dict[str, float] = parameters
    total: int = iterations
    chaos: np.ndarray = np.empty(0)
    if method.startswith("chaotic"):
        chaos = calc_chaotic_sequence(seed, iterations)

    weights: np.ndarray = np.full(iterations, np.nan)
    for ii in range(1, iterations):
        uniform: float = draw_unit(seed, FIRST_INERTIA_DRAW + 2 * ii)
        match method:
            case "constant":
                weights[ii] = p["weight"]
            case "linear":
                weights[ii] = p["w_start"] - (p["w_start"] - p["w_end"]) * ii / total
            case "exponential_1":
                decay: float = math.exp(-ii / (total / 10.0))
                weights[ii] = p["w_end"] + (p["w_start"] - p["w_end"]) * decay
            case "exponential_2":
                decay = math.exp(-((ii / (total / 4.0)) ** 2))
                weights[ii] = p["w_end"] + (p["w_start"] - p["w_end"]) * decay
            case "exponential_regulated":
                scale: float = p["w_max"] - p["w_min"] - p["d1"]
                weights[ii] = scale * math.exp(1.0 / (1.0 + p["d2"] * ii / total))
            case "logarithmic":
                growth: float = math.log10(1.0 + 9.0 * ii / total)
                weights[ii] = p["w_start"] + (p["w_end"] - p["w_start"]) * growth
            case "oscillating":
                last: float = p["oscillating_fraction"] * total
                period: float = 2.0 * last / (3.0 + 2.0 * p["k"])
                middle: float = (p["w_min"] + p["w_max"]) / 2.0
                amplitude: float = (p["w_max"] - p["w_min"]) / 2.0
                wave: float = math.cos(2.0 * math.pi * ii / period)
                weights[ii] = p["w_min"] if ii >= last else middle + amplitude * wave
            case "random":
                weights[ii] = 0.5 + uniform / 2.0
            case "chaotic_linear":
                left: float = (p["w_start"] - p["w_end"]) * (total - ii) / total
                weights[ii] = left + p["w_end"] * chaos[ii]
            case "chaotic_random":
                weights[ii] = 0.5 * uniform + 0.5 * chaos[ii]
            case _:
                raise ValueError(f"No reference schedule for {method!r}")
    return weights


def calc_ratio(a: float, b: float) -> float:
    """Smaller magnitude over larger magnitude. 0 for opposite signs, 1 for
    equal values."""
    if a == b:
        return 1.0
    if (a < 0.0) != (b < 0.0):
        return 0.0
    return min(abs(a), abs(b)) / max(abs(a), abs(b))


def calc_finite_mean(values: np.ndarray) -> float | None:
    """Mean of the finite values, added up one after the other. np.sum adds in
    another order, which changes the last bits."""
    finite: np.ndarray = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.cumsum(finite)[-1]) / finite.size


def calc_reference_weights(
    method: str,
    parameters: dict[str, float],
    values: np.ndarray,
    gbest_val: float | None = None,
) -> np.ndarray:
    """Weights of the next iteration for a method that depends on the swarm.

    Inputs
    ------
    method : str
        A method in SWARM_METHODS.
    parameters : dict of str to float
        Every parameter of the method.
    values : np.ndarray
        Every objective value so far, shape (finished iterations, n).
    gbest_val : float, optional
        Value of the global best. Only needed with several swarms, where the
        other swarms can improve it. By default the smallest value so far.

    Returns
    -------
    np.ndarray
        Weight of every particle, shape (n,).
    """
    p: dict[str, float] = parameters
    n: int = values.shape[1]
    # A NaN value never becomes a personal best.
    comparable: np.ndarray = np.where(np.isnan(values), np.inf, values)
    pbest: np.ndarray = comparable.min(axis=0)
    previous_pbest: np.ndarray = np.full(n, np.inf)
    if len(values) > 1:
        previous_pbest = comparable[:-1].min(axis=0)

    match method:
        case "success_rate":
            rate: float = int(np.count_nonzero(pbest < previous_pbest)) / n
            return np.full(n, p["w_min"] + (p["w_max"] - p["w_min"]) * rate)
        case "global_best":
            mean: float | None = calc_finite_mean(pbest)
            best_val: float = float(pbest.min()) if gbest_val is None else gbest_val
            ratio: float = 0.0 if mean is None else calc_ratio(best_val, mean)
            return np.full(n, p["offset"] - ratio)
        case "iteration_fitness":
            latest: np.ndarray = values[-1]
            mean = calc_finite_mean(latest)
            aggregation: float = 0.0
            if mean is not None:
                best: float = float(latest[np.isfinite(latest)].min())
                aggregation = calc_ratio(best, mean)
            speed: np.ndarray = np.array(
                [
                    calc_ratio(new, old) if np.isfinite(old) else 1.0
                    for new, old in zip(pbest, previous_pbest, strict=True)
                ]
            )
            swarm_part: float = p["w_initial"] + p["beta"] * aggregation
            return swarm_part - p["alpha"] * (1.0 - speed)
        case "rank":
            # Rank 1 is the best. lexsort: by personal best, then by index.
            order: np.ndarray = np.lexsort((np.arange(n), pbest))
            ranks: np.ndarray = np.empty(n)
            ranks[order] = np.arange(1, n + 1)
            return p["w_min"] + (p["w_max"] - p["w_min"]) * ranks / n
    raise ValueError(f"No reference weights for {method!r}")
