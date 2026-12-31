"""Pure-Python reference version of the PSO engine: the test oracle.

Everything the C++ engine does to produce a run, written again here from the
algorithm description (not translated from the C++), so that a run can be
recreated from its seed and compared with the engine bit for bit:

- wyrand, the random number generator, started from the seed spread out by
  splitmix64's finalizer and run sequentially with Python integers. Unlike
  the engine it has no random access, so a match also proves the engine's
  jump formula.
- The stream layout: which position of the stream every random number of a
  run takes.
- The PSO itself: initialization, velocity update (skipped in iteration 0),
  clamp, move, wall reflection, mapping to the bounds, personal and global
  bests.

Element-wise numpy operations in the same order as the engine give the same
IEEE double results, so the comparison is exact, provided the engine is built
without fused multiply-add contraction (scripts/build.py passes
-ffp-contract=off).

Slow (Python integers), so only for the small runs of the tests.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

#### WYRAND ####
# wyhash final version 4.3 (github.com/wangyi-fudan/wyhash), _wyp[0] and
# _wyp[1]. Written out here rather than read from the engine, so a typo on
# either side shows.
STEP = 0x2D358DCCAA6C78A5
MIX = 0x8BB84B93962EACC9
MASK_64 = (1 << 64) - 1
# splitmix64 finalizer (Stafford's Mix13), spreads the seed over all states.
SPREAD_SHIFTS = (30, 27, 31)
SPREAD_MULTIPLIERS = (0xBF58476D1CE4E5B9, 0x94D049BB133111EB)
# Doubles keep the top 53 bits of a draw.
UNIT_SHIFT = 11
UNIT_SCALE = 2.0**-53


def mix(a: int, b: int) -> int:
    """128-bit product of two 64-bit numbers, low half XOR high half."""
    product: int = a * b
    return (product & MASK_64) ^ (product >> 64)


def calc_stream_start(seed: int) -> int:
    """Start state of the stream for a seed: the splitmix64 finalizer.

    Seeding wyrand with the raw seed would make the streams of nearby seeds
    (s, s + 1) strongly correlated; the finalizer spreads seeds over all 2^64
    states and is a bijection, so different seeds keep different streams.
    """
    state: int = seed & MASK_64
    for shift, multiplier in zip(SPREAD_SHIFTS, SPREAD_MULTIPLIERS):
        state = ((state ^ (state >> shift)) * multiplier) & MASK_64
    return state ^ (state >> SPREAD_SHIFTS[-1])


def generate_bits(seed: int, count: int) -> Iterator[int]:
    """The first ``count`` numbers of the run's stream for ``seed``.

    Sequential, exactly like upstream wyrand from the spread seed: add STEP
    to the state, return the mixed state.
    """
    state: int = calc_stream_start(seed)
    for _ in range(count):
        state = (state + STEP) & MASK_64
        yield mix(state, state ^ MIX)


def to_unit(bits: int) -> float:
    """A 64-bit draw as a double on [0, 1): top 53 bits times 2^-53."""
    return (bits >> UNIT_SHIFT) * UNIT_SCALE


#### STREAM LAYOUT ####
# Block 0 initializes the swarm, block i + 1 is iteration i. Every
# (block, particle) pair owns one cell of 2 d numbers: per dimension
# (position, velocity) in block 0, (r1, r2) afterwards.


def calc_cell(block: int, particle: int) -> int:
    """Cantor pairing of (block, particle): a different cell for every pair."""
    diagonal: int = block + particle
    return diagonal * (diagonal + 1) // 2 + particle


def calc_position(d: int, block: int, particle: int, dim: int, slot: int) -> int:
    """Position in the run's stream of one random number."""
    return 2 * d * calc_cell(block, particle) + 2 * dim + slot


#### PSO ####


@dataclass(slots=True)
class ReferenceSwarm:
    """What a learning method can see before the particles move.

    Attributes
    ----------
    iteration : int
        The iteration that starts now, 1 or later.
    values : np.ndarray
        Values of all iterations before it, shape (iteration, n).
    pbest_pos, pbest_val : np.ndarray
        Personal bests, unit box coordinates, shapes (n, d) and (n,).
    gbest_pos : np.ndarray
        Global best position, unit box coordinates, shape (d,).
    gbest_val : float
        Its value.
    r2 : np.ndarray
        The second random numbers of this iteration, shape (n, d).
    """

    iteration: int
    values: np.ndarray
    pbest_pos: np.ndarray
    pbest_val: np.ndarray
    gbest_pos: np.ndarray
    gbest_val: float
    r2: np.ndarray


@dataclass(slots=True)
class ReferenceTargets:
    """What a learning method decides before the particles move.

    Attributes
    ----------
    learned : np.ndarray
        Target of the cognitive influence, shape (n, d).
    has_social : bool
        Whether the global best attracts the particles too.
    weight : np.ndarray or None
        Inertia weight per dimension, NaN where the run's own weight applies,
        shape (d,). None: the run's own weight everywhere.
    trial_pos, trial_val : np.ndarray, float
        Best point that the method evaluated itself, unit box coordinates. The
        value is inf if there is none.
    """

    learned: np.ndarray
    has_social: bool
    weight: np.ndarray | None = None
    trial_pos: np.ndarray | None = None
    trial_val: float = np.inf


@dataclass(slots=True)
class ReferenceRun:
    """Everything a reference run produced.

    Attributes
    ----------
    points : np.ndarray
        Every evaluated point, physical coordinates, shape (iterations, n, d).
    values : np.ndarray
        Their objective values, shape (iterations, n).
    best_pos : np.ndarray
        Best position, physical coordinates, shape (d,).
    best_val : float
        Best value.
    loss_history : np.ndarray
        Best value found after every iteration, shape (iterations,).
    """

    points: np.ndarray
    values: np.ndarray
    best_pos: np.ndarray
    best_val: float
    loss_history: np.ndarray


def run_reference_pso(
    objective: Callable[[np.ndarray], np.ndarray],
    lo: float | list[float],
    hi: float | list[float],
    *,
    d: int,
    n_particles: int,
    iterations: int,
    seed: int,
    inertia: float | Callable[[int, np.ndarray], np.ndarray],
    acceleration1: float,
    acceleration2: float,
    max_velocity_rate: float,
    initial_velocity_rate: float,
    learning: Callable[[ReferenceSwarm], ReferenceTargets] | None = None,
    share_trials: bool = False,
) -> ReferenceRun:
    """Run the PSO in pure Python, recreating the engine's run from its seed.

    Inputs
    ------
    objective : callable
        Vectorized objective, points of shape (n, d) -> (n,) values.
    lo, hi : float or list of float
        Bounds, a scalar or one per dimension.
    inertia : float or callable
        A constant weight, or a function that is called with the iteration and
        the values of all iterations before it, shape (iteration, n), and
        returns the weight of every particle, shape (n,).
    learning : callable, optional
        None is the standard PSO. Otherwise a function that is called before
        every move but the first and returns the targets of the particles.
    share_trials : bool
        Whether the best point evaluated by ``learning`` itself can become the
        global best, at the end of the iteration.
    d, n_particles, iterations, seed, acceleration1, acceleration2,
    max_velocity_rate, initial_velocity_rate
        The gfo.pso settings of the same names.

    Returns
    -------
    ReferenceRun
        The run.
    """
    n: int = n_particles
    lo_array: np.ndarray = np.broadcast_to(np.asarray(lo, dtype=float), (d,))
    hi_array: np.ndarray = np.broadcast_to(np.asarray(hi, dtype=float), (d,))
    width: np.ndarray = hi_array - lo_array

    # The stream up to the run's last random number, cell (iterations, n - 1).
    count: int = calc_position(d, iterations, n - 1, d - 1, 1) + 1
    units: np.ndarray = np.array([to_unit(bits) for bits in generate_bits(seed, count)])

    def read_block(block: int) -> np.ndarray:
        """Read one block of the stream: shape (n, d, 2), last axis = slot."""
        cells: list[np.ndarray] = []
        for jj in range(n):
            start: int = calc_position(d, block, jj, 0, 0)
            cells.append(units[start : start + 2 * d].reshape(d, 2))
        return np.stack(cells)

    # Initialization: position uniform on [0, 1), velocity on [-rate, rate).
    initial: np.ndarray = read_block(0)
    pos: np.ndarray = initial[:, :, 0].copy()
    vel: np.ndarray = (
        -initial_velocity_rate + 2.0 * initial_velocity_rate * initial[:, :, 1]
    )

    pbest_pos: np.ndarray = np.zeros((n, d))
    pbest_val: np.ndarray = np.full(n, np.inf)
    gbest_pos: np.ndarray = np.zeros(d)
    gbest_val: float = np.inf
    trial_pos: np.ndarray = np.zeros(d)
    trial_val: float = np.inf

    points: np.ndarray = np.empty((iterations, n, d))
    values: np.ndarray = np.empty((iterations, n))
    loss_history: np.ndarray = np.empty(iterations)
    for ii in range(iterations):
        draws: np.ndarray = read_block(ii + 1)
        r1: np.ndarray = draws[:, :, 0]
        r2: np.ndarray = draws[:, :, 1]
        targets = ReferenceTargets(learned=pbest_pos, has_social=True)
        if learning is not None and ii != 0:
            targets = learning(
                ReferenceSwarm(
                    iteration=ii,
                    values=values[:ii],
                    pbest_pos=pbest_pos,
                    pbest_val=pbest_val,
                    gbest_pos=gbest_pos,
                    gbest_val=gbest_val,
                    r2=r2,
                )
            )
        if targets.trial_val < trial_val:
            trial_pos, trial_val = targets.trial_pos, targets.trial_val
        cognitive: np.ndarray = targets.learned - pos
        social: np.ndarray = gbest_pos - pos

        # Iteration 0 is a burn in: no velocity update, the clamp still runs.
        if ii != 0:
            weight: float | np.ndarray = (
                inertia(ii, values[:ii])[:, np.newaxis]
                if callable(inertia)
                else inertia
            )
            if targets.weight is not None:
                weight = np.where(np.isnan(targets.weight), weight, targets.weight)
            vel = weight * vel + acceleration1 * r1 * cognitive
            if targets.has_social:
                vel = vel + acceleration2 * r2 * social
        vel = np.clip(vel, -max_velocity_rate, max_velocity_rate)
        pos = pos + vel

        # Reflect at the walls of the unit box: onto the wall, velocity flips.
        below: np.ndarray = pos < 0.0
        above: np.ndarray = pos > 1.0
        pos = np.where(below, 0.0, np.where(above, 1.0, pos))
        vel = np.where(below | above, -vel, vel)

        physical: np.ndarray = lo_array + pos * width
        batch_values: np.ndarray = np.asarray(objective(physical.copy()), dtype=float)

        # The bests are updated after every particle has moved, so within an
        # iteration all of them see the same ones.
        # Bests only move on a strict improvement, the global best scans the
        # particles in order.
        improved: np.ndarray = batch_values < pbest_val
        pbest_val = np.where(improved, batch_values, pbest_val)
        pbest_pos = np.where(improved[:, np.newaxis], pos, pbest_pos)
        for jj in range(n):
            if pbest_val[jj] < gbest_val:
                gbest_val = float(pbest_val[jj])
                gbest_pos = pbest_pos[jj].copy()
        if share_trials and trial_val < gbest_val:
            gbest_pos, gbest_val = trial_pos, trial_val

        points[ii] = physical
        values[ii] = batch_values
        loss_history[ii] = min(gbest_val, trial_val)

    is_trial_best: bool = trial_val < gbest_val
    best_pos: np.ndarray = trial_pos if is_trial_best else gbest_pos
    return ReferenceRun(
        points=points,
        values=values,
        best_pos=lo_array + best_pos * width,
        best_val=min(gbest_val, trial_val),
        loss_history=loss_history,
    )
