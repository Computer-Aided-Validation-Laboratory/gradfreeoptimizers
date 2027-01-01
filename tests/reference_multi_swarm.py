"""Pure-Python version of CPSO-S_K and CPSO-H_K: the oracle of the multi-swarm tests.

Written from Figures 3 and 5 of van den Bergh and Engelbrecht (2004) and the rules
in src/pso/multi_swarm/README.md, not translated from the C++. The names follow
the paper: the part swarms are P_1 ... P_K, the full swarm is Q, and ``b`` is the
context vector.

The paper evaluates and then moves. gfo moves and then evaluates, so a turn here
is: move, exchange, evaluate, update the bests.

Swarms that move at the same time (``is_parallel``) are not from the paper. They all
see ``b`` and Q as they were at the start of the iteration, and ``b`` is updated at
its end.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from reference_engine import ReferenceSwarm, ReferenceTargets, calc_position
from reference_inertia import draw_unit

# The exchange uses one number per iteration and swarm from here on.
FIRST_EXCHANGE_DRAW = (1 << 63) + (1 << 61)

Learning = Callable[[ReferenceSwarm], ReferenceTargets]


@dataclass(slots=True)
class ReferencePart:
    """One swarm of the reference run.

    Attributes
    ----------
    dims : np.ndarray
        The dimensions it optimizes.
    first_particle : int
        Number of its first particle, counted over all swarms.
    pos, vel, pbest_pos : np.ndarray
        Unit box coordinates, shape (n, len(dims)).
    pbest_val : np.ndarray
        Shape (n,). The values of the time of their evaluation.
    gbest_pos : np.ndarray
        Shape (len(dims),).
    gbest_val : float
        Value of ``gbest_pos`` at the end of the swarm's last turn. The best value
        of a part swarm in its next turn is that of ``b``, which the other swarms
        may have improved.
    values : list of np.ndarray
        Values of every iteration, each of shape (n,).
    learning : callable, optional
        See ``run_reference_pso``.
    """

    dims: np.ndarray
    first_particle: int
    pos: np.ndarray
    vel: np.ndarray
    pbest_pos: np.ndarray
    pbest_val: np.ndarray
    gbest_pos: np.ndarray
    gbest_val: float = np.inf
    values: list[np.ndarray] = field(default_factory=list)
    learning: Learning | None = None


@dataclass(slots=True)
class ReferenceCooperationRun:
    """Everything a reference run produced.

    Attributes
    ----------
    points : np.ndarray
        Points that the particles moved to, one turn after the other, shape
        (turns, n, d).
    trials : list of np.ndarray
        All other evaluated points, each of shape (d,): those of the learning method,
        and the combined points of swarms that move at the same time.
    best_pos : np.ndarray
        Best position, physical coordinates, shape (d,).
    best_val : float
        Best value.
    loss_history : np.ndarray
        Best value after every iteration, shape (iterations,).
    n_exchanged : int
        Number of overwritten particles.
    n_combined, n_rejected : int
        Number of combined points, and of those that were not used.
    """

    points: np.ndarray
    trials: list[np.ndarray]
    best_pos: np.ndarray
    best_val: float
    loss_history: np.ndarray
    n_exchanged: int
    n_combined: int
    n_rejected: int


def split_reference_dimensions(d: int, n_swarms: int) -> list[np.ndarray]:
    """K_1 = d mod K swarms with ceil(d / K) dimensions, the others with floor."""
    sizes: list[int] = [d // n_swarms + 1] * (d % n_swarms)
    sizes += [d // n_swarms] * (n_swarms - d % n_swarms)
    return np.split(np.arange(d), np.cumsum(sizes)[:-1])


def read_draws(
    seed: int, block: int, *, first: int, n: int, k: int, d: int
) -> np.ndarray:
    """Random numbers of a swarm in one block of the stream, shape (n, k, 2).

    Particle ``first + jj`` of the run has a cell for all ``d`` dimensions, of which
    a swarm with ``k`` dimensions uses the first ones.
    """
    return np.array(
        [
            [
                [
                    draw_unit(seed, calc_position(d, block, first + jj, kk, slot))
                    for slot in (0, 1)
                ]
                for kk in range(k)
            ]
            for jj in range(n)
        ]
    )


def run_reference_cooperation(
    objective: Callable[[np.ndarray], np.ndarray],
    lo: float | np.ndarray,
    hi: float | np.ndarray,
    *,
    d: int,
    n_swarms: int,
    is_hybrid: bool,
    is_parallel: bool,
    n_particles: int,
    iterations: int,
    seed: int,
    inertia: Callable[[int, np.ndarray, float], np.ndarray],
    acceleration1: float,
    acceleration2: float,
    max_velocity_rate: float,
    initial_velocity_rate: float,
    build_learning: (
        Callable[[int, int, Callable[[np.ndarray], float]], Learning] | None
    ) = None,
) -> ReferenceCooperationRun:
    """Run CPSO-S_K, or CPSO-H_K if ``is_hybrid``, recreating the run from its seed.

    Inputs
    ------
    objective : callable
        Vectorized objective, points of shape (n, d) -> (n,) values.
    lo, hi : float or np.ndarray
        Bounds, a scalar or one per dimension.
    n_swarms : int
        K, the number of part swarms.
    is_parallel : bool
        Whether all swarms move at the same time instead of taking turns.
    inertia : callable
        Called for every swarm with the iteration, the values of the swarm in all
        iterations before it, shape (iteration, n), and the value of its global best
        at the end of its last turn. Returns the weight of every particle,
        shape (n,).
    build_learning : callable, optional
        Called for every swarm with its number of dimensions, the number of its
        first particle and its objective of one position. Returns the ``learning``
        of ``run_reference_pso``. None is the standard PSO.

    The other inputs are those of ``run_reference_pso``.
    """
    n: int = n_particles
    width: float | np.ndarray = hi - lo
    groups: list[np.ndarray] = split_reference_dimensions(d, n_swarms)
    if is_hybrid:
        groups.append(np.arange(d))

    b: np.ndarray = np.zeros(d)
    b_val: float = np.inf
    trials: list[np.ndarray] = []
    swarms: list[ReferencePart] = []

    def evaluate_trial(dims: np.ndarray, position: np.ndarray) -> float:
        """Value of one position of a swarm in the current context."""
        full: np.ndarray = b.copy()
        full[dims] = position
        trials.append(lo + full * width)
        return float(objective(trials[-1][np.newaxis, :].copy())[0])

    for index, dims in enumerate(groups):
        draws = read_draws(seed, 0, first=index * n, n=n, k=len(dims), d=d)
        swarm = ReferencePart(
            dims=dims,
            first_particle=index * n,
            pos=draws[:, :, 0],
            vel=-initial_velocity_rate + 2.0 * initial_velocity_rate * draws[:, :, 1],
            pbest_pos=np.zeros((n, len(dims))),
            pbest_val=np.full(n, np.inf),
            gbest_pos=np.zeros(len(dims)),
        )
        if build_learning is not None:
            swarm.learning = build_learning(
                len(dims),
                swarm.first_particle,
                lambda position, dims=dims: evaluate_trial(dims, position),
            )
        if index < n_swarms:
            # The first context: the first particle of every part swarm.
            swarm.gbest_pos = swarm.pos[0].copy()
            b[dims] = swarm.gbest_pos
        swarms.append(swarm)

    points: list[np.ndarray] = []
    loss_history: list[float] = []
    n_exchanged: int = 0
    n_combined: int = 0
    n_rejected: int = 0
    for ii in range(iterations):
        improved: list[ReferencePart] = []
        for index, swarm in enumerate(swarms):
            is_part: bool = index < n_swarms
            swarm_best: float = b_val if is_part else swarm.gbest_val

            # The exchange chooses among the first half, without the best particle.
            chosen: int | None = None
            source, source_val = b, b_val
            if is_hybrid and is_part:
                source = swarms[-1].gbest_pos[swarm.dims]
                source_val = swarms[-1].gbest_val
            if is_hybrid and source_val < np.inf:
                candidates = [
                    jj
                    for jj in range(n // 2)
                    if swarm.pbest_pos[jj].tolist() != swarm.gbest_pos.tolist()
                ]
                unit = draw_unit(seed, FIRST_EXCHANGE_DRAW + ii * len(swarms) + index)
                if candidates:
                    chosen = candidates[int(unit * len(candidates))]

            # Move, equations (1) and (2). No velocity update in iteration 0.
            draws = read_draws(
                seed, ii + 1, first=swarm.first_particle, n=n, k=len(swarm.dims), d=d
            )
            trial_pos, trial_val = None, np.inf
            if ii != 0:
                targets = ReferenceTargets(learned=swarm.pbest_pos, has_social=True)
                history: np.ndarray = np.array(swarm.values)
                if swarm.learning is not None:
                    targets = swarm.learning(
                        ReferenceSwarm(
                            iteration=ii,
                            values=history,
                            pbest_pos=swarm.pbest_pos,
                            pbest_val=swarm.pbest_val,
                            gbest_pos=swarm.gbest_pos,
                            gbest_val=swarm_best,
                            r2=draws[:, :, 1],
                        )
                    )
                trial_pos, trial_val = targets.trial_pos, targets.trial_val
                weight: np.ndarray = inertia(ii, history, swarm.gbest_val)
                weight = weight[:, np.newaxis]
                if targets.weight is not None:
                    weight = np.where(np.isnan(targets.weight), weight, targets.weight)
                cognitive = targets.learned - swarm.pos
                swarm.vel = (
                    weight * swarm.vel + acceleration1 * draws[:, :, 0] * cognitive
                )
                if targets.has_social:
                    social = swarm.gbest_pos - swarm.pos
                    swarm.vel = swarm.vel + acceleration2 * draws[:, :, 1] * social
            swarm.vel = np.clip(swarm.vel, -max_velocity_rate, max_velocity_rate)
            moved: np.ndarray = swarm.pos + swarm.vel
            is_outside: np.ndarray = (moved < 0.0) | (moved > 1.0)
            swarm.pos = np.clip(moved, 0.0, 1.0)
            swarm.vel = np.where(is_outside, -swarm.vel, swarm.vel)
            if chosen is not None:
                swarm.pos[chosen] = source
                n_exchanged += 1

            # Evaluate b(j, P_j.x_i) for every particle.
            full: np.ndarray = np.tile(b, (n, 1))
            full[:, swarm.dims] = swarm.pos
            points.append(lo + full * width)
            values = np.asarray(objective(points[-1].copy()), dtype=float)
            swarm.values.append(values)

            for jj in range(n):
                if values[jj] < swarm.pbest_val[jj]:
                    swarm.pbest_val[jj] = values[jj]
                    swarm.pbest_pos[jj] = swarm.pos[jj]
            for jj in range(n):
                if values[jj] < swarm_best:
                    swarm_best = float(values[jj])
                    swarm.gbest_pos = swarm.pos[jj].copy()
            if trial_val < swarm_best:
                swarm_best, swarm.gbest_pos = trial_val, trial_pos.copy()

            swarm.gbest_val = swarm_best
            if is_part and is_parallel:
                if swarm_best < b_val:
                    improved.append(swarm)
            elif is_part:
                # The next swarm already uses the new context.
                b_val = swarm_best
                b[swarm.dims] = swarm.gbest_pos

        # The new parts together if that is better than the best of them alone.
        if improved:
            used: list[ReferencePart] = [min(improved, key=lambda part: part.gbest_val)]
            b_val = used[0].gbest_val
            if len(improved) > 1:
                combined: np.ndarray = b.copy()
                for swarm in improved:
                    combined[swarm.dims] = swarm.gbest_pos
                trials.append(lo + combined * width)
                combined_val = float(objective(trials[-1][np.newaxis, :].copy())[0])
                n_combined += 1
                if combined_val < b_val:
                    b_val, used = combined_val, improved
                else:
                    n_rejected += 1
            for swarm in used:
                b[swarm.dims] = swarm.gbest_pos
        if is_parallel:
            for swarm in swarms[:n_swarms]:
                swarm.gbest_pos, swarm.gbest_val = b[swarm.dims].copy(), b_val
        q_val: float = swarms[-1].gbest_val if is_hybrid else np.inf
        loss_history.append(min(b_val, q_val))

    best_pos, best_val = b, b_val
    if is_hybrid and swarms[-1].gbest_val < b_val:
        best_pos, best_val = swarms[-1].gbest_pos, swarms[-1].gbest_val
    return ReferenceCooperationRun(
        points=np.array(points),
        trials=trials,
        best_pos=lo + best_pos * width,
        best_val=best_val,
        loss_history=np.array(loss_history),
        n_exchanged=n_exchanged,
        n_combined=n_combined,
        n_rejected=n_rejected,
    )
