"""Verification of the PSO algorithm itself, independent of its random numbers.

Every run here is replayed from the points the objective saw (see
pso_testing.py). The replay rebuilds positions, velocities, personal and
global bests, then checks every step against the update equations

    v <- clamp(w v + c1 r1 (pbest - x) + c2 r2 (gbest - x), -vmax, vmax)
    x <- reflect(x + v)                  (unit box, velocity flips at a wall)

for some r1, r2 in [0, 1). No random number is reproduced, so these tests
survive a change of random number generator.

How to read these tests: most of the work is reverse engineering. The C++
engine is treated as a black box; the tests only see the points it asks the
objective to evaluate. From those, pso_testing.py rebuilds in Python what the
engine must have done (velocities from consecutive positions, personal and
global bests with the same strict "<" rule, wall bounces). That replay is an
independent re-implementation of the rules in src/pso/pso.hpp, so if the
engine and the replay disagree on any step, one of them is wrong.

A replay that always agrees would prove nothing, so it is paired with
negative controls (test_the_replay_detects_wrong_coefficients): the same
check must fail when it is given coefficients the run did not use.

This file is verification (does the engine compute the algorithm it claims
to?), not validation (does the algorithm solve problems well?). Validation
is in test_pso_validation.py and test_pso_vs_pymoo.py.
"""

from collections.abc import Callable

import numpy as np
import pytest

import gfo
from pso_testing import (
    KS_CRITICAL_FACTOR,
    UNIT_HI,
    UNIT_LO,
    ETieRule,
    SwarmRecorder,
    calc_ks_uniform,
    calc_swarm_steps,
    evaluate_unit_rastrigin,
    find_velocity_violations,
    record_unit_run,
    replay_bests,
)
from tolerances import (
    RATIO_ATOL,
    RATIO_MIN_DENOMINATOR,
    ROUNDING_ATOL,
    SIMULATION_ATOL,
    ULP_TOL,
)

D = 4
RUN = {"n_particles": 30, "iterations": 60, "seed": 5}
# Below this many checked steps a replay test proves too little.
MIN_CHECKED_STEPS = 3000

COEFFICIENTS: dict[str, dict[str, float]] = {
    "defaults": {
        "inertia": 0.729,
        "acceleration1": 1.49445,
        "acceleration2": 1.49445,
        "max_velocity_rate": 0.15,
    },
    "inertia_only": {
        "inertia": 0.9,
        "acceleration1": 0.0,
        "acceleration2": 0.0,
        "max_velocity_rate": 0.15,
    },
    "asymmetric": {
        "inertia": 0.4,
        "acceleration1": 0.5,
        "acceleration2": 2.0,
        "max_velocity_rate": 0.15,
    },
    "clamp_heavy": {
        "inertia": 1.2,
        "acceleration1": 2.5,
        "acceleration2": 2.5,
        "max_velocity_rate": 0.02,
    },
}


## REVIEWED
def sum_squares_around(centre: float) -> Callable[[np.ndarray], np.ndarray]:
    """Sphere on the unit box with its minimum at x_k = centre."""

    def evaluate(points: np.ndarray) -> np.ndarray:
        """Squared distance of every point to ``centre``."""
        return np.sum((points - centre) ** 2, axis=1)

    return evaluate


## REVIEWED
@pytest.mark.parametrize("initial_velocity_rate", [0.0, 0.02])
@pytest.mark.parametrize("label", list(COEFFICIENTS))
def test_every_velocity_update_follows_the_pso_equations(
    label: str, initial_velocity_rate: float
) -> None:
    """Every checkable step of a run is explained by the update equation.

    The core replay test, on a smooth multimodal landscape, for every
    coefficient set and for a swarm that starts at rest or moving.
    """
    coefficients = COEFFICIENTS[label]
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        D,
        initial_velocity_rate=initial_velocity_rate,
        **RUN,
        **coefficients,
    )
    steps = calc_swarm_steps(
        recorder.stack_points(),
        recorder.stack_values(),
        starts_at_rest=initial_velocity_rate == 0.0,
    )
    violations = find_velocity_violations(steps, **coefficients)

    assert steps.velocity.size > MIN_CHECKED_STEPS
    assert not np.any(violations), f"{violations.sum()} steps break the update"


## REVIEWED
def evaluate_unit_staircase(points: np.ndarray) -> np.ndarray:
    """Piecewise constant landscape on the unit box: exact ties everywhere."""
    return np.sum(np.floor(np.abs(points - 0.3) * 4.0), axis=1)


## REVIEWED
def test_velocity_updates_follow_the_equations_on_plateaus() -> None:
    """The personal and global bests only move on a strict improvement.

    Same check as above, but on a landscape full of exact ties. On a smooth
    landscape ties never happen, so "<" and "<=" look the same; here a "<="
    in the engine would feed the replay the wrong bests and fail the check.
    """
    coefficients = COEFFICIENTS["defaults"]
    recorder, _ = record_unit_run(
        evaluate_unit_staircase, D, initial_velocity_rate=0.02, **RUN, **coefficients
    )
    values = recorder.stack_values()
    steps = calc_swarm_steps(recorder.stack_points(), values, starts_at_rest=False)
    violations = find_velocity_violations(steps, **coefficients)

    assert np.count_nonzero(values[1:] == values[:-1]) > 1000
    assert steps.velocity.size > MIN_CHECKED_STEPS
    assert not np.any(violations), f"{violations.sum()} steps break the update"


def test_the_replay_detects_the_wrong_tie_rule() -> None:
    """Negative control: the plateau check fails if bests move on ties.

    The same staircase run as above is replayed with "<=" instead of "<".
    If that replay still explained every step, the plateau test could not
    tell the two rules apart and would prove nothing about ties.
    """
    coefficients = COEFFICIENTS["defaults"]
    recorder, _ = record_unit_run(
        evaluate_unit_staircase, D, initial_velocity_rate=0.02, **RUN, **coefficients
    )
    steps = calc_swarm_steps(
        recorder.stack_points(),
        recorder.stack_values(),
        starts_at_rest=False,
        tie_rule=ETieRule.MOVE_TO_LATEST,
    )

    assert np.any(find_velocity_violations(steps, **coefficients))


def test_the_two_random_numbers_are_drawn_independently() -> None:
    """r1 and r2 are two separate draws, not one number used twice.

    With r1 == r2 the attraction would be r (c1 a + c2 b), always between 0
    and c1 a + c2 b. When the two pulls point in opposite directions,
    independent draws regularly land outside that range. The replay test
    alone cannot tell the two apart, since both stay within its bounds.
    """
    coefficients = COEFFICIENTS["defaults"]
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        D,
        initial_velocity_rate=0.02,
        **{**RUN, "iterations": 120},
        **{**coefficients, "max_velocity_rate": 1.0},
    )
    steps = calc_swarm_steps(
        recorder.stack_points(), recorder.stack_values(), starts_at_rest=False
    )
    # The two attraction terms without their random numbers: c1 (pbest - x)
    # and c2 (gbest - x). max_velocity_rate=1 above keeps steps unclamped.
    cognitive = coefficients["acceleration1"] * steps.cognitive
    social = coefficients["acceleration2"] * steps.social
    # Only steps where the two pulls point in opposite directions can tell
    # the cases apart (same direction: both give a value inside the range).
    # Pulls that nearly cancel are dropped, their range is too narrow to
    # measure reliably.
    opposed = (cognitive * social < 0.0) & (np.abs(cognitive + social) > 1e-6)
    # With r1 == r2 = r, the attraction would be r * pull, somewhere between
    # 0 and pull.
    pull = (cognitive + social)[opposed]
    # The attraction the engine actually applied: the step minus inertia.
    attraction = (
        steps.velocity - coefficients["inertia"] * steps.previous_velocity
    )[opposed]
    # Steps outside [min(0, pull), max(0, pull)]: impossible with r1 == r2,
    # common with independent draws (the weaker pull gets the larger r).
    outside = (attraction < np.minimum(pull, 0.0) - ROUNDING_ATOL) | (
        attraction > np.maximum(pull, 0.0) + ROUNDING_ATOL
    )

    # Enough opposed steps for the fraction below to mean something
    # (measured about 3700).
    assert opposed.sum() > 500
    # r1 == r2 would give exactly 0 outside. Measured about 0.41 for
    # independent draws over several seeds, so 0.1 leaves a wide margin.
    assert outside.mean() > 0.1

## REVIEWED
@pytest.mark.parametrize(
    ("label", "wrong"),
    [
        ("defaults", {"inertia": 0.779}),
        ("inertia_only", {"inertia": 0.95}),
        ("asymmetric", {"acceleration1": 2.0, "acceleration2": 0.5}),
        ("asymmetric", {"acceleration1": 0.4, "acceleration2": 1.6}),
        ("clamp_heavy", {"max_velocity_rate": 0.03}),
        ("clamp_heavy", {"max_velocity_rate": 0.01}),
    ],
)
def test_the_replay_detects_wrong_coefficients(
    label: str, wrong: dict[str, float]
) -> None:
    """Negative control: the replay check fails for the wrong coefficients.

    A check that passes for any coefficients would prove nothing, so it is
    given values slightly off from the ones the run used and must flag them.
    """
    coefficients = COEFFICIENTS[label]
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin, D, initial_velocity_rate=0.02, **RUN, **coefficients
    )
    steps = calc_swarm_steps(
        recorder.stack_points(), recorder.stack_values(), starts_at_rest=False
    )

    assert np.any(find_velocity_violations(steps, **{**coefficients, **wrong}))


## REVIEWED
def test_velocity_clamp_is_reached_exactly() -> None:
    """Clamped velocities sit exactly on max_velocity_rate, never above.

    The replay only checks speeds within a tolerance of the clamp; this
    checks the clamp value itself, on a run where most steps are clamped.
    """
    coefficients = COEFFICIENTS["clamp_heavy"]
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin, D, initial_velocity_rate=0.02, **RUN, **coefficients
    )
    steps = calc_swarm_steps(
        recorder.stack_points(), recorder.stack_values(), starts_at_rest=False
    )
    speed = np.abs(steps.velocity)
    vmax = coefficients["max_velocity_rate"]

    assert speed.max() == pytest.approx(vmax, abs=ULP_TOL)
    assert np.count_nonzero(np.isclose(speed, vmax, rtol=0.0, atol=ULP_TOL)) > 1000


## REVIEWED
@pytest.mark.parametrize(
    ("acceleration1", "acceleration2"), [(0.3, 0.0), (0.0, 0.3)], ids=["r1", "r2"]
)
def test_random_coefficients_are_uniform_on_the_unit_interval(
    acceleration1: float, acceleration2: float
) -> None:
    """r1 and r2 are uniform on [0, 1), checked with a KS test.

    With one attraction switched off, each free step gives the other random
    number exactly, r = (v - w v_prev) / (c (best - x)), so the draws can be
    recovered and tested for their distribution, not just their range.
    """
    inertia = 0.5
    recorder, _ = record_unit_run(
        sum_squares_around(0.5),
        5,
        n_particles=40,
        iterations=100,
        seed=1,
        inertia=inertia,
        acceleration1=acceleration1,
        acceleration2=acceleration2,
        max_velocity_rate=1.0,
        initial_velocity_rate=0.05,
    )
    steps = calc_swarm_steps(
        recorder.stack_points(), recorder.stack_values(), starts_at_rest=False
    )
    pull = steps.cognitive if acceleration1 > 0.0 else steps.social
    coefficient = acceleration1 + acceleration2
    usable = np.abs(pull) > RATIO_MIN_DENOMINATOR
    samples = (steps.velocity[usable] - inertia * steps.previous_velocity[usable]) / (
        coefficient * pull[usable]
    )

    assert samples.size > 500
    assert samples.min() >= -RATIO_ATOL
    assert samples.max() < 1.0 + RATIO_ATOL
    assert calc_ks_uniform(samples) < KS_CRITICAL_FACTOR / np.sqrt(samples.size)


## REVIEWED
def test_inertia_alone_scales_the_velocity_every_iteration() -> None:
    """Without attraction, every step is exactly v = w v_prev.

    No random term is left, so the update is checked as an equality instead
    of the replay's range.
    """
    inertia = 0.9
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        D,
        inertia=inertia,
        acceleration1=0.0,
        acceleration2=0.0,
        initial_velocity_rate=0.1,
        **RUN,
    )
    steps = calc_swarm_steps(
        recorder.stack_points(), recorder.stack_values(), starts_at_rest=False
    )

    np.testing.assert_allclose(
        steps.velocity, inertia * steps.previous_velocity, rtol=0.0, atol=ROUNDING_ATOL
    )


## REVIEWED
def test_swarm_freezes_without_inertia_and_attraction() -> None:
    """With w = c1 = c2 = 0 the particles never move after iteration 0."""
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        D,
        inertia=0.0,
        acceleration1=0.0,
        acceleration2=0.0,
        **RUN,
    )
    points = recorder.stack_points()

    np.testing.assert_array_equal(points, np.broadcast_to(points[0], points.shape))


def test_particles_bounce_off_the_walls() -> None:
    """Wall reflection: x is set onto the wall and v flips sign.

    The replay skips every bounced step, so bounces are checked here. With
    inertia 1 and no attraction each particle flies straight, and its whole
    path is simulated from its first velocity and compared point by point.
    """
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        3,
        n_particles=10,
        iterations=60,
        seed=2,
        inertia=1.0,
        acceleration1=0.0,
        acceleration2=0.0,
        max_velocity_rate=0.5,
        initial_velocity_rate=0.3,
    )
    points = recorder.stack_points()
    is_interior = (points > UNIT_LO) & (points < UNIT_HI)
    n_iter, n_particles, dims = points.shape

    simulated = np.full(points.shape, np.nan)
    for jj in range(n_particles):
        for kk in range(dims):
            track = is_interior[:, jj, kk]
            # The first two consecutive interior positions give the velocity.
            start = int(np.argmax(track[:-1] & track[1:]))
            x = points[start + 1, jj, kk]
            v = x - points[start, jj, kk]
            simulated[: start + 2, jj, kk] = points[: start + 2, jj, kk]
            for ii in range(start + 2, n_iter):
                x += v
                if x < UNIT_LO:
                    x, v = UNIT_LO, -v
                elif x > UNIT_HI:
                    x, v = UNIT_HI, -v
                simulated[ii, jj, kk] = x

    assert np.count_nonzero(~is_interior) > 100
    np.testing.assert_allclose(points, simulated, rtol=0.0, atol=SIMULATION_ATOL)


def test_first_iteration_skips_the_velocity_update() -> None:
    """Iteration 0 is a burn in: no velocity update is applied.

    The first evaluated points must be identical for every coefficient set,
    since they only depend on the initial positions and velocities.
    """
    first_points = []
    for coefficients in COEFFICIENTS.values():
        settings = {**coefficients, "max_velocity_rate": 0.15}
        recorder, _ = record_unit_run(
            evaluate_unit_rastrigin, D, initial_velocity_rate=0.02, **RUN, **settings
        )
        first_points.append(recorder.batches[0])

    for points in first_points[1:]:
        np.testing.assert_array_equal(points, first_points[0])


@pytest.mark.parametrize(
    ("initial_velocity_rate", "max_velocity_rate", "largest_move"),
    [(0.02, 0.15, 0.02), (0.05, 0.01, 0.01)],
    ids=["initial_rate", "clamped"],
)
def test_initial_velocity_only_nudges_the_initial_positions(
    initial_velocity_rate: float, max_velocity_rate: float, largest_move: float
) -> None:
    """The initial velocity moves the first points by at most its rate.

    Compared with a run that starts at rest (same seed, same initial
    positions), and the move is also capped by the velocity clamp.
    """
    at_rest, _ = record_unit_run(
        evaluate_unit_rastrigin, D, initial_velocity_rate=0.0, **RUN
    )
    nudged, _ = record_unit_run(
        evaluate_unit_rastrigin,
        D,
        initial_velocity_rate=initial_velocity_rate,
        max_velocity_rate=max_velocity_rate,
        **RUN,
    )
    move = np.abs(nudged.batches[0] - at_rest.batches[0])

    assert move.max() <= largest_move + ULP_TOL
    assert move.max() > 0.5 * largest_move


def test_initial_positions_are_uniform_in_the_box() -> None:
    """The initial positions are uniform on the unit box (KS test)."""
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        5,
        n_particles=400,
        iterations=1,
        seed=9,
        initial_velocity_rate=0.0,
    )
    samples = recorder.batches[0].ravel()

    assert calc_ks_uniform(samples) < KS_CRITICAL_FACTOR / np.sqrt(samples.size)


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(UNIT_LO, UNIT_HI), ([-3.0, 0.5, 100.0, -1e-3], [5.0, 0.75, 300.0, 1e-3])],
    ids=["unit_box", "per_dimension_bounds"],
)
def test_result_is_the_running_best_of_every_evaluation(
    lo: float | list[float], hi: float | list[float]
) -> None:
    """The result is the best point ever evaluated, bit for bit.

    loss_history must match the replayed global best after every iteration,
    and best_pos must be exactly the point the objective was given.
    """
    lo_array = np.broadcast_to(np.asarray(lo, dtype=float), (D,))
    hi_array = np.broadcast_to(np.asarray(hi, dtype=float), (D,))

    def evaluate_normalized(points: np.ndarray) -> np.ndarray:
        """Rastrigin of the points mapped back to the unit box."""
        return evaluate_unit_rastrigin((points - lo_array) / (hi_array - lo_array))

    recorder = SwarmRecorder(evaluate_normalized)
    result = gfo.pso(recorder.evaluate, lo, hi, d=D, **RUN)
    points = recorder.stack_points()
    values = recorder.stack_values()
    bests = replay_bests(points, values)
    flat_best = int(np.argmin(values.ravel()))

    np.testing.assert_array_equal(result.loss_history, bests.gbest_val)
    assert result.best_val == values.ravel()[flat_best]
    # Bit for bit: the result maps the best internal position to physical
    # coordinates exactly like the point the objective was given.
    np.testing.assert_array_equal(result.best_pos, points.reshape(-1, D)[flat_best])


def test_ties_keep_the_earliest_best() -> None:
    """On a flat objective the global best stays the first point evaluated."""
    recorder, result = record_unit_run(lambda points: np.zeros(len(points)), D, **RUN)

    np.testing.assert_array_equal(result.best_pos, recorder.batches[0][0])
    assert result.best_val == 0.0


def test_bounds_only_rescale_the_unit_box_search() -> None:
    """Physical bounds only rescale the search, the swarm moves the same.

    A run on uneven per-dimension bounds, mapped back to the unit box, must
    visit the same points as the same run on the unit box.
    """
    lo =np.array([-3.0, 0.5, 100.0, -1e-3])
    hi = np.array([5.0, 0.75, 300.0, 1e-3])
    unit, _ = record_unit_run(evaluate_unit_rastrigin, D, **RUN)
    physical = SwarmRecorder(
        lambda points: evaluate_unit_rastrigin((points - lo) / (hi - lo))
    )
    gfo.pso(physical.evaluate, lo, hi, **RUN)

    np.testing.assert_allclose(
        (physical.stack_points() - lo) / (hi - lo),
        unit.stack_points(),
        rtol=0.0,
        atol=ROUNDING_ATOL,
    )


def test_nan_values_never_become_the_best() -> None:
    """NaN values are never accepted as a personal or global best."""

    def evaluate_with_holes(points: np.ndarray) -> np.ndarray:
        """Rastrigin, but NaN for every point with x_0 > 0.5."""
        values = evaluate_unit_rastrigin(points)
        return np.where(points[:, 0] > 0.5, np.nan, values)

    recorder, result = record_unit_run(evaluate_with_holes, D, **RUN)
    values = recorder.stack_values()
    bests = replay_bests(recorder.stack_points(), values)

    assert np.isfinite(result.best_val)
    assert result.best_val == np.nanmin(values)
    np.testing.assert_array_equal(result.loss_history, bests.gbest_val)


def test_all_nan_objective_reports_no_best() -> None:
    """An all-NaN objective gives best_val = inf at the lower bounds.

    Current behaviour, pinned so a change is deliberate: no value is ever
    accepted, so the best stays at its starting state (origin of the unit
    box, value +inf).
    """
    result = gfo.pso(
        lambda points: np.full(len(points), np.nan), -2.0, 3.0, d=D, **RUN
    )

    assert result.best_val == np.inf
    assert np.all(result.loss_history == np.inf)
    np.testing.assert_array_equal(result.best_pos, np.full(D, -2.0))
