"""Verification of the inertia methods (gfo.InertiaSettings).

These tests ask whether every method computes the weight it claims to, on any
number of workers and threads, and for any objective. They never ask whether a
method finds a minimum: some of the published ones are expected to do badly,
and that is not a bug. scripts/compare_inertia.py compares how well they do.

Every test runs for every method in the C++ table (_pso.inertia_methods), so a
new method cannot be forgotten: without a formula in reference_inertia.py its
tests fail.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

import gfo
from gfo import _pso
from gfo.constants import pso_defaults
from gfo.inertia_settings import InertiaMethod
from pso_testing import (
    UNIT_HI,
    UNIT_LO,
    SwarmRecorder,
    calc_swarm_steps,
    evaluate_unit_rastrigin,
    find_velocity_violations,
    record_unit_run,
)
from reference_engine import ReferenceRun, run_reference_pso
from reference_inertia import (
    FROZEN_CHAOS,
    SWARM_METHODS,
    TRANSCENDENTAL_METHODS,
    calc_chaotic_sequence,
    calc_reference_schedule,
    calc_reference_weights,
)
from tolerances import IMPLEMENTATION_RTOL

METHODS: dict[str, dict[str, float]] = _pso.inertia_methods()
SCHEDULED_METHODS = [name for name in METHODS if name not in SWARM_METHODS]
PER_PARTICLE_METHODS = ("iteration_fitness", "rank")
README = Path(gfo.__file__).resolve().parents[1] / "pso" / "inertia" / "README.md"

RUN = {"d": 3, "n_particles": 14, "iterations": 40, "seed": 7}
COEFFICIENTS = {
    "acceleration1": pso_defaults.DEFAULT_ACCELERATION,
    "acceleration2": pso_defaults.DEFAULT_ACCELERATION,
    "max_velocity_rate": pso_defaults.DEFAULT_MAX_VELOCITY_RATE,
    "initial_velocity_rate": pso_defaults.DEFAULT_INITIAL_VELOCITY_RATE,
}
# A changed value for every parameter, to check that each one is used.
OTHER_PARAMETERS: dict[str, dict[str, float]] = {
    "constant": {"weight": 0.55},
    "linear": {"w_start": 0.3, "w_end": 0.8},
    "exponential_1": {"w_start": 0.35, "w_end": 0.85},
    "exponential_2": {"w_start": 0.35, "w_end": 0.85},
    "exponential_regulated": {"w_max": 0.9, "w_min": 0.3, "d1": 0.25, "d2": 4.0},
    "logarithmic": {"w_start": 0.3, "w_end": 0.8},
    "oscillating": {"w_max": 0.8, "w_min": 0.2, "k": 1, "oscillating_fraction": 0.5},
    "random": {},
    "chaotic_linear": {"w_start": 0.8, "w_end": 0.3},
    "chaotic_random": {},
    "success_rate": {"w_max": 0.9, "w_min": 0.35},
    "global_best": {"offset": 1.25},
    "iteration_fitness": {"w_initial": 0.8, "alpha": 0.5, "beta": 0.2},
    "rank": {"w_max": 0.8, "w_min": 0.3},
}
# Settings of a method that make its weight the default constant.
CONSTANT = pso_defaults.DEFAULT_INERTIA
CONSTANT_PARAMETERS: dict[str, dict[str, float]] = {
    "constant": {"weight": CONSTANT},
    "linear": {"w_start": CONSTANT, "w_end": CONSTANT},
    "exponential_1": {"w_start": CONSTANT, "w_end": CONSTANT},
    "exponential_2": {"w_start": CONSTANT, "w_end": CONSTANT},
    "logarithmic": {"w_start": CONSTANT, "w_end": CONSTANT},
    "oscillating": {"w_max": CONSTANT, "w_min": CONSTANT},
    "success_rate": {"w_max": CONSTANT, "w_min": CONSTANT},
    "iteration_fitness": {"w_initial": CONSTANT, "alpha": 0.0, "beta": 0.0},
    "rank": {"w_max": CONSTANT, "w_min": CONSTANT},
}
# Found by trying 20,000 seeds: without a restart, this seed's chaotic sequence
# is 0 from about iteration 950 on.
FROZEN_SEED = 16022
FROZEN_ITERATIONS = 1200


def run_reference(
    objective: Callable[[np.ndarray], np.ndarray],
    method: str,
    parameters: dict[str, float],
    engine_history: np.ndarray | None,
) -> tuple[ReferenceRun, np.ndarray]:
    """Recreate a run on the unit box with the reference engine and weights.

    ``engine_history`` are the engine's weights, used for the methods where the
    last bit depends on the math library.

    Returns the run and the weights, shape (iterations, n), NaN for iteration 0.
    """
    iterations, n = RUN["iterations"], RUN["n_particles"]
    weights: np.ndarray = np.full((iterations, n), np.nan)
    schedule: np.ndarray | None = None
    if method in TRANSCENDENTAL_METHODS:
        schedule = engine_history
    elif method not in SWARM_METHODS:
        schedule = calc_reference_schedule(
            method, parameters, iterations=iterations, seed=RUN["seed"]
        )

    def calc_weights(iteration: int, values: np.ndarray) -> np.ndarray:
        """Weight of every particle in this iteration, also kept in weights."""
        if schedule is None:
            weights[iteration] = calc_reference_weights(method, parameters, values)
        else:
            weights[iteration] = schedule[iteration]
        return weights[iteration]

    reference = run_reference_pso(
        objective, UNIT_LO, UNIT_HI, inertia=calc_weights, **RUN, **COEFFICIENTS
    )
    return reference, weights


#### THE FORMULAS ####


@pytest.mark.parametrize("parameter_set", ["defaults", "changed"])
@pytest.mark.parametrize("method", SCHEDULED_METHODS)
def test_weights_follow_the_formula(method: str, parameter_set: str) -> None:
    """The weights known before the run equal an independent Python version,
    with the default parameters and with every one of them changed."""
    changed = OTHER_PARAMETERS[method] if parameter_set == "changed" else {}
    assert not changed or changed.keys() == METHODS[method].keys()
    result = gfo.pso(
        evaluate_unit_rastrigin,
        UNIT_LO,
        UNIT_HI,
        inertia=gfo.InertiaSettings(method, **changed),
        **RUN,
    )
    expected = calc_reference_schedule(
        method,
        {**METHODS[method], **changed},
        iterations=RUN["iterations"],
        seed=RUN["seed"],
    )

    tolerance = IMPLEMENTATION_RTOL if method in TRANSCENDENTAL_METHODS else 0.0
    np.testing.assert_allclose(
        result.inertia_history, expected, rtol=tolerance, atol=0.0
    )
    assert np.isnan(result.inertia_history[0])


@pytest.mark.parametrize("parameter_set", ["defaults", "changed"])
@pytest.mark.parametrize("method", list(METHODS))
def test_run_is_recreated_by_the_reference_engine(
    method: str, parameter_set: str
) -> None:
    """The whole run with this method is recreated bit for bit in Python.

    So the right weight reaches the right particle in the right iteration, and
    nothing else of the run changes. The weights of methods that depend on the
    swarm are recalculated from all values so far (reference_inertia.py).
    """
    changed = OTHER_PARAMETERS[method] if parameter_set == "changed" else {}
    recorder, result = record_unit_run(
        evaluate_unit_rastrigin,
        inertia=gfo.InertiaSettings(method, **changed),
        **RUN,
    )
    reference, weights = run_reference(
        evaluate_unit_rastrigin,
        method,
        {**METHODS[method], **changed},
        result.inertia_history,
    )

    np.testing.assert_array_equal(recorder.stack_points(), reference.points)
    np.testing.assert_array_equal(recorder.stack_values(), reference.values)
    np.testing.assert_array_equal(result.loss_history, reference.loss_history)
    if method in PER_PARTICLE_METHODS:
        assert result.inertia_history is None
    else:
        np.testing.assert_array_equal(result.inertia_history, weights[:, 0])


@pytest.mark.parametrize("method", list(CONSTANT_PARAMETERS))
def test_methods_set_to_a_constant_give_the_default_run(method: str) -> None:
    """With parameters that make its weight 0.729, a method gives exactly the
    default run: it changes the weight and nothing else, like the random
    numbers."""
    settings = gfo.InertiaSettings(method, **CONSTANT_PARAMETERS[method])
    expected, _ = record_unit_run(evaluate_unit_rastrigin, **RUN)
    recorder, _ = record_unit_run(evaluate_unit_rastrigin, inertia=settings, **RUN)

    np.testing.assert_array_equal(recorder.stack_points(), expected.stack_points())


@pytest.mark.parametrize("method", list(METHODS))
def test_velocity_updates_use_the_weight(method: str) -> None:
    """Every step fits v = w v + ... with this method's weight.

    Rebuilt from the evaluated points alone, like the tests in
    test_pso_algorithm.py. The negative control: with every weight shifted by
    0.1, some steps cannot be explained any more.
    """
    recorder, result = record_unit_run(
        evaluate_unit_rastrigin, inertia=gfo.InertiaSettings(method), **RUN
    )
    points, values = recorder.stack_points(), recorder.stack_values()
    _, weights = run_reference(
        evaluate_unit_rastrigin, method, METHODS[method], result.inertia_history
    )
    steps = calc_swarm_steps(points, values, starts_at_rest=False)
    step_weights = weights[steps.iteration, steps.particle]

    others = {
        name: COEFFICIENTS[name]
        for name in ("acceleration1", "acceleration2", "max_velocity_rate")
    }
    violations = find_velocity_violations(steps, inertia=step_weights, **others)
    shifted = find_velocity_violations(steps, inertia=step_weights + 0.1, **others)

    assert steps.velocity.size > 500
    assert not np.any(violations)
    assert np.any(shifted)


def test_a_frozen_chaotic_sequence_starts_again() -> None:
    """Rounding can end the chaotic sequence on 0, where it would stay for the
    rest of the run. It must then go on from a new random number."""
    unguarded = _pso.random_units(FROZEN_SEED, 2**63 + 1, 1)[0]
    for _ in range(FROZEN_ITERATIONS):
        unguarded = 4.0 * unguarded * (1.0 - unguarded)
    assert unguarded == 0.0, "this seed no longer freezes, find another one"

    result = gfo.pso(
        gfo.cpp_problems.Sphere(),
        -1.0,
        1.0,
        d=1,
        n_particles=1,
        iterations=FROZEN_ITERATIONS,
        seed=FROZEN_SEED,
        inertia=gfo.InertiaSettings("chaotic_linear", w_start=1.0, w_end=1.0),
    )
    # With w_start = w_end = 1 the weight is the chaotic number itself.
    chaos = result.inertia_history[1:]

    expected = calc_chaotic_sequence(FROZEN_SEED, FROZEN_ITERATIONS)
    np.testing.assert_array_equal(chaos, expected[1:])
    assert np.count_nonzero(np.isin(chaos, FROZEN_CHAOS)) <= 1
    assert np.std(chaos[-200:]) > 0.2


#### THE SAME RUN ON ANY NUMBER OF CORES ####


def evaluate_many_uneven(points: np.ndarray) -> np.ndarray:
    """Some groups are slow, so workers get out of step."""
    if points[0, 0] > 0.5:
        time.sleep(0.0005)
    return np.sum(points * points - 5.0 * np.cos(6.0 * points), axis=1)


def evaluate_many_with_ties(points: np.ndarray) -> np.ndarray:
    """Few distinct values, some negative: ranks need the tie rule."""
    return np.sum(np.round(np.abs(points)), axis=1) - 4.0


def evaluate_one(x: np.ndarray) -> float:
    """An objective that takes one point."""
    return float(np.sum(x * x - 5.0 * np.cos(6.0 * x)))


PARALLEL_LAYOUTS = {
    "threads": gfo.ParallelSettings(workers=1, threads_per_worker=3),
    "workers_2": gfo.ParallelSettings(workers=2),
    "workers_7": gfo.ParallelSettings(workers=7),
    "nested": gfo.ParallelSettings(workers=2, threads_per_worker=2),
}


def assert_same_result(result: gfo.PSOResult, expected: gfo.PSOResult) -> None:
    """Loss history, best point and weights are bit for bit the same."""
    np.testing.assert_array_equal(result.loss_history, expected.loss_history)
    np.testing.assert_array_equal(result.best_pos, expected.best_pos)
    assert result.best_val == expected.best_val
    if expected.inertia_history is None:
        assert result.inertia_history is None
    else:
        np.testing.assert_array_equal(result.inertia_history, expected.inertia_history)


@pytest.mark.parametrize("layout", list(PARALLEL_LAYOUTS))
@pytest.mark.parametrize("method", list(METHODS))
def test_parallel_runs_equal_the_serial_run(method: str, layout: str) -> None:
    """Threads, workers and both together give the serial run.

    23 particles do not divide evenly over the workers. With one point per call
    (not for the nested layout), which worker gets which particle is random.
    """
    options = {
        "d": 4,
        "n_particles": 23,
        "iterations": 60,
        "inertia": gfo.InertiaSettings(method),
    }
    cases = [(evaluate_many_uneven, True), (evaluate_many_with_ties, True)]
    if layout != "nested":
        cases.append((evaluate_one, False))
    for objective, vectorized in cases:
        for seed in range(2):
            serial = gfo.pso(
                objective, -2.0, 3.0, seed=seed, vectorized=vectorized, **options
            )
            parallel = gfo.pso(
                objective,
                -2.0,
                3.0,
                seed=seed,
                vectorized=vectorized,
                parallel=PARALLEL_LAYOUTS[layout],
                **options,
            )
            assert_same_result(parallel, serial)


@pytest.mark.parametrize("method", list(METHODS))
def test_cpp_objective_gives_the_same_run_in_every_mode(
    method: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A C++ problem: serial, on threads and with diagnostics (a separate code
    path) are the same run. The banner names the method."""
    problem = gfo.cpp_problems.Rastrigin()
    options = {**RUN, "inertia": gfo.InertiaSettings(method)}
    serial = gfo.pso(problem, problem.lo, problem.hi, **options)
    threads = gfo.pso(
        problem,
        problem.lo,
        problem.hi,
        parallel=gfo.ParallelSettings(threads_per_worker=4),
        **options,
    )
    capsys.readouterr()
    diagnosed = gfo.pso(problem, problem.lo, problem.hi, diagnostics=True, **options)
    banner = capsys.readouterr().out

    assert_same_result(threads, serial)
    assert_same_result(diagnosed, serial)
    assert f"Inertia = {CONSTANT if method == 'constant' else method}" in banner


def test_threads_do_not_lose_successes() -> None:
    """Every thread counts its own successes, and none gets lost.

    A counter shared by the threads would miss some, but rarely with a small
    swarm. With thousands of cheap particles it shows.
    """
    problem = gfo.cpp_problems.Sphere()
    options = {
        "d": 1,
        "n_particles": 5000,
        "iterations": 60,
        "inertia": gfo.InertiaSettings("success_rate"),
    }
    parallel_settings = gfo.ParallelSettings(threads_per_worker=8)
    serial = gfo.pso(problem, problem.lo, problem.hi, **options)
    threads = gfo.pso(
        problem, problem.lo, problem.hi, parallel=parallel_settings, **options
    )

    assert_same_result(threads, serial)


#### DIFFICULT OBJECTIVES ####


def evaluate_some_nan(points: np.ndarray) -> np.ndarray:
    """NaN for part of the box, as from a failed simulation."""
    values = evaluate_unit_rastrigin(points)
    return np.where(points[:, 0] > 0.6, np.nan, values)


def evaluate_some_inf(points: np.ndarray) -> np.ndarray:
    """inf for part of the box, a common way to mark forbidden points."""
    values = evaluate_unit_rastrigin(points)
    return np.where(points[:, 0] > 0.6, np.inf, values)


DIFFICULT_OBJECTIVES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "negative": lambda points: evaluate_unit_rastrigin(points) - 1000.0,
    "both_signs": lambda points: evaluate_unit_rastrigin(points) - 30.0,
    "zero": lambda points: np.zeros(len(points)),
    "negative_constant": lambda points: np.full(len(points), -3.0),
    "ties": lambda points: np.sum(np.floor(points * 3.0), axis=1),
    "some_nan": evaluate_some_nan,
    "some_inf": evaluate_some_inf,
    "all_nan": lambda points: np.full(len(points), np.nan),
    "all_inf": lambda points: np.full(len(points), np.inf),
    "minus_inf": lambda points: np.where(points[:, 0] > 0.6, -np.inf, 1.0),
}
# Smallest and largest weight each method may give, with its defaults.
WEIGHT_RANGES = {
    "success_rate": (0.0, 1.0),
    "global_best": (0.1, 1.1),
    "iteration_fitness": (0.35, 0.75),
    "rank": (0.4, 0.9),
}


@pytest.mark.parametrize("label", list(DIFFICULT_OBJECTIVES))
@pytest.mark.parametrize("method", SWARM_METHODS)
def test_weights_stay_in_their_range_for_any_objective(method: str, label: str) -> None:
    """Negative, zero, equal, inf and NaN values never give a weight outside
    the documented range, and the swarm never leaves the box.

    The published formulas of global_best and iteration_fitness divide
    objective values, so they give negative weights for negative values and 0/0
    at a minimum of 0. The engine's ratio is bounded instead.
    """
    objective = DIFFICULT_OBJECTIVES[label]
    recorder, result = record_unit_run(
        objective, inertia=gfo.InertiaSettings(method), **RUN
    )
    points = recorder.stack_points()
    reference, weights = run_reference(
        objective, method, METHODS[method], result.inertia_history
    )

    # The engine used exactly these weights.
    np.testing.assert_array_equal(points, reference.points)
    lowest, highest = WEIGHT_RANGES[method]
    rounding = 1e-15
    assert np.all(weights[1:] >= lowest - rounding)
    assert np.all(weights[1:] <= highest + rounding)
    assert np.all((points >= UNIT_LO) & (points <= UNIT_HI))


@pytest.mark.parametrize(
    "changes", [{"iterations": 0}, {"iterations": 1}, {"n_particles": 1}]
)
@pytest.mark.parametrize("method", list(METHODS))
def test_smallest_runs(method: str, changes: dict[str, int]) -> None:
    """No iteration, only the burn in, and a single particle: serial and on
    workers."""
    options = {**RUN, **changes, "inertia": gfo.InertiaSettings(method)}
    recorder = SwarmRecorder(evaluate_unit_rastrigin)
    serial = gfo.pso(recorder.evaluate, UNIT_LO, UNIT_HI, **options)
    parallel = gfo.pso(
        evaluate_unit_rastrigin,
        UNIT_LO,
        UNIT_HI,
        parallel=PARALLEL_LAYOUTS["workers_2"],
        **options,
    )

    assert len(recorder.batches) == options["iterations"]
    assert_same_result(parallel, serial)
    if method not in PER_PARTICLE_METHODS:
        assert serial.inertia_history.shape == (options["iterations"],)


#### THE INTERFACE ####


def test_settings_without_a_method_give_the_default_run() -> None:
    problem = gfo.cpp_problems.Sphere()
    bounds: dict[str, float] = {"lo": -5.0, "hi": 5.0}
    default = gfo.pso(problem, **bounds, d=3, iterations=20)
    empty = gfo.pso(
        problem, **bounds, d=3, iterations=20, inertia=gfo.InertiaSettings()
    )
    np.testing.assert_array_equal(empty.loss_history, default.loss_history)
    np.testing.assert_array_equal(empty.best_pos, default.best_pos)


def test_a_number_is_a_constant_weight() -> None:
    """inertia=0.6 and the method "constant" are the same run, and leaving it
    out is the default weight."""
    problem = gfo.cpp_problems.Rastrigin()
    number = gfo.pso(problem, problem.lo, problem.hi, inertia=0.6, **RUN)
    method = gfo.pso(
        problem,
        problem.lo,
        problem.hi,
        inertia=gfo.InertiaSettings("constant", weight=0.6),
        **RUN,
    )
    default = gfo.pso(problem, problem.lo, problem.hi, **RUN)

    assert_same_result(method, number)
    assert np.all(number.inertia_history[1:] == 0.6)
    assert np.all(default.inertia_history[1:] == pso_defaults.DEFAULT_INERTIA)


@pytest.mark.parametrize(
    ("inertia", "error", "message"),
    [
        (gfo.InertiaSettings("lin"), ValueError, "Unknown inertia method 'lin'.*rank"),
        (
            gfo.InertiaSettings("linear", alpha=1.0),
            ValueError,
            "'linear' takes w_start, w_end, got alpha",
        ),
        (gfo.InertiaSettings("random", weight=1.0), ValueError, "takes no parameters"),
        (gfo.InertiaSettings("linear", w_end=np.nan), ValueError, "w_end.*finite"),
        (float("inf"), ValueError, "weight.*finite"),
        (gfo.InertiaSettings("rank", w_min=0.95), ValueError, "w_min"),
        (gfo.InertiaSettings("oscillating", k=1.5), ValueError, "k must be a whole"),
        (gfo.InertiaSettings("oscillating", k=-1), ValueError, "k must be a whole"),
        (
            gfo.InertiaSettings("oscillating", oscillating_fraction=0.0),
            ValueError,
            "oscillating_fraction",
        ),
        (gfo.InertiaSettings("linear", w_end="0.4"), TypeError, "w_end.*number"),
        (gfo.InertiaSettings(3), TypeError, "must be a name"),
        ("linear", TypeError, "gfo.InertiaSettings"),
        (None, TypeError, "gfo.InertiaSettings"),
    ],
)
def test_invalid_inertia_raises(
    inertia: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        gfo.pso(evaluate_unit_rastrigin, UNIT_LO, UNIT_HI, inertia=inertia, **RUN)


def test_python_lists_every_method_and_parameter() -> None:
    """The Python settings, their documentation and the README name every
    method of the C++ table, with the right defaults."""
    documentation = gfo.InertiaSettings.__doc__
    readme = README.read_text(encoding="utf-8")
    parameters = {name for defaults in METHODS.values() for name in defaults}

    assert get_args(InertiaMethod) == tuple(METHODS)
    assert set(gfo.InertiaSettings.__slots__) == {"method", *parameters}
    for method, defaults in METHODS.items():
        assert f"``{method}``" in documentation
        assert f"`{method}`" in readme
        for name, value in defaults.items():
            assert f"``{name}`` ({value:g})" in documentation
            assert f"`{name}` = {value:g}" in readme
