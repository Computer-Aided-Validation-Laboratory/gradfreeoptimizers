"""Verification of the learning methods (gfo.LearningSettings).

The tests check that CLPSO, ECLPSO and DLS follow their published rules, and that
a run is the same on any number of workers and threads. The second part needs
special attention, because CLPSO particles read each other's personal bests: one
that is updated too early changes the run.

How well CLPSO solves problems is tested in test_pso_validation.py.
"""

from collections.abc import Callable
from pathlib import Path
from statistics import NormalDist
from typing import get_args

import numpy as np
import pytest

import gfo
from gfo import _pso
from gfo.constants import pso_defaults
from gfo.learning_settings import LearningMethod
from pso_testing import (
    PARALLEL_LAYOUTS,
    UNIT_HI,
    UNIT_LO,
    assert_same_result,
    evaluate_many_uneven,
    evaluate_many_with_ties,
    evaluate_one,
    evaluate_unit_rastrigin,
    record_unit_run,
)
from reference_engine import MASK_64, ReferenceRun, run_reference_pso
from reference_inertia import draw_unit
from reference_learning import (
    build_comprehensive_rule,
    build_dimensional_exemplar,
    build_dimensional_rule,
    build_enhanced_rule,
    calc_learning_probability,
    calc_ranked_probability,
    calc_ranks,
    choose_reference_exemplars,
    find_last_choice,
)

METHODS: dict[str, dict[str, float]] = _pso.learning_methods()
DEFAULTS: dict[str, float] = METHODS["comprehensive"]
INERTIA_METHODS = list(_pso.inertia_methods())
README = Path(__file__).resolve().parents[1] / "src" / "pso" / "learning" / "README.md"

RUN = {"d": 3, "n_particles": 14, "iterations": 40, "seed": 7}
COEFFICIENTS = {
    "inertia": pso_defaults.DEFAULT_INERTIA,
    "acceleration1": pso_defaults.DEFAULT_ACCELERATION,
    "acceleration2": pso_defaults.DEFAULT_ACCELERATION,
    "max_velocity_rate": pso_defaults.DEFAULT_MAX_VELOCITY_RATE,
    "initial_velocity_rate": pso_defaults.DEFAULT_INITIAL_VELOCITY_RATE,
}
PARAMETER_SETS: dict[str, dict[str, float]] = {
    "defaults": {},
    "changed": {"refreshing_gap": 2, "pc_min": 0.2, "pc_max": 0.9},
    "new_exemplars_every_iteration": {"refreshing_gap": 0},
    "first_exemplars_forever": {"refreshing_gap": 1000},
    # Every dimension follows the own best, so the last rule always applies.
    "never_a_tournament": {"pc_min": 0.0, "pc_max": 0.0},
    "always_a_tournament": {"pc_min": 1.0, "pc_max": 1.0},
}
OBJECTIVES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "rastrigin": evaluate_unit_rastrigin,
    "ties": lambda points: np.sum(np.floor(points * 3.0), axis=1),
    "constant": lambda points: np.zeros(len(points)),
    "some_nan": lambda points: np.where(
        points[:, 0] > 0.6, np.nan, evaluate_unit_rastrigin(points)
    ),
    "some_inf": lambda points: np.where(
        points[:, 0] > 0.6, np.inf, evaluate_unit_rastrigin(points)
    ),
    "all_nan": lambda points: np.full(len(points), np.nan),
    "minus_inf": lambda points: np.where(points[:, 0] > 0.6, -np.inf, 1.0),
}


def build_comprehensive(**parameters: float) -> gfo.LearningSettings:
    """CLPSO with these parameters."""
    return gfo.LearningSettings("comprehensive", **parameters)


def run_reference(
    objective: Callable[[np.ndarray], np.ndarray],
    parameters: dict[str, float],
    **changes: int,
) -> ReferenceRun:
    """Recreate a CLPSO run on the unit box in pure Python."""
    run: dict[str, int] = {**RUN, **changes}

    rule = build_comprehensive_rule(
        {**DEFAULTS, **parameters}, d=run["d"], seed=run["seed"]
    )
    return run_reference_pso(
        objective, UNIT_LO, UNIT_HI, learning=rule, **run, **COEFFICIENTS
    )


#### THE RULES OF CLPSO ####


@pytest.mark.parametrize("label", list(OBJECTIVES))
@pytest.mark.parametrize("parameter_set", list(PARAMETER_SETS))
def test_run_is_recreated_by_the_reference_engine(
    parameter_set: str, label: str
) -> None:
    """The whole run is recreated bit for bit in Python, for any objective.

    So every particle follows the right one in every dimension, and chooses
    again in the right iteration. NaN, inf and equal values included.
    """
    parameters = PARAMETER_SETS[parameter_set]
    recorder, result = record_unit_run(
        OBJECTIVES[label], learning=build_comprehensive(**parameters), **RUN
    )
    reference = run_reference(OBJECTIVES[label], parameters)

    np.testing.assert_array_equal(recorder.stack_points(), reference.points)
    np.testing.assert_array_equal(recorder.stack_values(), reference.values)
    np.testing.assert_array_equal(result.loss_history, reference.loss_history)


@pytest.mark.parametrize(
    "changes",
    [
        {"n_particles": 3},
        {"n_particles": 4, "d": 1},
        {"d": 12, "n_particles": 5},
        {"iterations": 1},
        {"iterations": 2},
    ],
)
def test_small_swarms_are_recreated_by_the_reference_engine(
    changes: dict[str, int],
) -> None:
    """The smallest swarm, one dimension, more dimensions than particles."""
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin, learning=build_comprehensive(), **{**RUN, **changes}
    )
    reference = run_reference(evaluate_unit_rastrigin, {}, **changes)

    np.testing.assert_array_equal(recorder.stack_points(), reference.points)


@pytest.mark.parametrize(
    "changed", [{"refreshing_gap": 6}, {"pc_min": 0.1}, {"pc_max": 0.6}]
)
def test_a_wrong_parameter_does_not_recreate_the_run(changed: dict[str, float]) -> None:
    """Negative control: with one parameter slightly off, the reference run is
    a different one. So the tests above do check every rule."""
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin, learning=build_comprehensive(), **RUN
    )
    reference = run_reference(evaluate_unit_rastrigin, changed)

    assert np.any(recorder.stack_points() != reference.points)


def test_learning_probability_follows_the_paper() -> None:
    """0.05 for the first particle, 0.5 for the last, most of them low."""
    probability = calc_learning_probability(DEFAULTS, 30)

    assert probability[0] == 0.05
    assert probability[-1] == pytest.approx(0.5, rel=1e-15)
    assert np.all(np.diff(probability) > 0.0)
    # Particle 16 of 30 by hand: 0.05 + 0.45 * (176.34 - 1) / (22026.47 - 1).
    assert probability[15] == pytest.approx(0.0535824, abs=1e-6)


def test_exemplars_follow_the_tournament_rules() -> None:
    """Rules of the paper, checked on the reference, which the engine equals.

    Never the particle itself, never the worst of the others (it would have to
    beat somebody), and a better one wins more often. The best of the 5 others
    is in 2 of 5 tournaments and wins them all, the next one wins 3 of 10.
    """
    pbest_values = np.array([5.0, 1.0, 4.0, 0.0, 3.0, 2.0])
    chosen = np.array(
        [
            choose_reference_exemplars(2, ii, pbest_values, 1.0, d=10, seed=3)
            for ii in range(1, 1001)
        ]
    )
    share = np.bincount(chosen.ravel(), minlength=6) / chosen.size

    assert share[2] == 0.0
    assert share[0] == 0.0
    np.testing.assert_allclose(share[[3, 1, 5, 4]], [0.4, 0.3, 0.2, 0.1], atol=0.02)


def test_one_dimension_always_learns_from_another_particle() -> None:
    """Without any tournament, exactly one random dimension follows a random
    other particle, whatever its value."""
    pbest_values = np.array([5.0, 1.0, 4.0, 0.0])
    chosen = np.array(
        [
            choose_reference_exemplars(1, ii, pbest_values, 0.0, d=5, seed=3)
            for ii in range(1, 2001)
        ]
    )
    follows_other = chosen != 1

    assert np.all(np.count_nonzero(follows_other, axis=1) == 1)
    np.testing.assert_allclose(np.mean(follows_other, axis=0), 0.2, atol=0.04)
    share = np.bincount(chosen[follows_other], minlength=4) / len(chosen)
    np.testing.assert_allclose(share[[0, 2, 3]], 1.0 / 3.0, atol=0.05)


def test_exemplars_are_chosen_again_after_the_refreshing_gap() -> None:
    """Three failures in a row, not three in total. The count starts again
    after an improvement and after every new choice."""
    improves = [True, False, False, True, False, False, False, False, False, False]
    values = np.cumsum(np.where(improves, -1.0, 0.0))
    # A failure is a value that does not beat the best one.
    history = values.reshape(-1, 1)

    last_choice = [find_last_choice(history[:ii], 0, 3) for ii in range(1, 11)]

    # Failures in iterations 4, 5, 6 give new exemplars in 7, 7 to 9 in 10.
    assert last_choice == [1, 1, 1, 1, 1, 1, 7, 7, 7, 10]


def test_random_numbers_go_on_from_the_start_of_the_stream() -> None:
    """There is no limit on the size of a run: past the last position of the
    stream the numbers start again at the first, in C++ as in Python."""
    start = 2**64 - 3
    engine = _pso.random_units(7, start, 6)
    expected = [draw_unit(7, (start + kk) & MASK_64) for kk in range(6)]

    np.testing.assert_array_equal(engine, expected)
    np.testing.assert_array_equal(engine[3:], _pso.random_units(7, 0, 3))


def test_only_the_learning_changes() -> None:
    """For the same seed, CLPSO starts from the same swarm as the standard PSO.
    The first iteration has no velocity update, so it is the same as well."""
    standard, _ = record_unit_run(evaluate_unit_rastrigin, **RUN)
    comprehensive, _ = record_unit_run(
        evaluate_unit_rastrigin, learning=build_comprehensive(), **RUN
    )

    np.testing.assert_array_equal(comprehensive.batches[0], standard.batches[0])
    assert np.any(comprehensive.batches[1] != standard.batches[1])


#### THE RULES OF ECLPSO ####


def build_enhanced(**parameters: float) -> gfo.LearningSettings:
    """ECLPSO with these parameters."""
    return gfo.LearningSettings("enhanced_comprehensive", **parameters)


# Wide limits, so that dimensions are exploited early in the short test runs.
ENHANCED_SETS: dict[str, dict[str, float]] = {
    "defaults": {},
    "early": {"exploit_ratio": 0.6},
    "always": {"exploit_ratio": 1.0},
    "never": {"exploit_ratio": 0.0},
    "bound": {"exploit_ratio": 1.0, "exploit_bound": 0.5},
    "no_perturbation": {"exploit_ratio": 0.6, "perturbation": False},
    "no_ranks": {"exploit_ratio": 0.6, "ranked_probabilities": False, "pc_max": 0.8},
    "changed": {
        "exploit_ratio": 0.7,
        "refreshing_gap": 1,
        "pc_min": 0.1,
        "pc_max_start": 0.5,
        "pc_max_end": 1.0,
        "perturbation_inertia": 0.3,
        "perturbation_std": 1.5,
    },
}


def run_enhanced_reference(
    objective: Callable[[np.ndarray], np.ndarray],
    parameters: dict[str, float],
    **changes: int,
) -> ReferenceRun:
    """Recreate an ECLPSO run on the unit box in pure Python."""
    run: dict[str, int] = {**RUN, **changes}
    rule = build_enhanced_rule(
        {**METHODS["enhanced_comprehensive"], **parameters},
        d=run["d"],
        seed=run["seed"],
        width=UNIT_HI - UNIT_LO,
    )
    return run_reference_pso(
        objective, UNIT_LO, UNIT_HI, learning=rule, **run, **COEFFICIENTS
    )


@pytest.mark.parametrize("label", list(OBJECTIVES))
@pytest.mark.parametrize("parameter_set", list(ENHANCED_SETS))
def test_enhanced_run_is_recreated_by_the_reference_engine(
    parameter_set: str, label: str
) -> None:
    """The whole ECLPSO run is recreated bit for bit in Python."""
    parameters = ENHANCED_SETS[parameter_set]
    recorder, result = record_unit_run(
        OBJECTIVES[label], learning=build_enhanced(**parameters), **RUN
    )
    reference = run_enhanced_reference(OBJECTIVES[label], parameters)

    np.testing.assert_array_equal(recorder.stack_points(), reference.points)
    np.testing.assert_array_equal(result.loss_history, reference.loss_history)


@pytest.mark.parametrize(
    "changes",
    [{"n_particles": 3}, {"d": 1}, {"d": 12, "n_particles": 5}, {"iterations": 2}],
)
def test_small_enhanced_swarms_are_recreated(changes: dict[str, int]) -> None:
    """The smallest swarm, one dimension, more dimensions than particles."""
    parameters = ENHANCED_SETS["early"]
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        learning=build_enhanced(**parameters),
        **{**RUN, **changes},
    )
    reference = run_enhanced_reference(evaluate_unit_rastrigin, parameters, **changes)

    np.testing.assert_array_equal(recorder.stack_points(), reference.points)


def test_large_swarms_use_the_same_ranks() -> None:
    """From 2000 particles on, the engine sorts the swarm instead of counting.
    The ranks stay the same, also for equal values."""
    parameters = {"refreshing_gap": 0, "exploit_ratio": 1.0}
    changes = {"d": 1, "n_particles": 2000, "iterations": 3}
    for objective in (evaluate_unit_rastrigin, OBJECTIVES["ties"]):
        recorder, _ = record_unit_run(
            objective, learning=build_enhanced(**parameters), **{**RUN, **changes}
        )
        reference = run_enhanced_reference(objective, parameters, **changes)
        np.testing.assert_array_equal(recorder.stack_points(), reference.points)


@pytest.mark.parametrize(
    "changed",
    [
        {"pc_max_start": 0.6},
        {"pc_max_end": 1.0},
        {"perturbation_inertia": 0.51},
        {"perturbation_std": 0.66},
        {"exploit_ratio": 0.55},
        {"exploit_bound": 0.55},
    ],
)
def test_a_wrong_enhanced_parameter_does_not_recreate_the_run(
    changed: dict[str, float],
) -> None:
    """Negative control: the reference depends on every parameter."""
    parameters = ENHANCED_SETS["early"]
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin, learning=build_enhanced(**parameters), **RUN
    )
    reference = run_enhanced_reference(
        evaluate_unit_rastrigin, {**parameters, **changed}
    )

    assert np.any(recorder.stack_points() != reference.points)


def test_ranked_probability_follows_the_paper() -> None:
    """The paper's formula 0.05 + 0.25 + 0.45 log_(D+1)(M + 1), and its ranks."""
    parameters = METHODS["enhanced_comprehensive"]
    sizes = {"n": 40, "d": 30}
    for n_exploited, highest in ((0, 0.30), (30, 0.75), (10, 0.614227)):
        worst = calc_ranked_probability(
            parameters, 40, n_exploited=n_exploited, **sizes
        )
        best = calc_ranked_probability(parameters, 1, n_exploited=n_exploited, **sizes)
        assert worst == pytest.approx(highest, abs=1e-5)
        assert best == 0.05

    assert calc_ranks(np.array([3.0, 1.0, 3.0, np.inf, 0.5])) == [3, 2, 4, 5, 1]


def test_normal_numbers_equal_the_standard_library() -> None:
    """The same algorithm as Python's NormalDist, down to the last bits, in the
    centre and in both tails."""
    uniform = np.random.default_rng(1).random(20_000)
    tails = np.geomspace(1e-300, 0.07, 500)
    probabilities = np.concatenate([uniform, tails, 1.0 - tails[tails > 1e-15]])
    expected = [NormalDist().inv_cdf(pp) for pp in probabilities]

    np.testing.assert_allclose(
        _pso.standard_normals(list(probabilities)), expected, rtol=1e-14
    )
    assert _pso.standard_normals([0.0, 0.5]).tolist() == [-np.inf, 0.0]


def test_the_bound_is_in_the_units_of_the_problem() -> None:
    """Without a bound, a wider search range gives the same run. With one, the
    run depends on the range."""

    def run(width: float, **parameters: float) -> np.ndarray:
        """Loss history on [0, width], of a landscape that is as wide."""
        return gfo.pso(
            lambda points: evaluate_unit_rastrigin(points / width),
            0.0,
            width,
            vectorized=True,
            learning=build_enhanced(exploit_ratio=0.6, **parameters),
            **RUN,
        ).loss_history

    np.testing.assert_array_equal(run(1.0), run(1024.0))
    assert np.any(run(1.0, exploit_bound=2.0) != run(1024.0, exploit_bound=2.0))


def test_both_parts_off_is_comprehensive_with_a_warning() -> None:
    """ECLPSO without its two parts warns, and is exactly the CLPSO run."""
    changes = {"refreshing_gap": 3, "pc_max": 0.7}
    with pytest.warns(UserWarning, match="running CLPSO instead") as warnings:
        result = gfo.pso(
            evaluate_unit_rastrigin,
            0.0,
            1.0,
            vectorized=True,
            learning=build_enhanced(
                perturbation=False, ranked_probabilities=False, **changes
            ),
            **RUN,
        )
    expected = gfo.pso(
        evaluate_unit_rastrigin,
        0.0,
        1.0,
        vectorized=True,
        learning=build_comprehensive(**changes),
        **RUN,
    )

    assert_same_result(result, expected)
    assert len(warnings) == 1
    assert Path(warnings[0].filename).name == Path(__file__).name


#### THE RULES OF DLS ####

# Not separable, so the order of the dimensions matters.
DLS_OBJECTIVES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    **OBJECTIVES,
    "coupled": lambda points: (
        evaluate_unit_rastrigin(points) + 50.0 * np.prod(points - 0.3, axis=1)
    ),
}


def build_dimensional(**parameters: float) -> gfo.LearningSettings:
    """DLS with these parameters."""
    return gfo.LearningSettings("dimensional", **parameters)


def run_dimensional_reference(
    objective: Callable[[np.ndarray], np.ndarray],
    *,
    share_trials: bool,
    **changes: int,
) -> tuple[ReferenceRun, np.ndarray]:
    """Recreate a DLS run on the unit box, and list its trials, shape (m, d)."""
    run: dict[str, int] = {**RUN, **changes}
    trials: list[np.ndarray] = []

    def evaluate_point(point: np.ndarray) -> float:
        """Evaluate and remember one trial."""
        trials.append(point.copy())
        return float(objective(point[np.newaxis, :])[0])

    reference = run_reference_pso(
        objective,
        UNIT_LO,
        UNIT_HI,
        learning=build_dimensional_rule(evaluate_point),
        share_trials=share_trials,
        **run,
        **COEFFICIENTS,
    )
    return reference, np.array(trials).reshape(-1, run["d"])


def sort_rows(points: np.ndarray) -> np.ndarray:
    """The rows in a fixed order, to compare two sets of points."""
    return points[np.lexsort(points.T)]


@pytest.mark.parametrize("share_trials", [False, True])
@pytest.mark.parametrize("label", list(DLS_OBJECTIVES))
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"n_particles": 1},
        {"d": 1},
        {"d": 11, "n_particles": 4},
        {"iterations": 1},
        {"iterations": 2},
    ],
)
def test_dimensional_run_is_recreated_by_the_reference_engine(
    changes: dict[str, int], label: str, share_trials: bool
) -> None:
    """The whole DLS run is recreated in Python: the same result, and exactly the
    same evaluated points, no more and no fewer."""
    objective = DLS_OBJECTIVES[label]
    recorder, result = record_unit_run(
        objective,
        learning=build_dimensional(share_trials=share_trials),
        **{**RUN, **changes},
    )
    reference, trials = run_dimensional_reference(
        objective, share_trials=share_trials, **changes
    )
    evaluated = np.concatenate(recorder.batches)
    moves = reference.points.reshape(-1, evaluated.shape[1])

    np.testing.assert_array_equal(result.loss_history, reference.loss_history)
    np.testing.assert_array_equal(result.best_pos, reference.best_pos)
    assert result.best_val == reference.best_val
    assert result.evaluations == len(evaluated) == len(moves) + len(trials)
    np.testing.assert_array_equal(
        sort_rows(evaluated), sort_rows(np.concatenate([moves, trials]))
    )


def test_the_example_of_the_dimensional_paper() -> None:
    """Section 3.1 of the paper: Sphere in 5 dimensions, from 30 to 9."""
    exemplar, value = build_dimensional_exemplar(
        lambda point: float(np.sum(point**2)),
        np.array([1.0, 0.0, 3.0, 2.0, 4.0]),
        30.0,
        np.array([2.0, 2.0, 2.0, 4.0, 0.0]),
    )

    assert exemplar.tolist() == [1.0, 0.0, 2.0, 2.0, 0.0]
    assert value == 9.0


@pytest.mark.parametrize("share_trials", [False, True])
def test_the_best_trial_is_reported(share_trials: bool) -> None:
    """The result is the best of all evaluated points, trials included, whether
    or not the trials attract the swarm."""
    is_trial_better: list[bool] = []
    for seed in range(10):
        recorder, result = record_unit_run(
            evaluate_unit_rastrigin,
            learning=build_dimensional(share_trials=share_trials),
            **{**RUN, "seed": seed, "iterations": 8},
        )
        values = np.concatenate(recorder.batch_values)
        moves = [
            batch for batch in recorder.batch_values if len(batch) == RUN["n_particles"]
        ]
        assert result.best_val == np.min(values)
        assert evaluate_unit_rastrigin(result.best_pos[np.newaxis])[0] == np.min(values)
        is_trial_better.append(np.min(values) < np.min(np.concatenate(moves)))

    assert any(is_trial_better)


#### THE SAME RUN ON ANY NUMBER OF CORES ####


@pytest.mark.parametrize("layout", list(PARALLEL_LAYOUTS))
@pytest.mark.parametrize("parameter_set", ["defaults", "new_exemplars_every_iteration"])
def test_parallel_runs_equal_the_serial_run(parameter_set: str, layout: str) -> None:
    """Threads, workers and both together give the serial run, also with new
    exemplars in every iteration, when most bests of others are read."""
    options = {
        "d": 4,
        "n_particles": 23,
        "iterations": 80,
        "learning": build_comprehensive(**PARAMETER_SETS[parameter_set]),
    }
    cases = [(evaluate_many_uneven, True), (evaluate_many_with_ties, True)]
    if layout != "nested":
        cases.append((evaluate_one, False))
    for objective, vectorized in cases:
        for seed in range(3):
            run = {**options, "seed": seed, "vectorized": vectorized}
            serial = gfo.pso(objective, -2.0, 3.0, **run)
            parallel = gfo.pso(
                objective, -2.0, 3.0, parallel=PARALLEL_LAYOUTS[layout], **run
            )
            assert_same_result(parallel, serial)


NEW_METHODS: dict[str, gfo.LearningSettings] = {
    "enhanced": build_enhanced(exploit_ratio=0.3, refreshing_gap=2),
    "enhanced_defaults": build_enhanced(),
    "dimensional": build_dimensional(),
    "dimensional_not_shared": build_dimensional(share_trials=False),
}


@pytest.mark.parametrize("layout", list(PARALLEL_LAYOUTS))
@pytest.mark.parametrize("label", list(NEW_METHODS))
def test_new_methods_are_the_same_in_parallel(label: str, layout: str) -> None:
    """ECLPSO and DLS: threads, workers and both give the serial run, with the
    same number of evaluations, also if groups do not divide the swarm."""
    options = {
        "d": 4,
        "n_particles": 23,
        "iterations": 80,
        "learning": NEW_METHODS[label],
    }
    cases = [(evaluate_many_uneven, True), (evaluate_many_with_ties, True)]
    if layout != "nested":
        cases.append((evaluate_one, False))
    for objective, vectorized in cases:
        for seed in range(2):
            run = {**options, "seed": seed, "vectorized": vectorized}
            serial = gfo.pso(objective, -2.0, 3.0, **run)
            parallel = gfo.pso(
                objective, -2.0, 3.0, parallel=PARALLEL_LAYOUTS[layout], **run
            )
            assert_same_result(parallel, serial)
            assert parallel.evaluations == serial.evaluations


@pytest.mark.parametrize("label", list(NEW_METHODS))
def test_new_methods_with_a_cpp_objective(
    label: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A C++ problem on threads and with diagnostics gives the vectorized run."""
    problem = gfo.cpp_problems.Rastrigin()
    options = {**RUN, "n_particles": 200, "learning": NEW_METHODS[label]}

    def run(objective: object, **changes: object) -> gfo.PSOResult:
        """One run with these settings."""
        return gfo.pso(objective, problem.lo, problem.hi, **options, **changes)

    expected = run(problem.evaluate, vectorized=True)
    for changes in (
        {},
        {"diagnostics": True},
        {"parallel": gfo.ParallelSettings(threads_per_worker=8)},
        {"parallel": gfo.ParallelSettings(threads_per_worker=3), "diagnostics": True},
    ):
        result = run(problem, **changes)
        assert_same_result(result, expected)
        assert result.evaluations == expected.evaluations
    assert f"Evaluations = {expected.evaluations} " in capsys.readouterr().out


@pytest.mark.parametrize("inertia_method", INERTIA_METHODS)
@pytest.mark.parametrize("label", ["enhanced", "dimensional_not_shared"])
def test_every_inertia_method_works_with_the_new_methods(
    label: str, inertia_method: str
) -> None:
    """Any combination of the two settings runs, the same with two workers."""
    options = {
        "d": 4,
        "n_particles": 23,
        "iterations": 40,
        "vectorized": True,
        "inertia": gfo.InertiaSettings(inertia_method),
        "learning": NEW_METHODS[label],
    }
    serial = gfo.pso(evaluate_many_uneven, -2.0, 3.0, **options)
    parallel = gfo.pso(
        evaluate_many_uneven,
        -2.0,
        3.0,
        parallel=PARALLEL_LAYOUTS["workers_2"],
        **options,
    )
    assert_same_result(parallel, serial)


def fail_in_a_trial(points: np.ndarray) -> np.ndarray:
    """Objective with an error that only trials trigger: the calls after a move
    always have a multiple of 5 points in the test below."""
    if len(points) % 5 != 0:
        raise RuntimeError("small group")
    return np.sum(points**2, axis=1)


@pytest.mark.parametrize("workers", [1, 3])
def test_an_error_in_a_trial_stops_the_run(workers: int) -> None:
    """The learn step passes on errors of the objective, also from workers."""
    with pytest.raises(RuntimeError, match="small group"):
        gfo.pso(
            fail_in_a_trial,
            -1.0,
            1.0,
            d=6,
            n_particles=60,
            iterations=50,
            vectorized=True,
            learning=build_dimensional(),
            parallel=gfo.ParallelSettings(workers=workers),
        )


@pytest.mark.parametrize("layout", ["threads", "workers_2"])
@pytest.mark.parametrize("inertia_method", INERTIA_METHODS)
def test_every_inertia_method_works_with_comprehensive_learning(
    inertia_method: str, layout: str
) -> None:
    """Both settings together: the same run in parallel, and different from
    each of them alone."""
    options = {"d": 4, "n_particles": 23, "iterations": 60}
    settings = {
        "inertia": gfo.InertiaSettings(inertia_method),
        "learning": build_comprehensive(),
    }

    def run(**changes: object) -> gfo.PSOResult:
        """One run with these settings."""
        return gfo.pso(
            evaluate_many_uneven, -2.0, 3.0, vectorized=True, **options, **changes
        )

    serial = run(**settings)
    assert_same_result(run(**settings, parallel=PARALLEL_LAYOUTS[layout]), serial)
    assert np.any(
        serial.loss_history != run(inertia=settings["inertia"]).loss_history
    )
    if inertia_method != "constant":
        assert np.any(
            serial.loss_history != run(learning=settings["learning"]).loss_history
        )


def test_cpp_objective_gives_the_same_run_in_every_mode(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A C++ problem: serial, on threads and with diagnostics (a separate code
    path) are the same run, and the reference recreates it. The banner names
    the method."""
    problem = gfo.cpp_problems.Rastrigin()
    options = {**RUN, "learning": build_comprehensive(refreshing_gap=3)}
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
    reference = run_reference_pso(
        problem.evaluate,
        problem.lo,
        problem.hi,
        learning=build_comprehensive_rule(
            {**DEFAULTS, "refreshing_gap": 3}, d=RUN["d"], seed=RUN["seed"]
        ),
        **RUN,
        **COEFFICIENTS,
    )

    assert_same_result(threads, serial)
    assert_same_result(diagnosed, serial)
    np.testing.assert_array_equal(serial.loss_history, reference.loss_history)
    assert "Learning = comprehensive(refreshing_gap=3, pc_min=0.05" in banner


def test_threads_never_read_a_best_that_just_changed() -> None:
    """Thousands of cheap particles that follow others in every dimension: a
    personal best updated while others still move would show here."""
    problem = gfo.cpp_problems.Sphere()
    options = {
        "d": 4,
        "n_particles": 5000,
        "iterations": 100,
        "learning": build_comprehensive(refreshing_gap=0, pc_min=1.0, pc_max=1.0),
    }
    serial = gfo.pso(problem, problem.lo, problem.hi, **options)
    for threads in (2, 8):
        parallel = gfo.pso(
            problem,
            problem.lo,
            problem.hi,
            parallel=gfo.ParallelSettings(threads_per_worker=threads),
            **options,
        )
        assert_same_result(parallel, serial)


#### THE INTERFACE ####


def test_standard_learning_is_the_default_run() -> None:
    """Leaving learning out, gfo.LearningSettings() and "standard" are one run."""
    default, _ = record_unit_run(evaluate_unit_rastrigin, **RUN)
    for settings in (gfo.LearningSettings(), gfo.LearningSettings("standard")):
        recorder, _ = record_unit_run(evaluate_unit_rastrigin, learning=settings, **RUN)
        np.testing.assert_array_equal(recorder.stack_points(), default.stack_points())


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        (
            {"learning": gfo.LearningSettings("clpso")},
            ValueError,
            "Unknown learning method 'clpso'.*standard, comprehensive",
        ),
        (
            {"learning": gfo.LearningSettings("standard", pc_min=0.1)},
            ValueError,
            "'standard' does not use pc_min",
        ),
        ({"learning": build_comprehensive(refreshing_gap=-1)}, ValueError, "whole"),
        ({"learning": build_comprehensive(refreshing_gap=2.5)}, ValueError, "whole"),
        ({"learning": build_comprehensive(refreshing_gap=1e10)}, ValueError, "whole"),
        ({"learning": build_comprehensive(pc_min=np.nan)}, ValueError, "finite"),
        ({"learning": build_comprehensive(pc_min=-0.1)}, ValueError, "pc_min"),
        ({"learning": build_comprehensive(pc_min=0.6)}, ValueError, "pc_min"),
        ({"learning": build_comprehensive(pc_max=1.1)}, ValueError, "pc_max"),
        ({"learning": build_comprehensive(pc_max="0.5")}, TypeError, "pc_max.*number"),
        (
            {"learning": build_enhanced(pc_max=0.4)},
            ValueError,
            "pc_max has no effect with .*ranked_probabilities=on",
        ),
        (
            {"learning": build_enhanced(ranked_probabilities=False, pc_max_end=0.4)},
            ValueError,
            "pc_max_end has no effect",
        ),
        (
            {"learning": build_enhanced(perturbation=False, perturbation_std=0.4)},
            ValueError,
            "perturbation_std has no effect",
        ),
        ({"learning": build_enhanced(perturbation=2)}, ValueError, "true or false"),
        ({"learning": build_enhanced(pc_max_start=0.8)}, ValueError, "pc_max_start"),
        ({"learning": build_enhanced(exploit_ratio=1.1)}, ValueError, "exploit_ratio"),
        ({"learning": build_enhanced(exploit_bound=np.inf)}, ValueError, "finite"),
        ({"learning": build_enhanced(exploit_bound=-1)}, ValueError, "negative"),
        ({"learning": build_enhanced(perturbation_std=-1)}, ValueError, "negative"),
        (
            {"learning": build_enhanced(), "n_particles": 2},
            ValueError,
            "at least 3 particles",
        ),
        (
            {"learning": build_dimensional(pc_min=0.1)},
            ValueError,
            "'dimensional' does not use pc_min",
        ),
        ({"learning": gfo.LearningSettings(3)}, TypeError, "must be a name"),
        ({"learning": "comprehensive"}, TypeError, "gfo.LearningSettings"),
        (
            {"learning": build_comprehensive(), "n_particles": 2},
            ValueError,
            "at least 3 particles",
        ),
        (
            {"learning": build_comprehensive(), "acceleration2": 2.0},
            ValueError,
            "does not use acceleration2",
        ),
    ],
)
@pytest.mark.parametrize("workers", [1, 2])
def test_invalid_learning_raises(
    changes: dict[str, object], error: type[Exception], message: str, workers: int
) -> None:
    """Every mistake raises before the run starts, also with workers."""
    parallel = gfo.ParallelSettings(workers=workers)
    with pytest.raises(error, match=message):
        gfo.pso(evaluate_one, 0.0, 1.0, **{**RUN, "parallel": parallel, **changes})


def test_python_lists_every_method_and_parameter() -> None:
    """The Python settings, their documentation and the README name every
    method of the C++ table, with the right defaults."""
    documentation = gfo.LearningSettings.__doc__
    readme = README.read_text(encoding="utf-8")
    parameters = {name for defaults in METHODS.values() for name in defaults}

    assert get_args(LearningMethod) == tuple(METHODS)
    assert set(gfo.LearningSettings.__slots__) == {"method", *parameters}
    for method, defaults in METHODS.items():
        assert f"``{method}``" in documentation
        assert f"`{method}`" in readme
        for name, value in defaults.items():
            text = str(value) if isinstance(value, bool) else f"{value:g}"
            # inf stands for a limit that is off.
            text = "off" if text == "inf" else text
            assert f"``{name}`` ({text})" in " ".join(documentation.split())
            assert f"`{name}` = {text}" in readme
