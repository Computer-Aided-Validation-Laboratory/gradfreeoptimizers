"""Verification of the multi-swarm methods (gfo.MultiSwarmSettings).

The tests check that CPSO-S_K and CPSO-H_K follow the published algorithms, that
they can be combined with every inertia and learning method, and that a run is the
same on any number of workers and threads.

How well they solve problems is tested in test_pso_validation.py.
"""

from collections.abc import Callable
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

import gfo
from gfo import _pso, post
from gfo.constants import pso_defaults
from gfo.multi_swarm_settings import MultiSwarmMethod
from pso_testing import (
    PARALLEL_LAYOUTS,
    UNIT_HI,
    UNIT_LO,
    SwarmRecorder,
    assert_same_result,
    evaluate_many_uneven,
    evaluate_many_with_ties,
    evaluate_one,
    evaluate_unit_rastrigin,
    record_unit_run,
)
from reference_inertia import (
    SWARM_METHODS,
    calc_reference_schedule,
    calc_reference_weights,
)
from reference_learning import (
    build_comprehensive_rule,
    build_dimensional_rule,
    build_enhanced_rule,
)
from reference_multi_swarm import (
    Learning,
    ReferenceCooperationRun,
    run_reference_cooperation,
    split_reference_dimensions,
)
from tolerances import CSV_RTOL

METHODS: dict[str, dict[str, float]] = _pso.multi_swarm_methods()
INERTIA_METHODS: dict[str, dict[str, float]] = _pso.inertia_methods()
LEARNING_METHODS: dict[str, dict[str, float]] = _pso.learning_methods()
# Both methods, with swarms that take turns and swarms that move at the same time.
SETUPS: dict[str, tuple[str, bool]] = {
    "cooperative": ("cooperative", False),
    "cooperative_hybrid": ("cooperative_hybrid", False),
    "cooperative_parallel": ("cooperative", True),
    "cooperative_hybrid_parallel": ("cooperative_hybrid", True),
}
README = (
    Path(__file__).resolve().parents[1] / "src" / "pso" / "multi_swarm" / "README.md"
)

# 7 dimensions on 3 swarms: 3 + 2 + 2.
RUN = {"d": 7, "n_particles": 6, "iterations": 30, "seed": 7}
N_SWARMS = 3
COEFFICIENTS = {
    "acceleration1": pso_defaults.DEFAULT_ACCELERATION,
    "acceleration2": pso_defaults.DEFAULT_ACCELERATION,
    "max_velocity_rate": pso_defaults.DEFAULT_MAX_VELOCITY_RATE,
    "initial_velocity_rate": pso_defaults.DEFAULT_INITIAL_VELOCITY_RATE,
}


def evaluate_coupled(points: np.ndarray) -> np.ndarray:
    """Not separable, so a wrong context changes which particle is better."""
    coupling = 50.0 * np.prod(points[:, ::2] - 0.3, axis=1)
    return evaluate_unit_rastrigin(points) * (1.0 + points[:, -1]) + coupling


OBJECTIVES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "coupled": evaluate_coupled,
    # Every swarm moves the sum towards 2, so together they often go too far.
    "overshoot": lambda points: np.abs(np.sum(points, axis=1) - 2.0),
    "ties": lambda points: np.sum(np.floor(points * 3.0), axis=1),
    "constant": lambda points: np.zeros(len(points)),
    "some_nan": lambda points: np.where(
        points[:, 0] > 0.6, np.nan, evaluate_coupled(points)
    ),
    # No finite value at first, so there is nothing to exchange.
    "mostly_inf": lambda points: np.where(
        np.max(points[:, :2], axis=1) > 0.3, np.inf, evaluate_coupled(points)
    ),
    "all_nan": lambda points: np.full(len(points), np.nan),
    "minus_inf": lambda points: np.where(points[:, 0] > 0.6, -np.inf, 1.0),
}
# Settings that change a short run.
LEARNING: dict[str, gfo.LearningSettings] = {
    "standard": gfo.LearningSettings(),
    "comprehensive": gfo.LearningSettings("comprehensive", refreshing_gap=2),
    "enhanced_comprehensive": gfo.LearningSettings(
        "enhanced_comprehensive", refreshing_gap=2, exploit_ratio=0.6
    ),
    "dimensional": gfo.LearningSettings("dimensional"),
}


def build_settings(setup: str, n_swarms: int) -> gfo.MultiSwarmSettings:
    """The settings of ``SETUPS[setup]``."""
    method, is_parallel = SETUPS[setup]
    return gfo.MultiSwarmSettings(
        method, n_swarms=n_swarms, parallel_swarms=is_parallel
    )


def build_learning_rule(
    label: str, d: int, seed: int
) -> Callable[[int, int, Callable[[np.ndarray], float]], Learning] | None:
    """The reference rule of ``LEARNING[label]`` for every swarm."""
    changed = {"refreshing_gap": 2, "exploit_ratio": 0.6}
    parameters = {
        name: changed.get(name, default)
        for name, default in LEARNING_METHODS[label].items()
    }

    def build_rule(
        swarm_d: int, first_particle: int, evaluate: Callable[[np.ndarray], float]
    ) -> Learning:
        """The rule of one swarm."""
        options = {
            "d": swarm_d,
            "seed": seed,
            "total_d": d,
            "first_particle": first_particle,
        }
        if label == "comprehensive":
            return build_comprehensive_rule(parameters, **options)
        if label == "enhanced_comprehensive":
            return build_enhanced_rule(parameters, width=UNIT_HI - UNIT_LO, **options)
        return build_dimensional_rule(evaluate)

    return None if label == "standard" else build_rule


def build_weights(
    method: str, iterations: int, seed: int
) -> Callable[[int, np.ndarray, float], np.ndarray]:
    """The reference weights of one inertia method with its defaults."""
    parameters = INERTIA_METHODS[method]
    if method in SWARM_METHODS:
        return lambda ii, values, gbest_val: calc_reference_weights(
            method, parameters, values, gbest_val
        )
    schedule = calc_reference_schedule(
        method, parameters, iterations=iterations, seed=seed
    )
    return lambda ii, values, gbest_val: np.full(values.shape[1], schedule[ii])


def run_both(
    objective: Callable[[np.ndarray], np.ndarray],
    setup: str,
    *,
    n_swarms: int = N_SWARMS,
    inertia: str = "constant",
    learning: str = "standard",
    lo: float | np.ndarray = UNIT_LO,
    hi: float | np.ndarray = UNIT_HI,
    **changes: int,
) -> tuple[SwarmRecorder, gfo.PSOResult, ReferenceCooperationRun]:
    """One run of the engine, and the same run in pure Python."""
    run: dict[str, int] = {**RUN, **changes}
    recorder = SwarmRecorder(objective)
    result = gfo.pso(
        recorder.evaluate,
        lo,
        hi,
        inertia=gfo.InertiaSettings(inertia),
        learning=LEARNING[learning],
        multiswarm=build_settings(setup, n_swarms),
        **run,
    )
    reference = run_reference_cooperation(
        objective,
        lo,
        hi,
        n_swarms=n_swarms,
        is_hybrid=SETUPS[setup][0] == "cooperative_hybrid",
        is_parallel=SETUPS[setup][1],
        inertia=build_weights(inertia, run["iterations"], run["seed"]),
        build_learning=build_learning_rule(learning, run["d"], run["seed"]),
        **run,
        **COEFFICIENTS,
    )
    return recorder, result, reference


def assert_recreated(
    recorder: SwarmRecorder, result: gfo.PSOResult, reference: ReferenceCooperationRun
) -> None:
    """The same result, and exactly the same evaluated points."""
    evaluated = np.concatenate(recorder.batches)
    moves = reference.points.reshape(-1, evaluated.shape[1])
    trials = np.reshape(reference.trials, (-1, moves.shape[1]))
    expected = np.concatenate([moves, trials])

    np.testing.assert_array_equal(result.loss_history, reference.loss_history)
    np.testing.assert_array_equal(result.best_pos, reference.best_pos)
    assert result.best_val == reference.best_val
    assert result.evaluations == len(evaluated) == len(expected)
    if reference.trials:
        # The engine evaluates the trials in another order.
        evaluated = evaluated[np.lexsort(evaluated.T)]
        expected = expected[np.lexsort(expected.T)]
    np.testing.assert_array_equal(evaluated, expected)


#### THE ALGORITHMS ####


@pytest.mark.parametrize("label", list(OBJECTIVES))
@pytest.mark.parametrize("setup", list(SETUPS))
def test_run_is_recreated_by_the_reference_engine(setup: str, label: str) -> None:
    """The whole run is recreated bit for bit in Python, for any objective. So
    the context, the turns, the exchange and the random numbers are right."""
    recorder, result, reference = run_both(OBJECTIVES[label], setup)

    assert_recreated(recorder, result, reference)
    # The control: the objectives do reach the parts of the code they are meant for.
    method, is_parallel = SETUPS[setup]
    if label == "coupled":
        assert (reference.n_exchanged > 0) == (method == "cooperative_hybrid")
        assert (reference.n_combined > reference.n_rejected) == is_parallel
    if label == "overshoot":
        assert (reference.n_rejected > 0) == is_parallel


@pytest.mark.parametrize(
    "changes",
    [
        {"d": 1, "n_swarms": 1},
        {"d": 4, "n_swarms": 4},
        {"d": 11, "n_swarms": 4},
        {"n_swarms": 1},
        {"n_particles": 4},
        {"n_particles": 9},
        {"iterations": 0},
        {"iterations": 1},
        {"iterations": 2},
    ],
)
@pytest.mark.parametrize("setup", list(SETUPS))
def test_other_sizes_are_recreated(setup: str, changes: dict[str, int]) -> None:
    """One dimension, one dimension per swarm, unequal swarms, one swarm, the
    smallest swarm of the hybrid, and runs that end at once."""
    if changes.get("iterations") == 0:
        multiswarm = build_settings(setup, N_SWARMS)
        recorder, result = record_unit_run(
            evaluate_coupled, multiswarm=multiswarm, **{**RUN, **changes}
        )
        assert result.evaluations == len(recorder.batches) == 0
        assert result.best_val == np.inf
        return
    assert_recreated(*run_both(evaluate_coupled, setup, **changes))


def test_one_particle_per_swarm_is_recreated() -> None:
    """CPSO-S_K has no smallest swarm."""
    assert_recreated(*run_both(evaluate_coupled, "cooperative", n_particles=1))


@pytest.mark.parametrize("setup", list(SETUPS))
def test_every_dimension_keeps_its_own_bounds(setup: str) -> None:
    """Different bounds per dimension: every swarm uses those of its dimensions."""
    lo = np.array([-1.0, 0.0, 2.0, -8.0, 0.5, -3.0, 10.0])
    hi = np.array([1.0, 4.0, 2.5, 8.0, 1.0, -1.0, 90.0])

    def evaluate_scaled(points: np.ndarray) -> np.ndarray:
        """The coupled landscape on this box."""
        return evaluate_coupled((points - lo) / (hi - lo))

    assert_recreated(*run_both(evaluate_scaled, setup, lo=lo, hi=hi))


@pytest.mark.parametrize("learning", list(LEARNING))
@pytest.mark.parametrize("inertia", ["linear", *SWARM_METHODS])
@pytest.mark.parametrize("setup", list(SETUPS))
def test_combinations_are_recreated(setup: str, inertia: str, learning: str) -> None:
    """Every swarm applies the inertia and learning rules to itself: ranks,
    success rates, exemplars and trials of one swarm never depend on another."""
    assert_recreated(
        *run_both(evaluate_coupled, setup, inertia=inertia, learning=learning)
    )


def test_dimensions_are_split_as_in_the_paper() -> None:
    """n mod K swarms have ceil(n / K) dimensions, the others floor(n / K). While
    a swarm moves, the dimensions of the others stay at the context."""
    sizes = [len(dims) for dims in split_reference_dimensions(30, 7)]
    assert sizes == [5, 5, 4, 4, 4, 4, 4]

    multiswarm = gfo.MultiSwarmSettings("cooperative", n_swarms=7)
    run = {"d": 30, "n_particles": 5, "iterations": 4, "seed": 1}
    recorder, _ = record_unit_run(evaluate_coupled, multiswarm=multiswarm, **run)
    for turn, batch in enumerate(recorder.batches):
        is_moving = np.ptp(batch, axis=0) > 0.0
        expected = np.repeat(np.arange(7), sizes) == turn % 7
        np.testing.assert_array_equal(is_moving, expected)


def test_one_cooperative_swarm_is_the_standard_pso() -> None:
    """A single part with all dimensions is the plain run, bit for bit."""
    standard, expected = record_unit_run(evaluate_coupled, **RUN)
    for setup in ("cooperative", "cooperative_parallel"):
        multiswarm = build_settings(setup, 1)
        one, result = record_unit_run(evaluate_coupled, multiswarm=multiswarm, **RUN)
        np.testing.assert_array_equal(one.stack_points(), standard.stack_points())
        assert_same_result(result, expected)


def test_parallel_swarms_are_evaluated_in_one_call() -> None:
    """A vectorized objective gets all particles of all swarms together, and at
    most one more point per iteration."""
    multiswarm = build_settings("cooperative_hybrid_parallel", N_SWARMS)
    recorder, result = record_unit_run(evaluate_coupled, multiswarm=multiswarm, **RUN)
    n_points = np.array([len(batch) for batch in recorder.batches])
    is_move = n_points == (N_SWARMS + 1) * RUN["n_particles"]

    assert np.count_nonzero(is_move) == RUN["iterations"]
    assert np.all(n_points[~is_move] == 1)
    assert not np.any(~is_move[1:] & ~is_move[:-1])
    assert result.evaluations == np.sum(n_points)


@pytest.mark.parametrize(("d", "n_swarms"), [(1, 1), (2, 2), (10, 2), (11, 3), (30, 6)])
def test_default_number_of_swarms(d: int, n_swarms: int) -> None:
    """About 5 dimensions per swarm, and at least two swarms."""
    run = {**RUN, "d": d}
    _, default = record_unit_run(
        evaluate_coupled, multiswarm=gfo.MultiSwarmSettings("cooperative"), **run
    )
    multiswarm = gfo.MultiSwarmSettings("cooperative", n_swarms=n_swarms)
    _, expected = record_unit_run(evaluate_coupled, multiswarm=multiswarm, **run)

    assert default.evaluations == n_swarms * RUN["n_particles"] * RUN["iterations"]
    assert_same_result(default, expected)


#### THE SAME RUN ON ANY NUMBER OF CORES ####


def assert_same_in_parallel(layout: str, *, seeds: int, **options: object) -> None:
    """Compare the parallel with the serial run, for several objectives."""
    cases = [(evaluate_many_uneven, True), (evaluate_many_with_ties, True)]
    if layout != "nested":
        cases.append((evaluate_one, False))
    for objective, vectorized in cases:
        for seed in range(seeds):
            run = {**options, "seed": seed, "vectorized": vectorized}
            serial = gfo.pso(objective, -2.0, 3.0, **run)
            parallel = gfo.pso(
                objective, -2.0, 3.0, parallel=PARALLEL_LAYOUTS[layout], **run
            )
            assert_same_result(parallel, serial)
            assert parallel.evaluations == serial.evaluations


@pytest.mark.parametrize("layout", list(PARALLEL_LAYOUTS))
@pytest.mark.parametrize("learning", list(LEARNING))
@pytest.mark.parametrize("setup", list(SETUPS))
def test_parallel_runs_equal_the_serial_run(
    setup: str, learning: str, layout: str
) -> None:
    """Threads, workers and both together give the serial run, with every
    learning method."""
    assert_same_in_parallel(
        layout,
        seeds=2,
        d=7,
        n_particles=23,
        iterations=40,
        learning=LEARNING[learning],
        multiswarm=build_settings(setup, N_SWARMS),
    )


@pytest.mark.parametrize("inertia", list(INERTIA_METHODS))
@pytest.mark.parametrize("setup", list(SETUPS))
def test_every_inertia_method_is_the_same_in_parallel(
    setup: str, inertia: str
) -> None:
    """Every inertia method runs with both, the same on workers with threads."""
    assert_same_in_parallel(
        "nested",
        seeds=1,
        d=5,
        n_particles=23,
        iterations=40,
        inertia=gfo.InertiaSettings(inertia),
        multiswarm=build_settings(setup, 2),
    )


@pytest.mark.parametrize("learning", list(LEARNING))
@pytest.mark.parametrize("setup", list(SETUPS))
def test_cpp_objective_gives_the_same_run_in_every_mode(
    setup: str, learning: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A C++ problem with many particles, on threads and with diagnostics, gives
    the vectorized run. The banner names the method and the swarms."""
    problem = gfo.cpp_problems.Rastrigin()
    options = {
        **RUN,
        "n_particles": 200,
        "learning": LEARNING[learning],
        "multiswarm": build_settings(setup, N_SWARMS),
    }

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
    banner = capsys.readouterr().out
    method, is_parallel = SETUPS[setup]
    switch = "on" if is_parallel else "off"
    assert f"{method}(n_swarms=3, parallel_swarms={switch})" in banner
    assert f"Evaluations = {expected.evaluations} " in banner


#### THE INTERFACE ####


def test_history_numbers_the_particles_over_all_swarms(tmp_path: Path) -> None:
    """history.csv has every evaluated point of every swarm, complete and with
    its own particle number."""
    options = {
        **RUN,
        "multiswarm": gfo.MultiSwarmSettings("cooperative_hybrid", n_swarms=N_SWARMS),
    }
    recorder, _ = record_unit_run(evaluate_coupled, **options)
    gfo.pso(
        evaluate_coupled,
        UNIT_LO,
        UNIT_HI,
        vectorized=True,
        save_history=True,
        run_dir=tmp_path,
        optimizer_dir="opt",
        **options,
    )
    # The loader checks that every iteration has particles 0, 1, 2, ...
    history = post.load_history(tmp_path / "opt")
    evaluated = np.concatenate(recorder.batches)

    assert history.positions.shape[1] == (N_SWARMS + 1) * RUN["n_particles"]
    np.testing.assert_allclose(
        history.positions.reshape(evaluated.shape), evaluated, rtol=CSV_RTOL
    )


def test_single_is_the_default_run() -> None:
    """Leaving multiswarm out, gfo.MultiSwarmSettings() and "single" are one run."""
    default, _ = record_unit_run(evaluate_coupled, **RUN)
    for settings in (gfo.MultiSwarmSettings(), gfo.MultiSwarmSettings("single")):
        recorder, _ = record_unit_run(evaluate_coupled, multiswarm=settings, **RUN)
        np.testing.assert_array_equal(recorder.stack_points(), default.stack_points())


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        (
            {"multiswarm": gfo.MultiSwarmSettings("cpso")},
            ValueError,
            "Unknown multi-swarm method 'cpso'.*single, cooperative",
        ),
        (
            {"multiswarm": gfo.MultiSwarmSettings("single", n_swarms=2)},
            ValueError,
            "'single' takes no parameters, got n_swarms",
        ),
        *(
            (
                {"multiswarm": gfo.MultiSwarmSettings("cooperative", n_swarms=wrong)},
                ValueError,
                "n_swarms",
            )
            for wrong in (0, -1, 8, 2.5, np.nan, np.inf)
        ),
        (
            {"multiswarm": gfo.MultiSwarmSettings("cooperative", n_swarms="2")},
            TypeError,
            "n_swarms.*number",
        ),
        (
            {"multiswarm": gfo.MultiSwarmSettings("cooperative", parallel_swarms=2)},
            ValueError,
            "parallel_swarms must be true or false",
        ),
        (
            {"multiswarm": gfo.MultiSwarmSettings("single", parallel_swarms=True)},
            ValueError,
            "'single' takes no parameters, got parallel_swarms",
        ),
        ({"multiswarm": gfo.MultiSwarmSettings(2)}, TypeError, "must be a name"),
        ({"multiswarm": "cooperative"}, TypeError, "gfo.MultiSwarmSettings"),
        (
            {
                "multiswarm": gfo.MultiSwarmSettings("cooperative_hybrid"),
                "n_particles": 3,
            },
            ValueError,
            "at least 4 particles",
        ),
        (
            {
                "multiswarm": gfo.MultiSwarmSettings("cooperative"),
                "learning": gfo.LearningSettings("comprehensive"),
                "n_particles": 2,
            },
            ValueError,
            "at least 3 particles",
        ),
        (
            {
                "multiswarm": gfo.MultiSwarmSettings("cooperative"),
                "learning": gfo.LearningSettings("dimensional", share_trials=False),
            },
            ValueError,
            "share_trials",
        ),
    ],
)
@pytest.mark.parametrize("workers", [1, 2])
def test_invalid_settings_raise(
    changes: dict[str, object], error: type[Exception], message: str, workers: int
) -> None:
    """Every mistake raises before the run starts, also with workers."""
    parallel = gfo.ParallelSettings(workers=workers)
    with pytest.raises(error, match=message):
        gfo.pso(evaluate_one, 0.0, 1.0, **{**RUN, "parallel": parallel, **changes})


def test_python_lists_every_method_and_parameter() -> None:
    """The Python settings, their documentation and the README name every
    method of the C++ table."""
    documentation = gfo.MultiSwarmSettings.__doc__
    readme = README.read_text(encoding="utf-8")
    parameters = {name for defaults in METHODS.values() for name in defaults}

    assert get_args(MultiSwarmMethod) == tuple(METHODS)
    assert set(gfo.MultiSwarmSettings.__slots__) == {"method", *parameters}
    for method in METHODS:
        assert f"``{method}``" in documentation
        assert f"`{method}`" in readme
    for name in parameters:
        assert f"``{name}``" in documentation
        assert f"`{name}`" in readme
