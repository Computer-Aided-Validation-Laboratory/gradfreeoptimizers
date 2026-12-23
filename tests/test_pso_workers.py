"""Verification of worker processes: the same run as a serial one.

A Python objective with ``parallel=gfo.ParallelSettings(cores=n)`` runs in n
worker processes (see gfo/workers.py), or in one process on n C++ threads with
``threads_per_worker=n``.

Which worker takes which particle changes from run to run, so any mistake in
the coordination (a particle skipped or taken twice, a global best read while
it changes, an iteration started early) shows up as a different result sooner
or later. Every comparison is exact.
"""

import os
import time

import numpy as np
import pytest

import gfo

SETTINGS = {"d": 5, "n_particles": 23, "iterations": 60, "vectorized": False}


def evaluate_rastrigin(x: np.ndarray) -> float:
    """Rastrigin of one point: a plain objective."""
    return float(np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x) + 10.0))


def evaluate_uneven(x: np.ndarray) -> float:
    """Some points take much longer than others, so workers get out of step."""
    if x[0] > 0.5:
        time.sleep(0.0005)
    return float(np.sum((x - 0.3) ** 2))


def evaluate_with_ties(x: np.ndarray) -> float:
    """Few distinct values: the global best must go to the lowest index."""
    return float(np.sum(np.round(np.abs(x))))


def modify_point(x: np.ndarray) -> float:
    """Changing the point it was given must not change the swarm."""
    value = float(np.sum(x * x))
    x[:] = np.nan
    return value


def raise_sometimes(x: np.ndarray) -> float:
    """Raise for some points, to check that the error stops the run."""
    if x[0] > 1.0:
        raise KeyError("objective failed")
    return float(np.sum(x * x))


def return_text(x: np.ndarray) -> str:
    """Return text instead of a number, to check the type error."""
    return "nope"


def die(x: np.ndarray) -> float:
    """Kill the worker process, to check that the main program notices."""
    os._exit(3)


@pytest.mark.parametrize("workers", [2, 7, 16])
@pytest.mark.parametrize(
    "objective",
    [evaluate_rastrigin, evaluate_uneven, evaluate_with_ties, modify_point],
)
def test_workers_give_the_serial_run(objective: object, workers: int) -> None:
    """Loss history and best point are bit for bit those of a serial run."""
    parallel_settings = gfo.ParallelSettings(cores=workers)
    for seed in range(5):
        serial = gfo.pso(objective, -2.0, 3.0, seed=seed, **SETTINGS)
        parallel = gfo.pso(
            objective, -2.0, 3.0, seed=seed, parallel=parallel_settings, **SETTINGS
        )

        np.testing.assert_array_equal(parallel.loss_history, serial.loss_history)
        np.testing.assert_array_equal(parallel.best_pos, serial.best_pos)
        assert parallel.best_val == serial.best_val
        assert parallel.evaluations == serial.evaluations


@pytest.mark.parametrize(
    "changes",
    [
        {"n_particles": 1},
        {"iterations": 0},
        {"iterations": 1},
        {"initial_velocity_rate": 0.4, "max_velocity_rate": 0.05},
        {"inertia": 0.9, "acceleration1": 0.5, "acceleration2": 2.5},
    ],
)
def test_settings_reach_the_workers(changes: dict) -> None:
    options = {**SETTINGS, **changes}
    parallel_settings = gfo.ParallelSettings(cores=4)
    serial = gfo.pso(evaluate_rastrigin, -2.0, 3.0, **options)
    parallel = gfo.pso(
        evaluate_rastrigin, -2.0, 3.0, parallel=parallel_settings, **options
    )

    np.testing.assert_array_equal(parallel.loss_history, serial.loss_history)
    np.testing.assert_array_equal(parallel.best_pos, serial.best_pos)


@pytest.mark.parametrize(
    ("objective", "error"),
    [(raise_sometimes, KeyError), (return_text, TypeError), (die, RuntimeError)],
)
def test_a_failing_worker_stops_the_run(objective: object, error: type) -> None:
    """No worker waits forever, and the next run works again."""
    parallel_settings = gfo.ParallelSettings(cores=4)
    with pytest.raises(error):
        gfo.pso(objective, -2.0, 3.0, parallel=parallel_settings, **SETTINGS)
    result = gfo.pso(
        evaluate_rastrigin, -2.0, 3.0, parallel=parallel_settings, **SETTINGS
    )

    assert np.isfinite(result.best_val)


@pytest.mark.parametrize(
    ("parallel_settings", "changes"),
    [
        (gfo.ParallelSettings(cores=2, groups_per_worker=2), {}),
        (gfo.ParallelSettings(cores=1, groups_per_worker=2), {"vectorized": True}),
        (gfo.ParallelSettings(cores=2, groups_per_worker=0), {"vectorized": True}),
        (gfo.ParallelSettings(cores=2), {"verbose": True}),
        (gfo.ParallelSettings(cores=2), {"save_loss": True}),
        (gfo.ParallelSettings(cores=4, threads_per_worker=2), {}),
        (gfo.ParallelSettings(cores=4, threads_per_worker=3), {"vectorized": True}),
    ],
    ids=[
        "one_point",
        "one_worker",
        "zero_groups",
        "verbose",
        "files",
        "nested_one_point",
        "not_a_multiple",
    ],
)
def test_invalid_worker_settings_raise(
    parallel_settings: gfo.ParallelSettings, changes: dict
) -> None:
    options = {**SETTINGS, **changes}
    with pytest.raises(ValueError, match="(?i)worker"):
        gfo.pso(evaluate_rastrigin, -2.0, 3.0, parallel=parallel_settings, **options)


def evaluate_many_rastrigin(points: np.ndarray) -> np.ndarray:
    """Rastrigin of every row: a plain vectorized objective."""
    return np.sum(
        points * points - 10.0 * np.cos(2.0 * np.pi * points) + 10.0, axis=1
    )


def evaluate_many_uneven(points: np.ndarray) -> np.ndarray:
    """The first group is slow, so workers get out of step."""
    if points[0, 0] > 0.5:
        time.sleep(0.001)
    return np.sum((points - 0.3) ** 2, axis=1)


def evaluate_many_with_ties(points: np.ndarray) -> np.ndarray:
    """Few distinct values: the global best must go to the lowest index."""
    return np.sum(np.round(np.abs(points)), axis=1)


def modify_points(points: np.ndarray) -> np.ndarray:
    """Evaluate, then overwrite the points: must not change the swarm."""
    values = np.sum(points * points, axis=1)
    points[:] = np.nan
    return values


def return_one_value_too_many(points: np.ndarray) -> np.ndarray:
    """Return one value too many, to check the shape error."""
    return np.zeros(len(points) + 1)


def raise_for_group(points: np.ndarray) -> np.ndarray:
    """Always raise, to check that a failing group stops the run."""
    raise KeyError("objective failed")


VECTORIZED = {**SETTINGS, "vectorized": True}


@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize("cores", [1, 3])
def test_one_process_on_threads_gives_the_serial_run(
    cores: int, vectorized: bool
) -> None:
    """threads_per_worker = cores: one process, the swarm moved on C++ threads.
    cores = 1 is a serial run."""
    objective = evaluate_many_rastrigin if vectorized else evaluate_rastrigin
    options = {**SETTINGS, "vectorized": vectorized}
    parallel_settings = gfo.ParallelSettings(cores=cores, threads_per_worker=cores)
    serial = gfo.pso(objective, -2.0, 3.0, **options)
    parallel = gfo.pso(objective, -2.0, 3.0, parallel=parallel_settings, **options)

    np.testing.assert_array_equal(parallel.loss_history, serial.loss_history)
    np.testing.assert_array_equal(parallel.best_pos, serial.best_pos)
    assert parallel.diagnostics.threads == cores


@pytest.mark.parametrize("groups", [None, 1, 2, 4, 50])
@pytest.mark.parametrize("workers", [2, 3, 8])
@pytest.mark.parametrize(
    "objective",
    [
        evaluate_many_rastrigin,
        evaluate_many_uneven,
        evaluate_many_with_ties,
        modify_points,
    ],
)
def test_groups_give_the_serial_run(
    objective: object, workers: int, groups: int | None
) -> None:
    """Bit for bit the run with one call for the whole swarm. 23 particles do
    not divide evenly, and 50 groups per worker are more than there are
    particles."""
    parallel_settings = gfo.ParallelSettings(cores=workers, groups_per_worker=groups)
    for seed in range(3):
        serial = gfo.pso(objective, -2.0, 3.0, seed=seed, **VECTORIZED)
        parallel = gfo.pso(
            objective, -2.0, 3.0, seed=seed, parallel=parallel_settings, **VECTORIZED
        )

        np.testing.assert_array_equal(parallel.loss_history, serial.loss_history)
        np.testing.assert_array_equal(parallel.best_pos, serial.best_pos)
        assert parallel.evaluations == serial.evaluations


@pytest.mark.parametrize(
    ("objective", "error"),
    [(return_one_value_too_many, ValueError), (raise_for_group, KeyError)],
)
def test_a_failing_group_stops_the_run(objective: object, error: type) -> None:
    parallel_settings = gfo.ParallelSettings(cores=4)
    with pytest.raises(error):
        gfo.pso(objective, -2.0, 3.0, parallel=parallel_settings, **VECTORIZED)
    result = gfo.pso(
        evaluate_many_rastrigin, -2.0, 3.0, parallel=parallel_settings, **VECTORIZED
    )

    assert np.isfinite(result.best_val)


NESTED_LAYOUTS = [(4, 2), (6, 3), (8, 2), (8, 4)]


@pytest.mark.parametrize("groups", [None, 1, 4])
@pytest.mark.parametrize(("cores", "threads"), NESTED_LAYOUTS)
@pytest.mark.parametrize(
    "objective",
    [
        evaluate_many_rastrigin,
        evaluate_many_uneven,
        evaluate_many_with_ties,
        modify_points,
    ],
)
def test_nested_workers_give_the_serial_run(
    objective: object, cores: int, threads: int, groups: int | None
) -> None:
    """cores / threads worker processes, each moving its groups on several
    threads: bit for bit the serial run."""
    parallel_settings = gfo.ParallelSettings(
        cores=cores, threads_per_worker=threads, groups_per_worker=groups
    )
    for seed in range(3):
        serial = gfo.pso(objective, -2.0, 3.0, seed=seed, **VECTORIZED)
        parallel = gfo.pso(
            objective, -2.0, 3.0, seed=seed, parallel=parallel_settings, **VECTORIZED
        )

        np.testing.assert_array_equal(parallel.loss_history, serial.loss_history)
        np.testing.assert_array_equal(parallel.best_pos, serial.best_pos)
        assert parallel.evaluations == serial.evaluations
        assert parallel.diagnostics.threads == cores


@pytest.mark.parametrize(
    "changes",
    [
        {"n_particles": 1},
        {"n_particles": 200},
        {"iterations": 1},
        {"initial_velocity_rate": 0.4, "max_velocity_rate": 0.05},
        {"inertia": 0.9, "acceleration1": 0.5, "acceleration2": 2.5},
    ],
)
def test_settings_reach_nested_workers(changes: dict) -> None:
    options = {**VECTORIZED, **changes}
    parallel_settings = gfo.ParallelSettings(cores=4, threads_per_worker=2)
    serial = gfo.pso(evaluate_many_rastrigin, -2.0, 3.0, **options)
    parallel = gfo.pso(
        evaluate_many_rastrigin, -2.0, 3.0, parallel=parallel_settings, **options
    )

    np.testing.assert_array_equal(parallel.loss_history, serial.loss_history)
    np.testing.assert_array_equal(parallel.best_pos, serial.best_pos)


@pytest.mark.parametrize(
    ("objective", "error"),
    [(return_one_value_too_many, ValueError), (raise_for_group, KeyError)],
)
def test_a_failing_group_stops_a_nested_run(objective: object, error: type) -> None:
    parallel_settings = gfo.ParallelSettings(cores=4, threads_per_worker=2)
    with pytest.raises(error):
        gfo.pso(objective, -2.0, 3.0, parallel=parallel_settings, **VECTORIZED)
    result = gfo.pso(
        evaluate_many_rastrigin, -2.0, 3.0, parallel=parallel_settings, **VECTORIZED
    )

    assert np.isfinite(result.best_val)
