"""Verification of the random numbers and of full determinism from the seed.

The engine draws every random number of a run from one wyrand stream, at a
position fixed by (block, particle, dimension, slot), see src/pso/wyrand.hpp
and pso_detail::first_draw. These tests check, from the bottom up:

1. The layout gives every random number of a run its own position.
2. The engine's stream is exactly wyrand, at any position, and its doubles
   are uniform on [0, 1).
3. A whole run is recreated bit for bit by reference_engine.py, a pure-Python
   version of the engine, from the seed alone.
4. A particle's random numbers do not depend on the swarm size, and a run
   does not depend on earlier runs, the process or the thread count.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gfo
from gfo import _pso
from gfo.constants import pso_defaults
from pso_testing import (
    KS_CRITICAL_FACTOR,
    UNIT_HI,
    UNIT_LO,
    SwarmRecorder,
    calc_ks_uniform,
    calc_trajectory_hash,
    evaluate_unit_rastrigin,
    record_unit_run,
)
from reference_engine import (
    calc_cell,
    calc_stream_start,
    calc_position,
    generate_bits,
    run_reference_pso,
    to_unit,
)

TESTS_DIR = Path(__file__).resolve().parent
SEEDS = [0, 1, 42, 2**32, 2**63, 2**64 - 1]
STREAM_LENGTH = 10_000
# Statistical checks: enough draws that the critical values are tight.
N_STATISTICAL = 100_000
# Correlation of independent samples has standard deviation 1 / sqrt(n).
CORRELATION_SIGMAS = 4.0
# First raw numbers of the stream for seed 42, from the reference (wyrand
# checked against upstream wyhash.h, the seed spreading against splitmix64).
# Pinned so an edit to a constant that changes the engine and the reference
# together still shows.
SEED_42_FIRST_BITS = [
    0x596F5DF7FB8C5349,
    0xAD02646743FB79E8,
    0x01588991D67BA3EE,
    0xB0E420DCC49DB874,
]
# splitmix64 seeded with 0 returns 0xE220A8397B1DCDAF first: its finalizer
# applied to 0 + 0x9E3779B97F4A7C15 (published reference output).
SPLITMIX64_INPUT = 0x9E3779B97F4A7C15
SPLITMIX64_FIRST_OUTPUT = 0xE220A8397B1DCDAF
DEFAULT_SETTINGS = {
    "inertia": pso_defaults.DEFAULT_INERTIA,
    "acceleration1": pso_defaults.DEFAULT_ACCELERATION,
    "acceleration2": pso_defaults.DEFAULT_ACCELERATION,
    "max_velocity_rate": pso_defaults.DEFAULT_MAX_VELOCITY_RATE,
    "initial_velocity_rate": pso_defaults.DEFAULT_INITIAL_VELOCITY_RATE,
}


def make_reference_bits(seed: int, count: int) -> np.ndarray:
    """The first ``count`` reference wyrand numbers, as uint64."""
    return np.array(list(generate_bits(seed, count)), dtype=np.uint64)


#### 1. LAYOUT ####


@pytest.mark.parametrize(
    ("n", "d", "iterations"), [(1, 1, 10), (7, 3, 20), (30, 4, 60)]
)
def test_every_random_number_of_a_run_has_its_own_position(
    n: int, d: int, iterations: int
) -> None:
    """No two random numbers of a run share a stream position.

    Every (block, particle, dimension, slot) of a run is mapped to a position;
    all must differ. The engine uses the same formula, which test 3 confirms:
    any other formula would pick other numbers and break the bit-for-bit match.
    """
    positions = [
        calc_position(d, block, particle, dim, slot)
        for block in range(iterations + 1)
        for particle in range(n)
        for dim in range(d)
        for slot in range(2)
    ]

    assert len(set(positions)) == len(positions)


def test_cells_are_numbered_without_gaps() -> None:
    """The Cantor pairing numbers the cells 0, 1, 2, ... with no gap.

    All (block, particle) pairs with block + particle < K take exactly the
    cells 0 ... K (K + 1) / 2 - 1, so the stream is used densely.
    """
    diagonals = 40
    cells = [
        calc_cell(block, particle)
        for block in range(diagonals)
        for particle in range(diagonals - block)
    ]

    assert sorted(cells) == list(range(diagonals * (diagonals + 1) // 2))


#### 2. THE STREAM ####


@pytest.mark.parametrize("seed", SEEDS)
def test_engine_stream_matches_the_wyrand_reference(seed: int) -> None:
    """The engine's raw numbers equal sequential wyrand, for any 64-bit seed."""
    np.testing.assert_array_equal(
        _pso.random_bits(seed, 0, STREAM_LENGTH),
        make_reference_bits(seed, STREAM_LENGTH),
    )


@pytest.mark.parametrize("seed", [3, 2**63 + 5])
def test_random_access_matches_running_the_stream(seed: int) -> None:
    """Reading the stream at any position equals running it up to there.

    The engine jumps straight to position k (state = seed + (k + 1) STEP); the
    reference runs the generator k times. Windows at many starting positions
    must agree.
    """
    reference = make_reference_bits(seed, STREAM_LENGTH)
    for start in (0, 1, 2, 17, 999, 4096, 7777, STREAM_LENGTH - 10):
        np.testing.assert_array_equal(
            _pso.random_bits(seed, start, 10), reference[start : start + 10]
        )


def test_seed_spreading_is_the_splitmix64_finalizer() -> None:
    """The seed is spread with splitmix64's finalizer, checked on its known
    output (the engine's spreading is covered by the stream tests above)."""
    assert calc_stream_start(SPLITMIX64_INPUT) == SPLITMIX64_FIRST_OUTPUT


def test_known_values_are_pinned() -> None:
    """The first numbers for seed 42 equal the pinned literals."""
    np.testing.assert_array_equal(
        _pso.random_bits(42, 0, len(SEED_42_FIRST_BITS)),
        np.array(SEED_42_FIRST_BITS, dtype=np.uint64),
    )


def test_units_are_the_53_bit_grid_on_the_unit_interval() -> None:
    """Doubles are k / 2^53 with k in [0, 2^53), the top 53 bits of a draw."""
    units = _pso.random_units(7, 0, N_STATISTICAL)
    bits = _pso.random_bits(7, 0, N_STATISTICAL)
    scaled = units * 2.0**53

    np.testing.assert_array_equal(scaled, np.floor(scaled))
    assert units.min() >= 0.0
    assert units.max() < 1.0
    np.testing.assert_array_equal(units, [to_unit(int(value)) for value in bits])


def test_units_are_uniform() -> None:
    """The doubles are uniform on [0, 1) (Kolmogorov-Smirnov test)."""
    units = _pso.random_units(11, 0, N_STATISTICAL)

    assert calc_ks_uniform(units) < KS_CRITICAL_FACTOR / np.sqrt(units.size)


@pytest.mark.parametrize("offset", [1, 2, 2**32], ids=["s+1", "s+2", "s+2^32"])
def test_streams_of_nearby_seeds_are_uncorrelated(offset: int) -> None:
    """Seeds that differ by a little, or by 2^32, give uncorrelated streams.

    With the raw seed as the wyrand state these streams were strongly
    correlated (-0.25 for s, s + 1 and -0.32 for s, s + 2^32): their states
    differ by the same small amount at every position. The seed spreading
    (splitmix64 finalizer) removes this; the tests use seeds 0, 1, 2, ... and
    count them as independent runs.
    """
    first = _pso.random_units(5, 0, N_STATISTICAL)
    second = _pso.random_units(5 + offset, 0, N_STATISTICAL)
    limit = CORRELATION_SIGMAS / np.sqrt(N_STATISTICAL)

    assert abs(np.corrcoef(first, second)[0, 1]) < limit


def test_neighbouring_draws_are_uncorrelated() -> None:
    """Consecutive numbers of one stream are uncorrelated (lag 1)."""
    units = _pso.random_units(5, 0, N_STATISTICAL)
    limit = CORRELATION_SIGMAS / np.sqrt(N_STATISTICAL)

    assert abs(np.corrcoef(units[:-1], units[1:])[0, 1]) < limit


#### 3. WHOLE RUNS FROM THE SEED ####

RASTRIGIN = gfo.problems.Rastrigin()
REFERENCE_CASES: dict[str, dict] = {
    "defaults": {
        "objective": RASTRIGIN.evaluate,
        "lo": RASTRIGIN.lo,
        "hi": RASTRIGIN.hi,
        "run": {"d": 3, "n_particles": 12, "iterations": 40, "seed": 7},
        "settings": DEFAULT_SETTINGS,
    },
    "clamped_with_bounces": {
        "objective": evaluate_unit_rastrigin,
        "lo": UNIT_LO,
        "hi": UNIT_HI,
        "run": {"d": 4, "n_particles": 15, "iterations": 40, "seed": 3},
        "settings": {
            "inertia": 1.2,
            "acceleration1": 2.5,
            "acceleration2": 2.5,
            "max_velocity_rate": 0.2,
            "initial_velocity_rate": 0.02,
        },
    },
    "at_rest_asymmetric": {
        "objective": evaluate_unit_rastrigin,
        "lo": UNIT_LO,
        "hi": UNIT_HI,
        "run": {"d": 3, "n_particles": 10, "iterations": 40, "seed": 5},
        "settings": {
            "inertia": 0.4,
            "acceleration1": 0.5,
            "acceleration2": 2.0,
            "max_velocity_rate": 0.15,
            "initial_velocity_rate": 0.0,
        },
    },
    "per_dimension_bounds": {
        "objective": lambda points: np.sum(points**2, axis=1),
        "lo": [-3.0, 0.5, 100.0],
        "hi": [5.0, 0.75, 300.0],
        "run": {"d": 3, "n_particles": 10, "iterations": 30, "seed": 1},
        "settings": DEFAULT_SETTINGS,
    },
    "one_dimension": {
        "objective": RASTRIGIN.evaluate,
        "lo": RASTRIGIN.lo,
        "hi": RASTRIGIN.hi,
        "run": {"d": 1, "n_particles": 8, "iterations": 30, "seed": 2},
        "settings": DEFAULT_SETTINGS,
    },
    "one_particle": {
        "objective": RASTRIGIN.evaluate,
        "lo": RASTRIGIN.lo,
        "hi": RASTRIGIN.hi,
        "run": {"d": 2, "n_particles": 1, "iterations": 30, "seed": 4},
        "settings": DEFAULT_SETTINGS,
    },
    "wide_seed": {
        "objective": RASTRIGIN.evaluate,
        "lo": RASTRIGIN.lo,
        "hi": RASTRIGIN.hi,
        "run": {"d": 2, "n_particles": 10, "iterations": 30, "seed": 2**40 + 3},
        "settings": DEFAULT_SETTINGS,
    },
}


@pytest.mark.parametrize("label", list(REFERENCE_CASES))
def test_run_is_recreated_by_the_reference_engine(label: str) -> None:
    """The whole run is recreated bit for bit by the pure-Python reference.

    Every evaluated point and value, the loss history and the result must be
    identical. The reference rebuilds the run from the seed alone, with its
    own wyrand, layout and PSO, so this proves the run is fully determined by
    the seed and the settings.
    """
    case = REFERENCE_CASES[label]
    recorder = SwarmRecorder(case["objective"])
    result = gfo.pso(
        recorder.evaluate, case["lo"], case["hi"], **case["run"], **case["settings"]
    )
    reference = run_reference_pso(
        case["objective"], case["lo"], case["hi"], **case["run"], **case["settings"]
    )

    np.testing.assert_array_equal(recorder.stack_points(), reference.points)
    np.testing.assert_array_equal(recorder.stack_values(), reference.values)
    np.testing.assert_array_equal(result.loss_history, reference.loss_history)
    np.testing.assert_array_equal(result.best_pos, reference.best_pos)
    assert result.best_val == reference.best_val


def test_reference_cases_include_wall_bounces() -> None:
    """The clamped case really exercises the reflection (points on a wall).

    Measured: 330 of 2400 evaluated coordinates on a wall.
    """
    case = REFERENCE_CASES["clamped_with_bounces"]
    recorder, _ = record_unit_run(case["objective"], **case["run"], **case["settings"])
    points = recorder.stack_points()

    assert np.count_nonzero((points == UNIT_LO) | (points == UNIT_HI)) > 100


#### 4. NOTHING ELSE CHANGES A RUN ####


def test_particles_do_not_depend_on_the_swarm_size() -> None:
    """A particle's random numbers do not depend on how many particles there are.

    Without the social term (acceleration2 = 0) the particles never interact,
    so each one's path depends only on its own random numbers. The first five
    particles must then follow identical paths in swarms of 5, 8 and 20.
    """
    first_paths = []
    for n_particles in (5, 8, 20):
        recorder, _ = record_unit_run(
            evaluate_unit_rastrigin,
            3,
            n_particles=n_particles,
            iterations=40,
            seed=9,
            acceleration2=0.0,
        )
        first_paths.append(recorder.stack_points()[:, :5])

    for paths in first_paths[1:]:
        np.testing.assert_array_equal(paths, first_paths[0])


def record_hash(seed: int) -> str:
    """Trajectory hash of a short unit-box run on 4 threads of this process."""
    parallel_settings = gfo.ParallelSettings(workers=1, threads_per_worker=4)
    recorder, _ = record_unit_run(
        evaluate_unit_rastrigin,
        3,
        n_particles=12,
        iterations=40,
        seed=seed,
        parallel=parallel_settings,
    )
    return calc_trajectory_hash(recorder.stack_points(), recorder.stack_values())


def test_repeated_runs_are_identical() -> None:
    """A run is identical every time, whatever ran before it in the process."""
    hashes = []
    for seed in (11, 12, 11, 2**50, 11):
        if seed == 11:
            hashes.append(record_hash(seed))
        else:
            record_hash(seed)

    assert len(set(hashes)) == 1


# Run in a fresh interpreter: prints the trajectory hash of record_hash(11).
CHILD_SCRIPT = """
from test_pso_rng import record_hash
print(record_hash(11))
"""


@pytest.mark.parametrize("omp_threads", ["1", None], ids=["one_thread", "default"])
def test_run_is_identical_in_a_fresh_process(omp_threads: str | None) -> None:
    """A run in a new process, with another thread count, is identical.

    Rules out hidden state carried in the process and any dependence on the
    environment (OMP_NUM_THREADS) or the number of threads.
    """
    env = dict(os.environ)
    # The folder of the gfo under test: src/, or site-packages if it is installed.
    package_parent = Path(gfo.__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS_DIR), str(package_parent), env.get("PYTHONPATH", "")]
    )
    env.pop("OMP_NUM_THREADS", None)
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = omp_threads
    completed = subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == record_hash(11)
