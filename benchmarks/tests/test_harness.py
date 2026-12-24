"""Checks of the benchmark harness itself.

Every setup must use exactly the budget, serial and parallel setups of the
same library must find exactly the same results, the versions of every problem
must agree, and saved results must read back unchanged. Setups of a library
that is not installed are skipped.

    python -m pytest benchmarks/tests
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from harness.execution import run_case
from harness.problems import CURVE_FIT, CurveFit, check_problem_versions, make_case
from harness.registry import GROUPS, find_library, load_setups
from harness.results import (
    check_case_saved,
    load_records,
    make_case_stem,
    save_case,
)
from harness.settings import BenchmarkSettings

ITERATIONS = 12
RUNS = 2
CORES = 4  # The nested setups need a multiple of 4.
# Setups that must give exactly the same runs: (serial, parallel versions).
SAME_RESULTS = (
    ("gfo-cpp", "gfo-cpp-threads"),
    (
        "gfo-py",
        "gfo-py-threads",
        "gfo-py-workers",
        "gfo-py-workers-g1",
        "gfo-py-nested-t2",
        "gfo-py-nested-t4",
    ),
    ("gfo-point", "gfo-point-workers"),
    ("pymoo", "pymoo-pool"),
    ("pymoo-point", "pymoo-point-pool"),
    ("pygmo-gen", "pygmo-gen-threads"),
    ("pygmo-gen-batch", "pygmo-gen-pool"),
    ("pygmo-point", "pygmo-point-pool"),
)


def skip_missing_libraries(names: tuple[str, ...]) -> None:
    """Skip the test if a library of the setups is not installed."""
    for name in names:
        library: str = find_library(name)
        if importlib.util.find_spec(library) is None:
            pytest.skip(f"{library} is not installed")


def find_group(setup: str) -> str:
    """Find the group a setup belongs to."""
    return next(name for name, group in GROUPS.items() if setup in group.setups)


def run_setups(names: tuple[str, ...], problem: str, d: int) -> dict[str, list]:
    """Run setups ``names`` on one problem, return their records by setup."""
    group: str = find_group(names[0])
    settings = BenchmarkSettings(
        group=group, setups=names, problems=(problem,), dims=(d,),
        iterations=ITERATIONS, runs=RUNS, cores=CORES,
    )
    case = make_case(problem, d, shifted=GROUPS[group].shifted)
    result = run_case(case, load_setups(names), settings, runs=RUNS, verbose=False)
    by_setup: dict[str, list] = {}
    for record in result.records:
        by_setup.setdefault(record.setup, []).append(record)
    return by_setup


@pytest.mark.parametrize(
    "setup", [name for group in GROUPS.values() for name in group.setups]
)
def test_every_setup_uses_exactly_the_budget(setup: str) -> None:
    """The library's count and the points the objective saw equal n * iterations."""
    skip_missing_libraries((setup,))
    problem: str = GROUPS[find_group(setup)].problems[0]
    records = run_setups((setup,), problem, d=2)[setup]

    assert len(records) == RUNS
    for record in records:
        assert record.budget_ok
        assert record.evaluations == record.expected_evaluations
        assert record.objective_points in (-1, record.expected_evaluations)
        assert np.isfinite(record.best_val)


@pytest.mark.parametrize("names", SAME_RESULTS, ids=lambda names: names[0])
def test_parallel_setups_find_the_same_results(names: tuple[str, ...]) -> None:
    """Serial and parallel setups of one library visit the same points."""
    skip_missing_libraries(names)
    problem: str = GROUPS[find_group(names[0])].problems[1]
    by_setup = run_setups(names, problem, d=4)

    expected = [record.best_val for record in by_setup[names[0]]]
    for name in names[1:]:
        assert [record.best_val for record in by_setup[name]] == expected


@pytest.mark.parametrize("group", list(GROUPS))
def test_problem_versions_agree(group: str) -> None:
    """Python, gfo's C++ and (unshifted) pygmo's versions agree on random points."""
    if group == "cpp":
        skip_missing_libraries(("pygmo-gen",))
    spec = GROUPS[group]
    assert check_problem_versions(spec.problems, shifted=spec.shifted)


def test_curve_fit_minimum() -> None:
    """CurveFit is 0 at the parameters the data came from, positive elsewhere."""
    problem = CurveFit()
    x_opt = problem.calc_x_opt(6)[np.newaxis, :]
    others = x_opt + np.random.default_rng(0).normal(0.0, 0.1, (20, 6))

    assert problem.evaluate(x_opt)[0] == 0.0
    assert np.all(problem.evaluate(others) > 0.0)
    with pytest.raises(ValueError):
        problem.calc_x_opt(5)


def test_saved_results_read_back(tmp_path: Path) -> None:
    """A saved (problem, d) reads back unchanged and counts as finished."""
    records = run_setups(("gfo-py", "gfo-py-workers"), CURVE_FIT, d=2)
    rows = [record for setup_records in records.values() for record in setup_records]
    stem: str = make_case_stem("vectorized", CURVE_FIT, 2)

    assert not check_case_saved(tmp_path, stem)
    save_case(tmp_path, stem, rows, {}, {"seconds": 1.0})
    assert check_case_saved(tmp_path, stem)
    # NaN (unmeasured objective time) never equals itself: compare as text.
    assert [repr(record) for record in load_records(tmp_path)] == [
        repr(record) for record in rows
    ]


def test_unknown_setup_raises() -> None:
    with pytest.raises(ValueError):
        load_setups(("gfo-unknown",))
