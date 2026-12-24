"""One row per run (``RunRecord``), and the files of a benchmark.

A benchmark folder holds, for every finished (problem, d) of a group:

- ``<group>__<problem>__d<d>_runs.csv``: one ``RunRecord`` per run and setup.
- ``<group>__<problem>__d<d>_convergence.npz``: per setup, the error of the
  best value after every iteration, shape (runs, iterations). Setups whose
  library does not report it are missing.
- ``<group>__<problem>__d<d>.json``: when it ran, how long, and the power
  state (mains or battery) before and after. Written last: a (problem, d)
  without it is unfinished and runs again.

and ``session_<time>.json`` for every invocation: settings and environment.
"""

import csv
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

CASE_INFO_SUFFIX = ".json"
RUNS_SUFFIX = "_runs.csv"
CONVERGENCE_SUFFIX = "_convergence.npz"
# How RunRecord's fields are read back from the CSV (the rest are text).
INT_FIELDS = (
    "d",
    "n",
    "run",
    "seed",
    "evaluations",
    "objective_points",
    "expected_evaluations",
)
FLOAT_FIELDS = ("best_val", "error", "seconds", "objective_seconds")
BOOL_FIELDS = ("shifted", "success", "budget_ok")


@dataclass(slots=True)
class RunRecord:
    """One run of one setup on one (problem, d).

    Attributes
    ----------
    group, problem, setup, library : str
        What ran.
    d, n, run, seed : int
        Dimensions, particles, run number and seed.
    shifted : bool
        Whether the problem was shifted.
    best_val, error : float
        Best value found, and its distance to the known minimum.
    success : bool
        error < the success tolerance.
    seconds : float
        Wall time of the run, measured around the library's work only.
    objective_seconds : float
        Time inside the objective, NaN if not measured.
    evaluations : int
        Evaluations as reported by the library.
    objective_points : int
        Points the objective counted, -1 where they cannot be seen.
    expected_evaluations : int
        The budget, n * iterations.
    budget_ok : bool
        Both counts equal the budget (a -1 count is not checked).
    """

    group: str
    problem: str
    d: int
    n: int
    shifted: bool
    run: int
    seed: int
    setup: str
    library: str
    best_val: float
    error: float
    success: bool
    seconds: float
    objective_seconds: float
    evaluations: int
    objective_points: int
    expected_evaluations: int
    budget_ok: bool


def make_case_stem(group: str, problem: str, d: int) -> str:
    """Make the common start of a (problem, d)'s file names."""
    return f"{group}__{problem}__d{d}"


def save_case(
    folder: Path,
    stem: str,
    records: list[RunRecord],
    convergence: dict[str, np.ndarray],
    case_info: dict[str, object],
) -> None:
    """Save one finished (problem, d): runs, convergence, then the info file.

    The info file is written last, so a (problem, d) cut short by a crash or
    a dead battery has none and runs again on the next invocation.
    """
    with (folder / f"{stem}{RUNS_SUFFIX}").open("w", newline="") as handle:
        names: list[str] = [item.name for item in fields(RunRecord)]
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
    np.savez_compressed(folder / f"{stem}{CONVERGENCE_SUFFIX}", **convergence)
    (folder / f"{stem}{CASE_INFO_SUFFIX}").write_text(json.dumps(case_info, indent=2))


def check_case_saved(folder: Path, stem: str) -> bool:
    """Check whether a (problem, d) has finished in an earlier invocation."""
    return (folder / f"{stem}{CASE_INFO_SUFFIX}").exists()


def load_records(folder: Path) -> list[RunRecord]:
    """Load every run of every finished (problem, d) in ``folder``."""
    records: list[RunRecord] = []
    for info_path in sorted(folder.glob(f"*__*__d*{CASE_INFO_SUFFIX}")):
        stem: str = info_path.name.removesuffix(CASE_INFO_SUFFIX)
        with (folder / f"{stem}{RUNS_SUFFIX}").open(newline="") as handle:
            for row in csv.DictReader(handle):
                values: dict[str, object] = dict(row)
                for name in INT_FIELDS:
                    values[name] = int(row[name])
                for name in FLOAT_FIELDS:
                    values[name] = float(row[name])
                for name in BOOL_FIELDS:
                    values[name] = row[name] == "True"
                records.append(RunRecord(**values))
    return records
