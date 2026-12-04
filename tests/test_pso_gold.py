"""Gold regression tests: exact results that must never change by accident.

pso_regression_gold.json holds every evaluated point (SHA-256) and the loss
history of runs that use every algorithm setting, from the current engine.
Regenerate it with tests/gold/generate_regression_gold.py after a deliberate
change of results only, and say so in the commit.

The independent bit-for-bit check of the engine is test_pso_rng.py (a
pure-Python reference engine recreates runs from the seed). The original
specklemimic ground truth was retired with the old random number generator,
see tests/gold/archive/README.txt.

Exact comparison: valid for the same libm (the objectives use sin, cos,
exp, sqrt). The engine is built without fused multiply-add contraction, so
--native builds give the same results.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import gfo
from pso_testing import SwarmRecorder, calc_trajectory_hash

GOLD_DIR = Path(__file__).parent / "gold"
REGRESSION_CASES: list[dict] = json.loads(
    (GOLD_DIR / "pso_regression_gold.json").read_text()
)["cases"]


@pytest.mark.parametrize(
    "case", REGRESSION_CASES, ids=[case["label"] for case in REGRESSION_CASES]
)
def test_matches_the_regression_gold(case: dict) -> None:
    """Every evaluated point and loss value equals the stored regression gold.

    Covers every algorithm setting. Python mode cases compare a SHA-256 of the
    whole trajectory, C++ mode cases the results. Expected to fail after a
    deliberate change of results (e.g. a new RNG); regenerate it then.
    """
    if case["mode"] == "cpp":
        problem = getattr(gfo.cpp_problems, case["problem"])()
        result = gfo.pso(
            problem, case["lo"], case["hi"], d=case["d"], **case["settings"]
        )
    else:
        recorder = SwarmRecorder(
            gfo.problems.EXAMPLE_PROBLEMS[case["problem"]]().evaluate
        )
        result = gfo.pso(
            recorder.evaluate, case["lo"], case["hi"], d=case["d"], **case["settings"]
        )
        trajectory_hash = calc_trajectory_hash(
            recorder.stack_points(), recorder.stack_values()
        )
        assert trajectory_hash == case["trajectory_sha256"]

    assert result.best_val == case["best_val"]
    np.testing.assert_array_equal(result.best_pos, case["best_pos"])
    np.testing.assert_array_equal(result.loss_history, case["loss_history"])
