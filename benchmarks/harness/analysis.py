"""Statistics of saved runs: one ``SetupSummary`` per (group, problem, d, setup).

Speedups are ratios of median wall times per run, the reference setup's over
the setup's, both from the same benchmark invocation. Solution quality is
compared with a two-sided Mann-Whitney U test of the final errors against the
reference setup's (no assumption about their distribution). Only numbers, no
interpretation.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import mannwhitneyu

from harness.constants import MIN_SECONDS
from harness.registry import GROUPS, choose_reference
from harness.results import RunRecord


@dataclass(slots=True)
class SetupSummary:
    """All runs of one setup on one (problem, d).

    Attributes
    ----------
    group, problem, setup, library : str
        What ran.
    d, n, runs, successes : int
        Dimensions, particles, runs and successful runs.
    median_seconds, q1_seconds, q3_seconds : float
        Median and quartiles of the wall time per run.
    median_objective_seconds : float
        Median time inside the objective, NaN if not measured.
    median_error, best_error, worst_error : float
        Final error (best value - known minimum).
    reference : str
        The setup speedups and p-values are calculated against: the group's
        reference if it ran, else the first of the group's setups that ran.
    speedup : float
        The reference setup's median time over this setup's.
    error_p_value : float
        Mann-Whitney U p-value of the final errors against the reference
        setup's. NaN for the reference itself, or if every error is equal.
    budget_ok : bool
        Every run used exactly the budget.
    """

    group: str
    problem: str
    d: int
    n: int
    setup: str
    library: str
    runs: int
    successes: int
    median_seconds: float
    q1_seconds: float
    q3_seconds: float
    median_objective_seconds: float
    median_error: float
    best_error: float
    worst_error: float
    reference: str
    speedup: float
    error_p_value: float
    budget_ok: bool


def calc_geometric_mean(values: list[float]) -> float:
    """Calculate the geometric mean of positive ``values``."""
    return math.exp(float(np.mean(np.log(values))))


def summarize_records(records: list[RunRecord]) -> list[SetupSummary]:
    """Summarize every (group, problem, d, setup) in ``records``.

    Returns
    -------
    list of SetupSummary
        In the order of the group's setups, then problem and d as they appear.
    """
    runs_of: dict[tuple[str, str, int, str], list[RunRecord]] = {}
    for record in records:
        key = (record.group, record.problem, record.d, record.setup)
        runs_of.setdefault(key, []).append(record)

    summaries: list[SetupSummary] = []
    cases = dict.fromkeys((group, problem, d) for group, problem, d, _ in runs_of)
    for group, problem, d in cases:
        spec = GROUPS[group]
        setups_run: list[str] = []
        for key in runs_of:
            if key[:3] == (group, problem, d):
                setups_run.append(key[3])
        reference: str = choose_reference(group, tuple(setups_run))
        reference_runs = runs_of.get((group, problem, d, reference), [])
        reference_errors = np.array([run.error for run in reference_runs])
        reference_median = float(np.median([run.seconds for run in reference_runs]))
        for setup in spec.setups:
            mine = runs_of.get((group, problem, d, setup))
            if not mine:
                continue
            seconds = np.array([run.seconds for run in mine])
            errors = np.array([run.error for run in mine])
            q1, median, q3 = np.percentile(seconds, [25, 50, 75])
            p_value = math.nan
            has_spread: bool = np.ptp(np.concatenate([errors, reference_errors])) > 0
            if setup != reference and has_spread:
                p_value = float(mannwhitneyu(errors, reference_errors).pvalue)
            summaries.append(
                SetupSummary(
                    group=group,
                    problem=problem,
                    d=d,
                    n=mine[0].n,
                    setup=setup,
                    library=mine[0].library,
                    runs=len(mine),
                    successes=sum(run.success for run in mine),
                    median_seconds=float(median),
                    q1_seconds=float(q1),
                    q3_seconds=float(q3),
                    median_objective_seconds=float(
                        np.median([run.objective_seconds for run in mine])
                    ),
                    median_error=float(np.median(errors)),
                    best_error=float(errors.min()),
                    worst_error=float(errors.max()),
                    reference=reference,
                    speedup=reference_median / max(float(median), MIN_SECONDS),
                    error_p_value=p_value,
                    budget_ok=all(run.budget_ok for run in mine),
                )
            )
    return summaries
