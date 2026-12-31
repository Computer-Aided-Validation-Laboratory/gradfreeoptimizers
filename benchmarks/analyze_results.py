"""Summarize benchmark folders: a CSV of every statistic, and an overview figure.

    python benchmarks/analyze_results.py results/cpp results/vectorized --output summary

Writes to the output folder:

- ``summary.csv``: one row per (group, problem, d, setup): median time and
  quartiles, speedup over the reference setup (the group's, else the first that ran),
  successes, final errors
  and the Mann-Whitney U p-value of the errors against the reference's.
- ``speedup_<group>.png``: per group, the geometric mean speedup over the
  problems against d, one line per setup.

and prints the geometric mean speedups. Only numbers, no interpretation.
"""

import argparse
import csv
import sys
from dataclasses import asdict, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from harness.analysis import SetupSummary, calc_geometric_mean, summarize_records
from harness.registry import GROUPS
from harness.results import RunRecord, load_records

PLOT_DPI = 200


def write_summary(path: Path, summaries: list[SetupSummary]) -> None:
    """Write every summary as one CSV row."""
    with path.open("w", newline="") as handle:
        names = [item.name for item in fields(SetupSummary)]
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(summary) for summary in summaries)


def plot_speedups(group: str, summaries: list[SetupSummary]) -> plt.Figure:
    """Plot the geometric mean speedup over the problems against d, per setup."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    dims = sorted({summary.d for summary in summaries})
    for setup in GROUPS[group].setups:
        points: list[tuple[int, float]] = []
        for d in dims:
            speedups = [s.speedup for s in summaries if (s.setup, s.d) == (setup, d)]
            if speedups:
                points.append((d, calc_geometric_mean(speedups)))
        if points:
            ax.plot(*zip(*points, strict=True), "-o", label=setup)
    references = sorted({summary.reference for summary in summaries})
    ax.axhline(1.0, color="0.5", linewidth=1)
    ax.set(xscale="log", yscale="log", xlabel="dimension d")
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.set_ylabel(f"speedup over {' / '.join(references)}")
    ax.set_title(f"Group {group}: geometric mean over the problems")
    ax.legend(fontsize=8, ncols=2)
    return fig


def main(argv: list[str] | None = None) -> int:
    """Summarize the folders given. Returns 1 if a run used a different budget."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", type=Path, nargs="+", help="Benchmark folders.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    records: list[RunRecord] = []
    for folder in args.folders:
        records.extend(load_records(folder))
    summaries: list[SetupSummary] = summarize_records(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write_summary(args.output / "summary.csv", summaries)

    for group in dict.fromkeys(summary.group for summary in summaries):
        mine = [summary for summary in summaries if summary.group == group]
        references = " / ".join(sorted({summary.reference for summary in mine}))
        print(f"\nGroup {group}: geometric mean speedup over {references}")
        for d in sorted({summary.d for summary in mine}):
            cells: list[str] = []
            for setup in GROUPS[group].setups:
                speedups = [s.speedup for s in mine if (s.setup, s.d) == (setup, d)]
                if speedups:
                    cells.append(f"{setup} x{calc_geometric_mean(speedups):.2f}")
            print(f"  d = {d:3d} | " + " | ".join(cells))
        fig = plot_speedups(group, mine)
        fig.savefig(args.output / f"speedup_{group}.png", dpi=PLOT_DPI)
        plt.close(fig)

    budgets_ok: bool = all(summary.budget_ok for summary in summaries)
    budget_text: str = "all equal" if budgets_ok else "MISMATCH"
    print(f"\n{len(records)} runs | budgets {budget_text}")
    print(f"Saved in {args.output.resolve()}")
    return 0 if budgets_ok else 1


if __name__ == "__main__":
    sys.exit(main())
