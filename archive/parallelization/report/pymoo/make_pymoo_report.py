"""Build pymoo_study.pdf: gfo with version C's workers against pymoo, next to the earlier study (version A).

    python report/pymoo/make_pymoo_report.py

Reads ../../results/step7_pymoo (today) and ../../../benchmark/results/d* (earlier study).
Writes figures/, tables/ and pymoo_study.pdf next to this file. pymoo_study.tex is written by hand.
"""

import csv
import json
import math
import shutil
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NEW = HERE.parent.parent / "results" / "step7_pymoo"
OLD = HERE.parent.parent.parent / "benchmark" / "results"
FIGURES, TABLES = HERE / "figures", HERE / "tables"
LIGHT = ("Sphere", "Ellipsoid", "Rosenbrock", "Rastrigin", "Ackley", "Griewank", "Schwefel")
HEAVY = "CurveFit"
DIMS = (2, 10, 30, 50)
GFO = ("gfo-py", "gfo-cpp", "gfo-py-par", "gfo-cpp-par", "gfo-py-workers", "gfo-py-workers-g1")
NAMES = {"pymoo": "pymoo", "pymoo-pool": "pymoo, hand-built pool", "gfo-py": "A, Python",
         "gfo-cpp": "A, C++ objective", "gfo-py-par": "A, Python, threads", "gfo-cpp-par": "A, C++, threads",
         "gfo-py-workers": "C, 8 workers", "gfo-py-workers-g1": "C, 8 workers, 1 group"}
COLOURS = {"gfo-py": "#00b894", "gfo-cpp": "#8a8a8a", "gfo-py-par": "#9cc6f5", "gfo-cpp-par": "#c0c0c0",
           "gfo-py-workers": "#257de0", "gfo-py-workers-g1": "#0d3f78", "pymoo-pool": "#f2a600", "pymoo": "#f47230"}

plt.rcParams.update({
    "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e8e8e8",
    "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 8.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "pdf.fonttype": 42,
})


def read_runs(paths) -> dict:
    """(problem, d, backend) -> list of (seed, seconds, best value, success)."""
    runs = defaultdict(list)
    for path in paths:
        with path.open(newline="") as handle:
            for r in csv.DictReader(handle):
                runs[r["problem"], int(r["d"]), r["backend"]].append(
                    (int(r["seed"]), float(r["seconds"]), float(r["best_val"]), r["success"] == "True"))
    return runs


def median_time(runs: dict, key: tuple) -> float:
    return st.median(t for _, t, _, _ in runs[key])


def geomean(values) -> float:
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values))


def number(v: float) -> str:
    return "--" if math.isnan(v) else f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


def table(name: str, columns: str, header: list[list[str]], rows: list[list[str]], caption: str) -> None:
    lines = [" & ".join(row) + " \\\\" for row in header] + ["\\midrule"]
    lines += [row[0] if len(row) == 1 else " & ".join(row) + " \\\\" for row in rows]
    (TABLES / f"{name}.tex").write_text(
        f"\\begin{{table}}[H]\n\\centering\\small\n\\caption{{{caption}}}\n\\begin{{tabular}}{{{columns}}}\n"
        "\\toprule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")


def main() -> None:
    for folder in (FIGURES, TABLES):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    new = read_runs(sorted(NEW.glob("*_runs.csv")))
    old = read_runs(sorted(OLD.glob("d*/runs.csv")))
    dims = [d for d in DIMS if all((p, d, "pymoo") in new for p in LIGHT)]
    heavy_dims = [d for d in DIMS if (HEAVY, d, "pymoo") in new]
    speed = lambda runs, p, d, b: median_time(runs, (p, d, "pymoo")) / median_time(runs, (p, d, b))

    # Speedup over pymoo, light problems.
    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    for b in GFO:
        values = [geomean(speed(new, p, d, b) for p in LIGHT) for d in dims]
        ax.plot(dims, values, "-o", color=COLOURS[b], label=NAMES[b])
    old_values = [geomean(speed(old, p, d, "gfo-py") for p in LIGHT) for d in dims if (LIGHT[0], d, "pymoo") in old]
    ax.plot(dims[: len(old_values)], old_values, ":", marker="^", color=COLOURS["gfo-py"], label="A, Python, earlier study")
    ax.set(yscale="log", xlabel="dimension d (particles: max(20, 10 d))", ylabel="speedup over pymoo",
           title="Seven light problems: geometric mean")
    ax.set_xticks(dims)
    ax.legend(ncols=2, loc="lower left")
    fig.savefig(FIGURES / "light_speedup.pdf")
    plt.close(fig)

    rows = []
    for d in dims:
        rows.append([str(d), str(max(20, 10 * d))] + [number(geomean(speed(new, p, d, b) for p in LIGHT)) for b in GFO]
                    + [number(geomean(speed(old, p, d, "gfo-py") for p in LIGHT)) if (LIGHT[0], d, "pymoo") in old else "--"])
    table("light_speedup", "rr" + "r" * (len(GFO) + 1),
          [["", "", "A,", "A,", "A, Python,", "A, C++,", "C,", "C, 8 workers,", "A, earlier"],
           ["$d$", "particles", "Python", "C++", "threads", "threads", "8 workers", "1 group", "study"]], rows,
          "Speedup over pymoo (how many times faster), geometric mean over the seven light problems. "
          "Median time of each, same session. Last column: A from the earlier study, against pymoo of that study.")

    rows = []
    for d in dims:
        for b in ("gfo-py-workers", "gfo-py-workers-g1"):
            ratios = [median_time(new, (p, d, "gfo-py")) / median_time(new, (p, d, b)) for p in LIGHT]
            rows.append([str(d), NAMES[b], number(geomean(ratios)), number(min(ratios)), number(max(ratios))])
    table("light_c_over_a", "rlrrr", [["$d$", "setup", "geometric mean", "lowest", "highest"]], rows,
          "Light problems: speedup of C over A (Python objective, one thread). Below 1: C is slower.")

    # The heavier problem.
    backends = ["pymoo", "pymoo-pool", "gfo-py", "gfo-py-par", "gfo-py-workers", "gfo-py-workers-g1"]
    rows = []
    for d in heavy_dims:
        rows.append([str(d), str(max(20, 10 * d))] + [number(median_time(new, (HEAVY, d, b))) for b in backends])
    table("heavy_times", "rr" + "r" * len(backends),
          [["", "", "", "pymoo,", "A,", "A, Python,", "C,", "C, 8 workers,"],
           ["$d$", "particles", "pymoo", "pool", "Python", "threads", "8 workers", "1 group"]], rows,
          "CurveFit: wall time per run in seconds, median of 5 runs. Pool: 8 processes, the same groups as C.")
    rows = []
    for d in heavy_dims:
        fastest = min(median_time(new, (HEAVY, d, "pymoo")), median_time(new, (HEAVY, d, "pymoo-pool")))
        for b in ("gfo-py", "gfo-py-workers", "gfo-py-workers-g1"):
            t = median_time(new, (HEAVY, d, b))
            rows.append([str(d), NAMES[b], number(median_time(new, (HEAVY, d, "pymoo")) / t),
                         number(median_time(new, (HEAVY, d, "pymoo-pool")) / t), f"\\textbf{{{number(fastest / t)}}}",
                         number(median_time(new, (HEAVY, d, "gfo-py")) / t)])
    table("heavy_speedup", "rlrrrr", [["$d$", "setup", "over pymoo", "over pymoo pool", "over faster pymoo", "over A"]],
          rows, "CurveFit: speedups (how many times faster), from the medians in Table~\\ref{tab:heavy-times}.")
    text = (TABLES / "heavy_times.tex").read_text(encoding="utf-8").replace("same groups as C.}", "same groups as C.\\label{tab:heavy-times}}")
    (TABLES / "heavy_times.tex").write_text(text, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    for b in backends:
        ax.plot(heavy_dims, [median_time(new, (HEAVY, d, b)) for d in heavy_dims], "-o", color=COLOURS[b], label=NAMES[b])
    ax.set(yscale="log", xlabel="dimension d (particles: max(20, 10 d))", ylabel="wall time per run (s)",
           title="CurveFit: d/2 exponentials fitted to 1000 data points")
    ax.set_xticks(heavy_dims)
    ax.legend(ncols=2, loc="upper left")
    fig.savefig(FIGURES / "heavy_times.pdf")
    plt.close(fig)

    # Same results: C against A, today against the earlier study.
    rows = []
    for d in dims:
        problems = LIGHT + ((HEAVY,) if d in heavy_dims else ())
        def same(a_runs, a, b_runs, b):
            pairs = [(x, y) for p in problems if (p, d, a) in a_runs and (p, d, b) in b_runs
                     for x, y in zip(sorted(a_runs[p, d, a]), sorted(b_runs[p, d, b]))]
            return f"{sum(x[2] == y[2] for x, y in pairs)} of {len(pairs)}" if pairs else "--"
        rows.append([str(d), same(new, "gfo-py", new, "gfo-py-workers"), same(new, "gfo-py", new, "gfo-py-workers-g1"),
                     same(new, "gfo-py", new, "gfo-py-par"), same(old, "gfo-py", new, "gfo-py"),
                     same(old, "gfo-cpp", new, "gfo-cpp"), same(old, "pymoo", new, "pymoo")])
    table("identical", "rrrrrrr",
          [["", "C against A", "C, 1 group", "A, threads", "A, today", "A, C++, today", "pymoo, today"],
           ["$d$", "today", "against A", "against A", "against earlier", "against earlier", "against earlier"]], rows,
          "Runs with exactly the same best value, same seeds. Earlier study: Windows, NumPy 2.5; today: Linux, NumPy 1.26.")

    rows = []
    for d in dims:
        problems = LIGHT + ((HEAVY,) if d in heavy_dims else ())
        count = lambda runs, b: sum(s for p in problems if (p, d, b) in runs for _, _, _, s in runs[p, d, b])
        total = lambda runs, b: sum(len(runs[p, d, b]) for p in problems if (p, d, b) in runs)
        rows.append([str(d)] + [f"{count(new, b)} of {total(new, b)}" for b in ("pymoo", "gfo-py", "gfo-py-workers")]
                    + [f"{count(old, b)} of {total(old, b)}" for b in ("pymoo", "gfo-py")])
    table("success", "rrrrrr", [["", "pymoo,", "A,", "C,", "pymoo,", "A,"],
                                ["$d$", "today", "today", "today", "earlier", "earlier"]], rows,
          "Successful runs: best value within $10^{-4}$ of the minimum. Today includes CurveFit, the earlier study does not.")

    rows = []
    for b in ("pymoo", "gfo-py", "gfo-cpp", "gfo-py-par", "gfo-cpp-par"):
        rows.append([NAMES[b]] + [number(geomean(median_time(new, (p, d, b)) / median_time(old, (p, d, b)) for p in LIGHT))
                                  if (LIGHT[0], d, b) in old else "--" for d in dims])
    table("sessions", "l" + "r" * len(dims), [["setup"] + [f"$d = {d}$" for d in dims]], rows,
          "Time today divided by time in the earlier study, geometric mean over the light problems. Above 1: slower "
          "today. Earlier: Windows on mains power. Today: Linux in WSL, mostly on battery.")

    # Power: logged on Windows once a minute (power.csv), matched to each (problem, d) by time.
    from datetime import datetime, timedelta
    samples = []
    if (NEW / "power.csv").exists():
        with (NEW / "power.csv").open(newline="") as handle:
            samples = [(datetime.fromisoformat(r["time"]), r["on_mains"] == "True", int(r["battery_percent"] or 0))
                       for r in csv.DictReader(handle)]
    counts = {"battery": 0, "mains": 0, "both": 0, "not logged": 0}
    for path in NEW.glob("*_d*.json"):
        end = datetime.fromtimestamp(path.stat().st_mtime)
        begin = end - timedelta(seconds=json.loads(path.read_text())["seconds"])
        states = {mains for time, mains, _ in samples if begin <= time <= end}
        counts["not logged" if not states else "both" if len(states) == 2 else "mains" if True in states else "battery"] += 1
    rows = [[state, str(count)] for state, count in counts.items()]
    if samples:
        rows.append(["\\midrule"])
        rows.append(["charge at first and last sample", f"{samples[0][2]}\\,\\% and {samples[-1][2]}\\,\\%"])
    table("power", "lr", [["power during the (problem, $d$)", "count"]], rows,
          "Power state while each (problem, $d$) ran, logged once a minute on Windows. Not logged: before the logging "
          "started; the laptop was then on battery.")

    for _ in range(2):
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "pymoo_study.tex"], cwd=HERE,
                             capture_output=True, text=True, errors="replace")
        if run.returncode:
            raise RuntimeError(run.stdout[-2500:])
    print("\n".join(line for line in run.stdout.splitlines() if "Overfull" in line or "undefined" in line) or "no LaTeX warnings")
    for suffix in (".aux", ".log", ".out"):
        (HERE / f"pymoo_study{suffix}").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
