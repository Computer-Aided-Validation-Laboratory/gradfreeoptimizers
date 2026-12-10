"""Turn benchmark_pymoo.py result folders into figures, LaTeX tables and stats.

Reads every result folder given (runs.csv, convergence.npz, config.json, one
folder per benchmark invocation, e.g. one per dimension) and writes to the
output folder:

- figures/: per problem (convergence, run time, final error, one panel per
  dimension) and overall (speedup against pymoo, parallel against serial,
  time per evaluation, success rates).
- tables/: LaTeX tables (booktabs), ready for \\input in a write-up.
- stats.json: every number in the tables.

Speedups are ratios of median wall times per run (pymoo / backend). Only
results are written, no interpretation.

Usage
-----
    python scripts/analyze_benchmark.py benchmark/results/d2 benchmark/results/d10
        --output benchmark/study
"""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

REFERENCE = "pymoo"
BACKEND_ORDER = ("pymoo", "gfo-py", "gfo-cpp", "gfo-py-par", "gfo-cpp-par")
GFO_BACKENDS = BACKEND_ORDER[1:]
# Serial and parallel runs of the same objective are bit-identical, so the
# serial backends stand for the solution quality of both. gfo-py and gfo-cpp
# evaluate different implementations of the objective (numpy and C++, equal to
# about 1e-12), so their trajectories may differ.
QUALITY_BACKENDS = ("pymoo", "gfo-py", "gfo-cpp")
SERIAL_PARALLEL_PAIRS = (("gfo-py", "gfo-py-par"), ("gfo-cpp", "gfo-cpp-par"))
COLOURS = {
    "pymoo": "#d62728",
    "gfo-py": "#1f77b4",
    "gfo-cpp": "#2ca02c",
    "gfo-py-par": "#9467bd",
    "gfo-cpp-par": "#ff7f0e",
}
# Floor for errors on log axes (runs that hit the minimum exactly).
ERROR_FLOOR = 1e-16
PLOT_DPI = 200
SIGNIFICANCE = 0.05


@dataclass(slots=True)
class Run:
    """One row of runs.csv."""

    problem: str
    d: int
    n: int
    run: int
    backend: str
    error: float
    success: bool
    seconds: float
    objective_seconds: float
    evaluations: int
    budget_ok: bool


def load_runs(folders: list[Path]) -> list[Run]:
    """Read runs.csv of every folder."""
    runs: list[Run] = []
    for folder in folders:
        with (folder / "runs.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                runs.append(
                    Run(
                        problem=row["problem"],
                        d=int(row["d"]),
                        n=int(row["n"]),
                        run=int(row["run"]),
                        backend=row["backend"],
                        error=float(row["error"]),
                        success=row["success"] == "True",
                        seconds=float(row["seconds"]),
                        objective_seconds=float(row["objective_seconds"]),
                        evaluations=int(row["evaluations"]),
                        budget_ok=row["budget_ok"] == "True",
                    )
                )
    return runs


def load_convergence(folders: list[Path]) -> dict[str, np.ndarray]:
    """Merge convergence.npz of every folder: "problem|d|backend" -> (runs, it)."""
    curves: dict[str, np.ndarray] = {}
    for folder in folders:
        with np.load(folder / "convergence.npz") as data:
            for key in data.files:
                curves[key] = data[key]
    return curves


def select(runs: list[Run], problem: str, d: int, backend: str) -> list[Run]:
    """The runs of one (problem, d, backend)."""
    return [
        r for r in runs if r.problem == problem and r.d == d and r.backend == backend
    ]


def calc_geometric_mean(values: list[float]) -> float:
    """Geometric mean of positive values."""
    return math.exp(float(np.mean(np.log(values))))


def calc_quartiles(values: np.ndarray) -> tuple[float, float, float]:
    """25th, 50th and 75th percentile."""
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return float(q1), float(median), float(q3)


def format_seconds(value: float) -> str:
    """Seconds with three significant digits, LaTeX safe."""
    return f"{value:.3g}"


def format_error(value: float) -> str:
    """An error in LaTeX scientific notation."""
    if value <= 0.0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def write_table(
    path: Path,
    caption: str,
    label: str,
    header: list[str],
    rows: list[list[str]],
    align: str,
    *,
    fit_width: bool = False,
    rule_rows: tuple[int, ...] | None = None,
) -> None:
    """Write a booktabs table, a midrule before every row starting a new block.

    fit_width scales the table down to the text width (wide tables).
    rule_rows, if given, lists the only row indices preceded by a midrule.
    """
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
    ]
    if fit_width:
        lines.append("\\resizebox{\\linewidth}{!}{%")
    lines += [
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    previous_block = None
    for index, row in enumerate(rows):
        block = row[0]
        if rule_rows is not None:
            if index in rule_rows:
                lines.append("\\midrule")
        elif previous_block is not None and block != previous_block and block != "":
            lines.append("\\midrule")
        if block != "":
            previous_block = block
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if fit_width:
        lines.append("}")
    lines += ["\\end{table}", ""]
    path.write_text("\n".join(lines))


def main() -> int:
    """Analyze the given result folders."""
    parser = argparse.ArgumentParser(description="Analyze benchmark results.")
    parser.add_argument("folders", nargs="+", type=Path, help="Result folders.")
    parser.add_argument("--output", type=Path, required=True, help="Output folder.")
    parser.add_argument(
        "--label-prefix",
        default="",
        help="Prefix of the LaTeX table labels (several studies in one document).",
    )
    args = parser.parse_args()
    prefix: str = args.label_prefix

    runs = load_runs(args.folders)
    curves = load_convergence(args.folders)
    configs = [json.loads((f / "config.json").read_text()) for f in args.folders]
    # The setup table and the tables' meaning assume one set of settings: never
    # mix folders that differ (e.g. a reduced-budget preview and a full study).
    compared = ("iterations", "tol", "inertia", "acceleration1", "acceleration2",
                "max_velocity_rate", "mode", "seed_base", "pymoo_lhs", "threads")
    for folder, config in zip(args.folders[1:], configs[1:]):
        for key in compared:
            if config["config"][key] != configs[0]["config"][key]:
                raise ValueError(
                    f"{folder} has {key} = {config['config'][key]!r}, "
                    f"{args.folders[0]} has {configs[0]['config'][key]!r}: "
                    "analyze folders with different settings separately"
                )
    problems = list(dict.fromkeys(r.problem for r in runs))
    dims = sorted({r.d for r in runs})
    backends = [b for b in BACKEND_ORDER if any(r.backend == b for r in runs)]
    swarm = {r.d: r.n for r in runs}
    n_runs = max(r.run for r in runs) + 1

    figures_dir = args.output / "figures"
    tables_dir = args.output / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # ---- statistics per (problem, d, backend) ----
    stats: dict[str, dict] = {}
    for problem in problems:
        for d in dims:
            for backend in backends:
                chosen = select(runs, problem, d, backend)
                if not chosen:
                    continue
                seconds = np.array([r.seconds for r in chosen])
                errors = np.array([r.error for r in chosen])
                objective = np.array([r.objective_seconds for r in chosen])
                q1, median, q3 = calc_quartiles(seconds)
                e1, emed, e3 = calc_quartiles(errors)
                stats[f"{problem}|{d}|{backend}"] = {
                    "runs": len(chosen),
                    "n": chosen[0].n,
                    "time_q1": q1,
                    "time_median": median,
                    "time_q3": q3,
                    "time_min": float(seconds.min()),
                    "time_max": float(seconds.max()),
                    "overhead_median": float(np.median(seconds - objective))
                    if not np.isnan(objective).any() else math.nan,
                    "us_per_evaluation": 1e6 * median / chosen[0].evaluations,
                    "error_q1": e1,
                    "error_median": emed,
                    "error_q3": e3,
                    "error_best": float(errors.min()),
                    "error_worst": float(errors.max()),
                    "successes": int(sum(r.success for r in chosen)),
                    "budget_ok": all(r.budget_ok for r in chosen),
                }

    def get(problem: str, d: int, backend: str) -> dict | None:
        return stats.get(f"{problem}|{d}|{backend}")

    def calc_time_ratio(problem: str, d: int, slower: str, faster: str) -> float:
        # Median wall time of one backend over another's.
        return get(problem, d, slower)["time_median"] / get(problem, d, faster)[
            "time_median"
        ]

    speedups: dict[str, float] = {}
    for key, value in stats.items():
        problem, d_text, backend = key.split("|")
        reference = get(problem, int(d_text), REFERENCE)
        if reference is not None and backend != REFERENCE:
            speedups[key] = reference["time_median"] / value["time_median"]

    # Mann-Whitney U on the final errors, pymoo against gfo (two-sided).
    error_tests: dict[str, float] = {}
    for problem in problems:
        for d in dims:
            a = [r.error for r in select(runs, problem, d, REFERENCE)]
            for backend in QUALITY_BACKENDS[1:]:
                b = [r.error for r in select(runs, problem, d, backend)]
                if not a or not b:
                    continue
                # Mann-Whitney U is undefined when every value is the same.
                if len(set(a + b)) == 1:
                    p_value = 1.0
                else:
                    p_value = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
                error_tests[f"{problem}|{d}|{backend}"] = p_value

    # Serial and parallel runs of the same objective: bit-identical final values?
    identical: dict[str, bool] = {}
    for problem in problems:
        for d in dims:
            for serial, parallel in SERIAL_PARALLEL_PAIRS:
                first = [r.error for r in select(runs, problem, d, serial)]
                second = [r.error for r in select(runs, problem, d, parallel)]
                if first and second:
                    identical[f"{problem}|{d}|{serial}"] = first == second

    # ---- per problem figures ----
    for problem in problems:
        fig, axes = plt.subplots(1, len(dims), figsize=(4.2 * len(dims), 3.6),
                                 squeeze=False, layout="constrained")
        for col, d in enumerate(dims):
            ax = axes[0, col]
            for backend in QUALITY_BACKENDS:
                key = f"{problem}|{d}|{backend}"
                if key not in curves:
                    continue
                data = np.maximum(curves[key], ERROR_FLOOR)
                iterations = np.arange(1, data.shape[1] + 1)
                label = backend
                if backend != REFERENCE:
                    label = f"{backend} (= {backend}-par)"
                for curve in data:
                    ax.plot(iterations, curve, color=COLOURS[backend], alpha=0.15,
                            linewidth=0.6)
                q1, median, q3 = np.percentile(data, [25, 50, 75], axis=0)
                ax.plot(iterations, median, color=COLOURS[backend], linewidth=1.6,
                        label=f"{label} (median)")
                ax.fill_between(iterations, q1, q3, color=COLOURS[backend], alpha=0.25)
            ax.set_yscale("log")
            ax.set_xlabel("Iteration")
            ax.set_title(f"d = {d}, n = {swarm[d]}")
            ax.grid(linestyle=":", alpha=0.6)
            if col == 0:
                ax.set_ylabel(r"Best error $f - f^*$")
                ax.legend(fontsize=7)
        fig.suptitle(f"{problem}: convergence ({n_runs} runs, IQR shaded)")
        fig.savefig(figures_dir / f"convergence_{problem}.png", dpi=PLOT_DPI)
        plt.close(fig)

        for kind in ("time", "error"):
            fig, axes = plt.subplots(1, len(dims), figsize=(4.2 * len(dims), 3.6),
                                     squeeze=False, layout="constrained")
            for col, d in enumerate(dims):
                ax = axes[0, col]
                shown = backends if kind == "time" else list(QUALITY_BACKENDS)
                data = []
                for backend in shown:
                    chosen = select(runs, problem, d, backend)
                    values = [r.seconds if kind == "time" else max(r.error, ERROR_FLOOR)
                              for r in chosen]
                    data.append(values)
                boxes = ax.boxplot(data, patch_artist=True, widths=0.6)
                for patch, backend in zip(boxes["boxes"], shown):
                    patch.set_facecolor(COLOURS[backend])
                    patch.set_alpha(0.6)
                ax.set_xticks(range(1, len(shown) + 1), shown, rotation=30, fontsize=7)
                ax.set_yscale("log")
                ax.set_title(f"d = {d}, n = {swarm[d]}")
                ax.grid(axis="y", linestyle=":", alpha=0.6)
                if col == 0:
                    ax.set_ylabel("Wall time per run (s)" if kind == "time"
                                  else r"Final error $f - f^*$")
            title = "wall time per run" if kind == "time" else "final error"
            fig.suptitle(f"{problem}: {title} ({n_runs} runs)")
            fig.savefig(figures_dir / f"{kind}_{problem}.png", dpi=PLOT_DPI)
            plt.close(fig)

    # ---- overall figures ----
    contenders = [b for b in backends if b != REFERENCE]
    fig, axes = plt.subplots(1, len(contenders), figsize=(4.0 * len(contenders), 3.8),
                             squeeze=False, layout="constrained", sharey=True)
    for col, backend in enumerate(contenders):
        ax = axes[0, col]
        for problem in problems:
            values = [speedups.get(f"{problem}|{d}|{backend}", math.nan) for d in dims]
            ax.plot(dims, values, marker="o", linewidth=1, markersize=3, label=problem)
        geo = [
            calc_geometric_mean([speedups[f"{p}|{d}|{backend}"] for p in problems])
            for d in dims
        ]
        ax.plot(dims, geo, color="black", linewidth=2.2, label="geometric mean")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(dims, [str(d) for d in dims])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Dimension d")
        ax.set_title(backend)
        ax.grid(linestyle=":", alpha=0.6)
    axes[0, 0].set_ylabel("Speedup vs pymoo (median wall time)")
    axes[0, -1].legend(fontsize=6)
    fig.savefig(figures_dir / "speedup_vs_dimension.png", dpi=PLOT_DPI)
    plt.close(fig)

    for backend in contenders:
        matrix = np.array([[speedups.get(f"{p}|{d}|{backend}", math.nan) for d in dims]
                           for p in problems])
        size = (1.3 * len(dims) + 2.5, 0.45 * len(problems) + 1.5)
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        logs = np.log10(matrix)
        image = ax.imshow(logs, cmap="viridis", aspect="auto")
        middle = float(np.nanmin(logs) + np.nanmax(logs)) / 2.0
        for i in range(len(problems)):
            for j in range(len(dims)):
                colour = "black" if logs[i, j] > middle else "white"
                ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center",
                        color=colour, fontsize=8)
        ax.set_xticks(range(len(dims)), [f"d={d}" for d in dims])
        ax.set_yticks(range(len(problems)), problems)
        fig.colorbar(image, ax=ax, label=r"$\log_{10}$ speedup vs pymoo")
        ax.set_title(f"{backend}: speedup vs pymoo")
        fig.savefig(figures_dir / f"speedup_heatmap_{backend}.png", dpi=PLOT_DPI)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for serial, parallel in SERIAL_PARALLEL_PAIRS:
        if serial not in backends or parallel not in backends:
            continue
        for problem in problems:
            ratios = [calc_time_ratio(problem, d, serial, parallel) for d in dims]
            ax.plot(dims, ratios, color=COLOURS[parallel], alpha=0.35, linewidth=0.8)
        geo = [
            calc_geometric_mean(
                [calc_time_ratio(p, d, serial, parallel) for p in problems]
            )
            for d in dims
        ]
        ax.plot(dims, geo, color=COLOURS[parallel], linewidth=2.2, marker="o",
                label=f"{serial} / {parallel} (geometric mean)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Dimension d")
    ax.set_ylabel("Serial time / parallel time")
    ax.set_title("CPU parallel backend against serial (thin lines: problems)")
    ax.grid(linestyle=":", alpha=0.6)
    ax.legend(fontsize=7)
    fig.savefig(figures_dir / "parallel_vs_serial.png", dpi=PLOT_DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for backend in backends:
        values = [np.median([get(p, d, backend)["us_per_evaluation"] for p in problems])
                  for d in dims]
        ax.plot([swarm[d] for d in dims], values, marker="o", color=COLOURS[backend],
                label=backend)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([swarm[d] for d in dims], [str(swarm[d]) for d in dims])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Swarm size n (= max(20, 10 d))")
    ax.set_ylabel(r"Wall time per evaluation ($\mu$s, median over problems)")
    ax.set_title("Cost per objective evaluation")
    ax.grid(linestyle=":", alpha=0.6)
    ax.legend(fontsize=7)
    fig.savefig(figures_dir / "time_per_evaluation.png", dpi=PLOT_DPI)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(dims), figsize=(3.6 * len(dims), 3.6),
                             squeeze=False, layout="constrained", sharey=True)
    positions = np.arange(len(problems))
    for col, d in enumerate(dims):
        ax = axes[0, col]
        for k, backend in enumerate(QUALITY_BACKENDS):
            values = [get(p, d, backend)["successes"] for p in problems]
            ax.bar(positions + (k - 1) * 0.27, values, 0.27, color=COLOURS[backend],
                   label=backend)
        ax.set_xticks(positions, problems, rotation=45, fontsize=7)
        ax.set_ylim(0, n_runs)
        ax.set_yticks(range(0, n_runs + 1, max(1, n_runs // 5)))
        ax.set_title(f"d = {d}")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
    axes[0, 0].set_ylabel(f"Successful runs (of {n_runs})")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(figures_dir / "success_rates.png", dpi=PLOT_DPI)
    plt.close(fig)

    # ---- tables ----
    header_time = ["Problem", "$d$", "$n$"] + [b for b in backends]
    rows = []
    for problem in problems:
        for k, d in enumerate(dims):
            row = [problem if k == 0 else "", str(d), str(swarm[d])]
            for backend in backends:
                s = get(problem, d, backend)
                quartiles = f"{format_seconds(s['time_q1'])}, " + format_seconds(
                    s["time_q3"]
                )
                row.append(f"{format_seconds(s['time_median'])} [{quartiles}]")
            rows.append(row)
    write_table(tables_dir / "wall_time.tex",
                "Wall time per run in seconds, median [IQR].",
                f"tab:{prefix}wall_time", header_time, rows,
                "llr" + "r" * len(backends),
                fit_width=True)

    header_speed = ["Problem", "$d$"] + contenders
    rows = []
    for problem in problems:
        for k, d in enumerate(dims):
            row = [problem if k == 0 else "", str(d)]
            row += [f"{speedups[f'{problem}|{d}|{b}']:.1f}" for b in contenders]
            rows.append(row)
    for k, d in enumerate(dims):
        row = ["Geometric mean" if k == 0 else "", str(d)]
        for b in contenders:
            mean = calc_geometric_mean([speedups[f"{p}|{d}|{b}"] for p in problems])
            row.append(f"{mean:.1f}")
        rows.append(row)
    write_table(tables_dir / "speedup.tex",
                "Speedup against pymoo: median pymoo wall time / median backend "
                "wall time.",
                f"tab:{prefix}speedup", header_speed, rows,
                "ll" + "r" * len(contenders))

    rows = []
    for problem in problems:
        for k, d in enumerate(dims):
            ref = get(problem, d, REFERENCE)
            gpy = get(problem, d, "gfo-py")
            row = [problem if k == 0 else "", str(d),
                   format_seconds(ref["overhead_median"]),
                   format_seconds(gpy["overhead_median"]),
                   f"{ref['overhead_median'] / gpy['overhead_median']:.1f}"]
            rows.append(row)
    write_table(tables_dir / "overhead.tex",
                "Wall time per run outside the Python objective in seconds (median), "
                "pymoo and gfo-py evaluating the same objective.",
                f"tab:{prefix}overhead",
                ["Problem", "$d$", "pymoo (s)", "gfo-py (s)", "Ratio"],
                rows, "llrrr")

    rows = []
    for problem in problems:
        for k, d in enumerate(dims):
            row = [problem if k == 0 else "", str(d)]
            row += [f"{get(problem, d, b)['successes']}/{get(problem, d, b)['runs']}"
                    for b in QUALITY_BACKENDS]
            row += [format_error(get(problem, d, b)["error_median"])
                    for b in QUALITY_BACKENDS]
            for backend in QUALITY_BACKENDS[1:]:
                p_value = error_tests[f"{problem}|{d}|{backend}"]
                row.append("$<0.001$" if p_value < 0.001 else f"{p_value:.3f}")
            rows.append(row)
    write_table(tables_dir / "accuracy.tex",
                "Final error $f - f^*$: successful runs (error below the tolerance), "
                "median error, and two-sided Mann-Whitney U $p$-values comparing the "
                "error distribution of each gfo backend with pymoo. The parallel "
                "backends are bit-identical to their serial counterparts. Errors of "
                "order $10^{-16}$ to $10^{-15}$ are at double precision resolution.",
                f"tab:{prefix}accuracy",
                ["Problem", "$d$", "succ. pymoo", "succ. gfo-py", "succ. gfo-cpp",
                 "median pymoo", "median gfo-py", "median gfo-cpp",
                 "$p$ gfo-py", "$p$ gfo-cpp"], rows, "ll" + "r" * 8, fit_width=True)

    header_par = ["Problem"] + [f"$d={d}$" for d in dims]
    for serial, parallel in SERIAL_PARALLEL_PAIRS:
        if serial not in backends or parallel not in backends:
            continue
        rows = []
        for problem in problems:
            rows.append(
                [problem]
                + [f"{calc_time_ratio(problem, d, serial, parallel):.2f}" for d in dims]
            )
        means = [
            calc_geometric_mean(
                [calc_time_ratio(p, d, serial, parallel) for p in problems]
            )
            for d in dims
        ]
        rows.append(["Geometric mean"] + [f"{mean:.2f}" for mean in means])
        write_table(tables_dir / f"parallel_{serial}.tex",
                    f"Median wall time of {serial} / median wall time of {parallel} "
                    f"(values above 1: parallel faster).",
                    f"tab:{prefix}parallel_{serial}", header_par, rows,
                    "l" + "r" * len(dims),
                    rule_rows=(len(rows) - 1,))

    rows = []
    for d in dims:
        row = [str(d), str(swarm[d])]
        for backend in backends:
            per_evaluation = [get(p, d, backend)["us_per_evaluation"] for p in problems]
            row.append(f"{np.median(per_evaluation):.3g}")
        rows.append(row)
    write_table(tables_dir / "per_evaluation.tex",
                "Wall time per objective evaluation in microseconds (median over "
                "problems of the median run).",
                f"tab:{prefix}per_evaluation", ["$d$", "$n$"] + backends, rows,
                "rr" + "r" * len(backends), rule_rows=())

    config = configs[0]["config"]
    environment = configs[0]["environment"]
    setup_rows = [
        ["Problems", ", ".join(problems)],
        ["Dimensions $d$", ", ".join(str(d) for d in dims)],
        ["Swarm size $n$",
         "$\\max(20, 10d)$: " + ", ".join(str(swarm[d]) for d in dims)],
        ["Iterations", str(config["iterations"])],
        ["Runs per case", f"{n_runs} (seeds {config['seed_base']} to "
         f"{config['seed_base'] + n_runs - 1}, the same for every backend)"],
        ["Success tolerance", f"$f - f^* < {config['tol']}$"],
        ["Inertia, accelerations", f"{config['inertia']}, {config['acceleration1']}, "
                                   f"{config['acceleration2']}"],
        ["Velocity clamp", f"{config['max_velocity_rate']} of the domain width"],
        ["Objective calls", f"{config['mode']} (whole swarm per call)"],
        ["pymoo", f"{environment['pymoo']}, adaptive off, pertube\\_best off, "
                  "uniform random initial positions, 1 thread"],
        ["gfo", f"{environment['gfo']}, serial and CPU parallel "
                f"({environment['gfo_parallel_threads']} threads)"],
        ["Machine", f"{environment['processor']}".replace("_", "\\_")],
        ["Software", f"Python {environment['python']}, numpy {environment['numpy']}, "
                     f"{environment['platform']}".replace("_", "\\_")],
        ["Evaluation budgets", "all equal" if all(r.budget_ok for r in runs)
                               else "MISMATCH"],
        ["Serial = parallel", "bit-identical final values in every run "
                              "(gfo-py = gfo-py-par, gfo-cpp = gfo-cpp-par)"
                              if all(identical.values()) else "NO (see stats.json)"],
    ]
    lines = ["\\begin{table}[H]", "\\centering", "\\small",
             "\\caption{Benchmark setup.}", f"\\label{{tab:{prefix}setup}}",
             "\\begin{tabular}{lp{0.62\\linewidth}}", "\\toprule"]
    lines += [f"{key} & {value} \\\\" for key, value in setup_rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (tables_dir / "setup.tex").write_text("\n".join(lines))

    # Per problem figure section of the write-up (figures/ on the graphics path).
    figure_lines: list[str] = []
    for problem in problems:
        figure_lines += [
            f"\\subsection{{{problem}}}",
            "\\begin{figure}[H]",
            "\\centering",
            f"\\includegraphics[width=\\linewidth]{{convergence_{problem}.png}}",
            f"\\includegraphics[width=\\linewidth]{{time_{problem}.png}}",
            f"\\includegraphics[width=\\linewidth]{{error_{problem}.png}}",
            f"\\caption{{{problem}: best error against iteration (median and IQR, "
            f"every run as a thin line), wall time per run and final error.}}",
            "\\end{figure}",
            "\\clearpage",
            "",
        ]
    (args.output / "problem_figures.tex").write_text("\n".join(figure_lines))

    payload = {
        "stats": stats,
        "speedups": speedups,
        "error_tests": error_tests,
        "serial_parallel_identical": identical,
        "dims": dims,
        "problems": problems,
        "backends": backends,
    }
    (args.output / "stats.json").write_text(json.dumps(payload, indent=1))
    print(f"Analyzed {len(runs)} runs ({len(problems)} problems, d = {dims}).")
    print(f"Figures: {figures_dir.resolve()}")
    print(f"Tables: {tables_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
