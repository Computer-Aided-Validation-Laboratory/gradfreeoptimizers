"""Build report.pdf from the raw data in ../results. Figures and tables only, no interpretation.

    python report/make_report.py

Writes figures/, tables/ and report.pdf next to this file (report.tex is written by hand).
"""

import csv
import json
import shutil
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
FIGURES, TABLES = HERE / "figures", HERE / "tables"

# One colour per library or version, the same in every figure.
NEW, PYGMO, OLD, PYGMO2, LIMIT = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
INK, SOFT = "#191919", "#666666"
PARTICLES = {100: "#9cc6f5", 1000: "#257de0", 5000: "#0d3f78"}  # One hue, light to dark.
SIZES = (100, 1000, 5000)
CASES = [(f, n) for f in ("light", "curve") for n in SIZES]
TITLE = {"light": "Light function", "curve": "Heavier function"}

plt.rcParams.update({
    "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.linewidth": 2.0,
    "lines.markersize": 6.5, "legend.frameon": False, "legend.fontsize": 8.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "pdf.fonttype": 42,  # TrueType: sharp in every viewer.
})


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def number(v: float) -> str:
    return f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


def span(values: list[float]) -> str:
    return f"{number(st.median(values))} ({number(min(values))}--{number(max(values))})"


def cost(us: float) -> str:
    return f"{us:.1f} \\textmu s" if us < 10 else f"{us:.0f} \\textmu s" if us < 1000 else f"{us / 1000:.1f} ms"


def name_of(function: str) -> str:
    return "heavier" if function == "curve" else function


def table(name: str, columns: str, header: list[list[str]], rows: list[list[str]], caption: str) -> None:
    lines = [" & ".join(row) + " \\\\" for row in header] + ["\\midrule"]
    lines += [row[0] if len(row) == 1 else " & ".join(row) + " \\\\" for row in rows]
    (TABLES / f"{name}.tex").write_text(
        f"\\begin{{table}}[H]\n\\centering\\small\n\\caption{{{caption}}}\n"
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n" + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")


def wide(count: int, text: str) -> str:
    return f"\\multicolumn{{{count}}}{{c}}{{{text}}}"


def ticks(axis, places: list, labels: list[str] | None = None) -> None:
    axis.set_major_locator(FixedLocator(places))
    axis.set_major_formatter(FixedFormatter(labels or [f"{t:g}" for t in places]))
    axis.set_minor_locator(NullLocator())


def end_label(ax, x: float, y: float, text: str, shift: int = -3) -> None:
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(8, shift), fontsize=8.5)


def one_point_per_call() -> dict:
    """Version B."""
    t, costs, its = defaultdict(list), {}, {}
    for r in read(RESULTS / "step2_version_B" / "runs.csv"):
        loops = int(r["loops"])
        costs[loops], its[loops] = float(r["cost_us"]), int(r["iterations"])
        t[loops, int(r["workers"]), r["backend"]].append(float(r["ms"]))
    m = {k: st.median(v) for k, v in t.items()}
    levels, counts = sorted(costs), (1, 2, 4, 8)
    b = "gfo-workers@B_shared_workers"
    new = {(L, w): m[L, w, b] for L in levels for w in counts}
    pool = {(L, w): min(m[L, w, "pygmo-mp"], m[L, w, "pygmo-mp-tuned"]) for L in levels for w in counts}
    one = {L: m[L, 1, "pygmo-serial"] for L in levels}
    old = {L: m[L, 1, "gfo-serial"] for L in levels}
    limit = {L: m[L, 8, "limit"] for L in levels}
    fastest = {L: min(one[L], *(pool[L, w] for w in counts)) / min(new[L, w] for w in counts) for L in levels}

    x = [costs[L] for L in levels]
    per = {L: 1e3 / (100 * its[L]) for L in levels}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.0), layout="constrained")
    for label, values, colour, style, marker in (
        ("pygmo, its own pool, 8 processes", {L: pool[L, 8] for L in levels}, PYGMO2, "-", "s"),
        ("pygmo, one thread", one, PYGMO, "-", "o"),
        ("A, one thread", old, OLD, "--", "^"),
        ("B, 8 workers", {L: new[L, 8] for L in levels}, NEW, "-", "o"),
        ("limit, 8 workers", limit, LIMIT, ":", None),
    ):
        left.plot(x, [values[L] * per[L] for L in levels], style, color=colour, marker=marker, label=label)
    left.set(xscale="log", yscale="log", xlabel="cost of one evaluation (µs)",
             ylabel="wall time per evaluation (µs)", title="Time")
    ticks(left.yaxis, [0.1, 1, 10, 100, 1000, 10000])
    left.legend(loc="upper left")
    for label, values, colour, marker in (
        ("over pygmo, its own pool, 8 processes", [pool[L, 8] / new[L, 8] for L in levels], PYGMO2, "s"),
        ("over pygmo, fastest setting", [fastest[L] for L in levels], PYGMO, "o"),
        ("over A, one thread", [old[L] / new[L, 8] for L in levels], OLD, "^"),
    ):
        right.plot(x, values, "-", color=colour, marker=marker, label=label)
        right.annotate(f"{number(values[0])}x", (x[0], values[0]), textcoords="offset points",
                       xytext=(0, -15 if colour == OLD else 8), ha="center", fontsize=8.5)
    right.axhline(1.0, color=SOFT, linewidth=1.0)
    right.set(xscale="log", yscale="log", xlabel="cost of one evaluation (µs)",
              ylabel="speedup of B", title="Speedup of B, 8 workers", ylim=(0.7, 220), xlim=(0.5, 14000))
    ticks(right.yaxis, [1, 2, 5, 10, 20, 50, 100], ["1x", "2x", "5x", "10x", "20x", "50x", "100x"])
    for ax in (left, right):
        ticks(ax.xaxis, [1, 10, 100, 1000, 10000])
    right.legend(loc="upper right")
    save(fig, "b_cost")

    table("b_times", "lrrrrrr",
          [["evaluation", "iterations", "A, 1 thread", "B, 8 workers", "pygmo, 1 thread", "pygmo pool, 8", "limit, 8"]],
          [[cost(costs[L]), str(its[L]), number(old[L]), span(t[L, 8, b]), number(one[L]), number(pool[L, 8]),
            number(limit[L])] for L in levels],
          "Wall time per run in ms, median of 8 runs, for B with the fastest and slowest run. "
          "100 particles, $d = 10$, one point per call.")
    table("b_speedups", "lr*{4}{w{r}{1.3cm}}rr",
          [["", "over A,", wide(4, "over pygmo's pool, same number of workers"), "over pygmo's", "limit / B,"],
           ["evaluation", "8 workers", "1", "2", "4", "8", "fastest setting", "8 workers"]],
          [[cost(costs[L]), number(old[L] / new[L, 8]), *(number(pool[L, w] / new[L, w]) for w in counts),
            number(fastest[L]), number(limit[L] / new[L, 8])] for L in levels],
          "Speedup of B (how many times faster). pygmo's pool: the better of two chunk sizes. Fastest setting: the "
          "fastest of one thread and all pool sizes, against B's fastest number of workers.")
    table("b_scaling", "lrrrr*{4}{w{r}{1.2cm}}",
          [["", wide(4, "B over A, by workers"), wide(4, "pygmo's pool over pygmo's one thread")],
           ["evaluation", *"12481248"]],
          [[cost(costs[L]), *(number(old[L] / new[L, w]) for w in counts),
            *(number(one[L] / pool[L, w]) for w in counts)] for L in levels],
          "Speedup over the same library on one thread. Below 1: slower than one thread.")
    return {"fastest": [fastest[L] for L in levels], "costs": x}


def vectorized() -> dict:
    """Version C, and the optimizer's own time."""
    t = defaultdict(list)
    for session, folder in (("main", "step4_fair"), ("extra", "step4_fair_one_group")):
        for r in read(RESULTS / folder / "runs.csv"):
            t[session, r["objective"], int(r["n"]), r["label"]].append(1e3 * float(r["ms"]) / int(r["iterations"]))
    m = {k: st.median(v) for k, v in t.items()}
    one, own4, own1 = "pygmo vectorized", "pygmo, own pool", "pygmo, own pool, 1 group each"
    ratio = {}  # Speedups of C, each against C of the same session. own4b: the second session.
    for f in ("light", "curve", "empty"):
        for n in SIZES:
            c, c2 = m["main", f, n, "C"], m["extra", f, n, "C"]
            r = {"A": m["main", f, n, "A"] / c, "one": m["main", f, n, one] / c,
                 "own4": m["main", f, n, own4] / c, "own4b": m["extra", f, n, own4] / c2,
                 "own1": m["extra", f, n, own1] / c2}
            r["own"] = min(r["own4"], r["own4b"], r["own1"])
            r["fastest"] = min(r["one"], r["own"])
            ratio[f, n] = r

    # Cost of one evaluation: A's time per iteration minus A's time with the empty function, per particle.
    rows = []
    for f in ("light", "curve"):
        per_point = [(m["main", f, n, "A"] - m["main", "empty", n, "A"]) / n for n in SIZES]
        rows.append([name_of(f)] + [f"{v:.2f}" if v < 10 else f"{v:.1f}" for v in per_point])
    table("problem_costs", "lrrr", [["function", *(f"{n} particles" for n in SIZES)]], rows,
          "Cost of evaluating one point in \\textmu s, vectorized, one thread: (time per iteration of A with the "
          "function $-$ time per iteration of A with the empty function) / particles. Medians of 6 runs "
          "(Section~\\ref{sec:vectorized}).")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", sharey=True)
    for ax, f in zip(axes, ("light", "curve")):
        for key, label, colour, marker in (
            ("own", "over pygmo, hand-built pool (its best)", PYGMO2, "s"),
            ("one", "over pygmo vectorized, one thread", PYGMO, "o"),
            ("A", "over A, one thread", OLD, "^"),
        ):
            values = [ratio[f, n][key] for n in SIZES]
            ax.plot(SIZES, values, "-", color=colour, marker=marker, label=label)
            end_label(ax, SIZES[-1], values[-1], f"{number(values[-1])}x",
                      shift=3 if (f, key) == ("curve", "one") else -8 if (f, key) == ("curve", "A") else -3)
        ax.axhline(1.0, color=SOFT, linewidth=1.0)
        ax.set(xscale="log", yscale="log", xlabel="particles", title=TITLE[f], xlim=(80, 11000), ylim=(0.4, 110))
        ticks(ax.xaxis, list(SIZES))
    axes[0].set_ylabel("speedup of C")
    ticks(axes[0].yaxis, [0.5, 1, 2, 5, 10, 20, 50], ["0.5x", "1x", "2x", "5x", "10x", "20x", "50x"])
    axes[1].legend(loc="upper left")
    save(fig, "c_particles")

    show = lambda session, f, n, label: number(m[session, f, n, label])
    table("c_times", "lrrrrrr",
          [["", "", "A,", "C,", "pygmo,", "own pool,", "own pool,"],
           ["function", "particles", "1 thread", "8 workers", "1 thread", "4 groups", "1 group$^*$"]],
          [[name_of(f), str(n), show("main", f, n, "A"), span(t["main", f, n, "C"]), show("main", f, n, one),
            show("main", f, n, own4), show("extra", f, n, own1)] for f, n in CASES],
          "Wall time per iteration in \\textmu s, median of 6 runs, for C with the fastest and slowest run. C: 4 groups "
          "per worker. Own pool: pygmo with a hand-built pool of 8 processes. $^*$From a second session, a few minutes later.")
    table("c_speedups", "lrrrrrrr",
          [["", "", "over A,", "over pygmo,", "own pool,", "own pool,", "own pool,", "fastest"],
           ["function", "particles", "1 thread", "1 thread", "4 groups", "4 groups$^*$", "1 group$^*$", "pygmo"]],
          [[name_of(f), str(n), *(number(ratio[f, n][k]) for k in ("A", "one", "own4", "own4b", "own1")),
            f"\\textbf{{{number(ratio[f, n]['fastest'])}}}"] for f, n in CASES],
          "Speedup of C with 8 workers (how many times faster). Below 1: C is slower. Own pool: pygmo with a hand-built pool. Each number compares with C measured "
          "in the same session. $^*$Second session. Fastest pygmo: the smallest of the four pygmo columns."
          "\\label{tab:c-speedups}")

    fig, ax = plt.subplots(figsize=(6.6, 3.9), layout="constrained")
    for label, name, session, colour, marker in (
        ("pygmo, hand-built pool, 1 group each", own1, "extra", PYGMO2, "s"),
        ("pygmo vectorized, one thread", one, "main", PYGMO, "o"),
        ("A, one thread", "A", "main", OLD, "^"), ("C, 8 workers", "C", "main", NEW, "o"),
    ):
        values = [m[session, "empty", n, name] for n in SIZES]
        ax.plot(SIZES, values, "-", color=colour, marker=marker, label=label)
        end_label(ax, SIZES[-1], values[-1], f"{values[-1]:.0f} µs")
    ax.set(xscale="log", yscale="log", xlabel="particles", ylabel="time per iteration (µs)",
           xlim=(80, 11000), ylim=(3, 60000))
    ticks(ax.xaxis, list(SIZES))
    ticks(ax.yaxis, [10, 100, 1000, 10000])
    ax.legend(loc="upper left", ncols=2)
    save(fig, "pso_only")
    table("pso_only", "rrrrrrrr",
          [["", "A,", "C, 8 workers,", "C, 8 workers,", "pygmo,", "own pool,", "A over", "C over"],
           ["particles", "1 thread", "4 groups", "1 group", "1 thread", "1 group", "pygmo", "pygmo"]],
          [[str(n), show("main", "empty", n, "A"), span(t["main", "empty", n, "C"]),
            show("main", "empty", n, "C, 1 group each"), show("main", "empty", n, one), show("extra", "empty", n, own1),
            number(m["main", "empty", n, one] / m["main", "empty", n, "A"]),
            f"\\textbf{{{number(ratio['empty', n]['fastest'])}}}"] for n in SIZES],
          "PSO time only: \\textmu s per iteration with the empty function, median of 6 runs. Includes calling Python, and "
          "sending data or waiting for other processes. Last two columns: speedup over pygmo on one thread, its fastest "
          "setting here.")
    share = lambda f, n, label: f"{100 * m['main', 'empty', n, label] / m['main', f, n, label]:.1f}\\,\\%"
    table("pso_share", "lrrrrrrr",
          [["", "", wide(2, "PSO only, C over pygmo"), wide(2, "full run, C over pygmo"), wide(2, "PSO share of the run")],
           ["function", "particles", "1 thread", "fastest", "1 thread", "fastest", "C", "pygmo, 1 thread"]],
          [[name_of(f), str(n), number(ratio["empty", n]["one"]), number(ratio["empty", n]["fastest"]),
            number(ratio[f, n]["one"]), number(ratio[f, n]["fastest"]), share(f, n, "C"), share(f, n, one)]
           for f, n in CASES],
          "PSO time next to the full run. PSO share: time per iteration with the empty function divided by the time with "
          "the real one. Fastest: over the fastest pygmo setting, as in Table~\\ref{tab:c-speedups}.")
    return ratio


def workers_and_groups() -> None:
    s = defaultdict(list)
    for row in read(RESULTS / "step3_version_C" / "runs.csv"):
        s[row["objective"], int(row["n"]), row["label"]].append(float(row["ms"]) / int(row["iterations"]))
    s = {k: st.median(v) for k, v in s.items()}
    whole = "A: whole swarm in one call"
    workers = {1: "C: 1 worker", 2: "C: 2 workers", 4: "C: 4 workers", 8: "C: 8 workers"}
    groups = {1: "C: 8 workers, 1 group each", 2: "C: 8 workers, 2 groups each", 4: "C: 8 workers",
              8: "C: 8 workers, 8 groups each", 16: "C: 8 workers, 16 groups each"}

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), layout="constrained", sharey=True)
    for ax, f in zip(axes, ("light", "curve")):
        ax.plot([1, 8], [1, 8], ":", color=LIMIT, label="perfect scaling")
        for n, colour in PARTICLES.items():
            values = [s[f, n, workers[1]] / s[f, n, v] for v in workers.values()]
            ax.plot(list(workers), values, "-o", color=colour, label=f"{n} particles")
        ax.set(xlabel="workers", title=TITLE[f], ylim=(0, 8.3))
        ticks(ax.xaxis, [1, 2, 4, 8])
    axes[0].set_ylabel("speedup over C with 1 worker")
    axes[0].legend(loc="upper left")
    save(fig, "c_scaling")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    for ax, f in zip(axes, ("light", "curve")):
        for n, colour in PARTICLES.items():
            per_call = [-(-n // (8 * g)) for g in groups]
            values = [s[f, n, whole] / s[f, n, v] for v in groups.values()]
            ax.plot(per_call, values, "-o", color=colour, label=f"{n} particles")
            ax.plot(per_call[2], values[2], "o", markersize=12, markerfacecolor="none", markeredgecolor=INK,
                    markeredgewidth=1.3, label="4 groups per worker (default)" if n == SIZES[-1] else None)
        ax.axhline(1.0, color=SOFT, linewidth=1.0)
        ax.set(xscale="log", xlabel="particles per call", title=TITLE[f])
        ax.set_ylim(0, None)
        ticks(ax.xaxis, [1, 4, 16, 64, 250, 625])
    axes[0].set_ylabel("speedup over A")
    axes[0].legend(loc="upper left")
    save(fig, "c_groups")

    rows = []
    for f, n in CASES:
        values = {g: s[f, n, whole] / s[f, n, label] for g, label in groups.items()}
        best = max(values, key=values.get)
        rows.append([name_of(f), str(n), *((f"\\textbf{{{number(v)}}}" if g == best else number(v))
                                           + f" ({-(-n // (8 * g))})" for g, v in values.items())])
    table("c_groups", "lrrrrrr",
          [["", "", wide(5, "groups per worker")], ["function", "particles", "1", "2", "4 (default)", "8", "16"]], rows,
          "Speedup of C over A with 8 workers, by groups per worker. In brackets: particles per call. Bold: the fastest. "
          "Median of 6 runs, from a session of its own.")
    table("c_scaling", "lrrrrrrrrr",
          [["", "", wide(4, "over A, by workers"), wide(4, "over C with 1 worker")],
           ["function", "particles", *"12481248"]],
          [[name_of(f), str(n), *(number(s[f, n, whole] / s[f, n, v]) for v in workers.values()),
            *(number(s[f, n, workers[1]] / s[f, n, v]) for v in workers.values())] for f, n in CASES],
          "Speedup of C by number of workers, 4 groups per worker. Same session as the group sizes.")


def utilization() -> None:
    folder = RESULTS / "step5_utilization"
    found = {(r["objective"], r["setup"]): r for r in json.loads((folder / "summary.json").read_text())}
    names = {
        "A": "A, vectorized, 1 thread", "C": "\\textbf{C, 8 workers, 4 groups each}",
        "pygmo vectorized": "pygmo vectorized, 1 thread", "pygmo, own pool": "pygmo, own pool, 4 groups each",
        "pygmo, own pool, 1 group each": "pygmo, own pool, 1 group each",
        "B (one point per call)": "\\textbf{B, 8 workers}, one point per call",
        "pygmo pool (one point per call)": "pygmo's pool, one point per call",
    }
    rows = []
    for f in ("light", "curve"):
        for setup, name in names.items():
            u = found[f, setup]
            rows.append([name_of(f), name, f"{u['busy_cores']:.2f}", f"{100 * u['parallel_share']:.1f}\\,\\%",
                         f"{100 * u['serial_share']:.1f}\\,\\%", f"{u['amdahl_8_cores']:.2f}",
                         f"{u['page_faults_per_point']:.2f}"])
        if f == "light":
            rows.append(["\\midrule"])
    table("utilization", "llrrrrr",
          [["", "", "cores", "parallel", "serial", "Amdahl,", "page faults"],
           ["function", "setup", "busy", "share", "share", "8 cores", "per point"]], rows,
          "How parallel a run is. One run per row, 1000 particles, 8 processes. Definitions above.")

    move, function, bests, meet = "#257de0", "#f47230", "#008a17", "#6a4ce2"
    kinds = {0: move, 1: function, 2: bests, 4: meet}
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 7.0), layout="constrained", gridspec_kw={"height_ratios": [1.3, 9, 8]})
    setups = (("pygmo vectorized", "pygmo vectorized, one thread"),
              ("pygmo, own pool", "pygmo with a hand-built pool, 4 groups each"), ("C", "C, 8 workers with 4 groups each"))
    longest = 0.0
    for ax, (setup, title) in zip(axes, setups):
        data = np.load(folder / f"curve_{''.join(ch if ch.isalnum() else '_' for ch in setup)}.npz")
        calls = [data[k] for k in data.files if k.startswith("calls_")]
        traces = [data[k] for k in data.files if k.startswith("trace_")]
        boxes = []  # (lane, start, end, colour)
        if traces:
            lanes = [f"worker {k + 1}" for k in range(len(traces))]
            ends = np.sort(np.concatenate([c[c[:, 0] == 4][:, 2] for c in traces]))
            begin, stop = ends[len(ends) // 2 - 1], ends[len(ends) // 2 + 1]
            for lane, c in enumerate(traces):
                boxes += [(lane, a, b, kinds[int(kind)]) for kind, a, b in c if kind != 3]
        else:
            every = np.concatenate(calls)
            every = every[np.argsort(every[:, 0])]
            iterations = found["curve", setup]["iterations"]
            per, middle = len(every) // iterations, iterations // 2
            begin, stop = every[: middle * per, 1].max(), every[: (middle + 2) * per, 1].max()
            lanes = ["main program"]
            at = begin  # The main program works whenever no process runs the objective.
            for a, b, _ in every[middle * per : (middle + 2) * per]:
                if a > at:
                    boxes.append((0, at, a, move))
                at = max(at, b)
            if len(calls) == 1:
                boxes += [(0, a, b, function) for a, b, _ in every]
            else:
                lanes += [f"process {k + 1}" for k in range(len(calls))]
                boxes += [(lane, a, b, function) for lane, c in enumerate(calls, start=1) for a, b, _ in c]
        for lane, a, b, colour in boxes:
            a, b = max(a, begin), min(b, stop)
            if b > a:
                ax.add_patch(Rectangle(((a - begin) / 1e6, lane - 0.4), (b - a) / 1e6, 0.8, facecolor=colour,
                                       edgecolor="white", linewidth=0.25))
        length = (stop - begin) / 1e6
        longest = max(longest, length)
        ax.set(ylim=(len(lanes) - 0.45, -0.55), yticks=range(len(lanes)), yticklabels=lanes)
        ax.set_title(f"{title}: {length:.1f} ms", loc="left")
        ax.axvline(length, color=INK, linewidth=1.2, linestyle=(0, (4, 2)))
        ax.grid(False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    for ax in axes:
        ax.set_xlim(0, longest * 1.01)
    axes[-1].set_xlabel("time (ms)")
    fig.legend(handles=[Patch(color=function, label="objective function"),
                        Patch(color=move, label="moving particles, sending data"), Patch(color=bests, label="personal bests"),
                        Patch(color=meet, label="global best"), Patch(facecolor="white", edgecolor="#b5b5b5", label="waiting")],
               loc="outside lower center", ncols=5)
    save(fig, "timelines")


def memory() -> None:
    found = defaultdict(list)
    for r in read(RESULTS / "step6_memory" / "memory.csv"):
        found[int(r["processes"]), r["keeps_memory"] == "True", int(r["points_per_call"])].append(float(r["us_per_point"]))
    points = sorted({key[2] for key in found})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained", sharey=True)
    for ax, processes in zip(axes, (1, 8)):
        for keep, colour, marker, label in ((False, PYGMO, "s", "normal: memory goes back to the system"),
                                            (True, NEW, "o", "the process keeps its memory (as in C)")):
            ax.plot(points, [st.median(found[processes, keep, n]) for n in points], "-", color=colour, marker=marker, label=label)
        ax.set(xscale="log", yscale="log", xlabel="points per call", ylim=(8, 420),
               title="1 process" if processes == 1 else "8 processes at once")
        ticks(ax.xaxis, [1, 4, 16, 64, 250, 1250, 5000])
    axes[0].set_ylabel("time per point (µs)")
    ticks(axes[0].yaxis, [10, 20, 50, 100, 200, 400])
    axes[0].legend(loc="upper left")
    save(fig, "memory")


def cpp_objectives() -> dict:
    """From the earlier pygmo benchmark (version A)."""
    t = defaultdict(list)
    for r in read(ROOT.parent / "benchmark" / "pygmo" / "results" / "runs.csv"):
        if r["group"] == "cpp":
            t[int(r["d"]), r["problem"], r["backend"]].append((float(r["seconds"]), float(r["error"])))
    m = {k: st.median(x[0] for x in v) for k, v in t.items()}
    problems = sorted({k[1] for k in m})
    one, threads, rows = {}, {}, []
    for d in (2, 10, 30, 50):
        best = {p: min(m[d, p, b] for b in ("pygmo-pso", "pygmo-gen", "pygmo-gen-par")) for p in problems}
        one[d] = [best[p] / m[d, p, "gfo-cpp"] for p in problems]
        threads[d] = [best[p] / min(m[d, p, "gfo-cpp"], m[d, p, "gfo-cpp-par"]) for p in problems]
        rows.append([str(d), str(max(20, 10 * d)), span(one[d]), span(threads[d])])
    table("cpp", "rrrr", [["$d$", "particles", "gfo, 1 thread", "gfo, faster of 1 and 16 threads"]], rows,
          "C++ objectives: speedup of gfo (version A) over pygmo's fastest setting (\\texttt{pso}, \\texttt{pso\\_gen}, or "
          "\\texttt{pso\\_gen} with threads). Median and range over 5 test functions, 10 runs each, 1000 iterations.")
    solved = {b: sum(e < 1e-4 for k, v in t.items() if k[2] == b for _, e in v) for b in ("gfo-cpp", "pygmo-gen", "pygmo-pso")}
    return {"one": one, "threads": threads, "solved": solved, "total": sum(len(v) for k, v in t.items() if k[2] == "gfo-cpp")}


def side_by_side(b: dict, c: dict, p: dict) -> None:
    between = lambda values: f"{number(min(values))} to {number(max(values))}"
    pairs = list(zip(b["fastest"], b["costs"]))
    table("side_speed", "lr", [["situation", "gfo is faster by a factor of"]], [
        ["C++ objective, cheap, one thread", between([x for v in p["one"].values() for x in v])],
        ["C++ objective, cheap, $d = 50$, threads allowed", between(p["threads"][50])],
        ["C++ objective, 5 to 390 \\textmu s, one thread", "1.02 to 1.49"],
        ["Python, one point per call, 0.8 to 79 \\textmu s", between([x for x, us in pairs if us < 100])],
        ["Python, one point per call, 0.8 ms and more", between([x for x, us in pairs if us > 500])],
        ["Python, vectorized, light function", between([c["light", n]["fastest"] for n in SIZES])],
        ["Python, vectorized, heavier function", between([c["curve", n]["fastest"] for n in SIZES])],
        ["PSO time only, vectorized", between([c["empty", n]["fastest"] for n in SIZES])],
    ], "Speed against pygmo's fastest setting in each case, which includes the hand-built pool for vectorized functions. "
       "Python: versions B and C with 8 workers. C++: version A.")
    solved, total = p["solved"], p["total"]
    table("side_rest", "*{3}{L{5cm}}", [["", "gfo", "pygmo 2.19.5"]], [
        ["Solved runs, 5 test functions, same settings", f"{solved['gfo-cpp']} of {total}",
         f"\\texttt{{pso\\_gen}}: {solved['pygmo-gen']} of {total}, \\texttt{{pso}}: {solved['pygmo-pso']}"],
        ["Better results over 200 seeds", "Lennard-Jones with $d = 54$ and $144$", "Lennard-Jones with $d = 294$"],
        ["", "no significant difference on a simulation fit", ""],
        ["Python objective, vectorized and parallel", "built in (version C)", "with a pool the user writes"],
        ["Same result for any number of workers", "yes, checked bit for bit", "same best values with and without threads"],
        ["Continue a finished run", "no", "yes"],
        ["Constraints or several objectives in PSO", "no", "no"],
        ["Algorithms other than PSO", "no", "yes"],
        ["Windows", "yes; B and C have only run on Linux", "through conda, no PyPI wheel"],
        ["Installation", "compiled from source", "PyPI wheel for Linux"],
        ["Python objectives with NumPy~2", "yes", "its PyPI wheel passes wrong values"],
        ["Figures, animations, full history", "yes", "no"],
    ], "Everything else. Variants and topologies are not compared: they are planned for gfo as a separate project.")


def main() -> None:
    for folder in (FIGURES, TABLES):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    for name in ("how_it_works.pdf", "version_c.pdf"):
        shutil.copy(ROOT / "figures" / name, FIGURES / name)
    b, c, p = one_point_per_call(), vectorized(), cpp_objectives()
    workers_and_groups()
    utilization()
    memory()
    side_by_side(b, c, p)
    for _ in range(2):  # Twice, for the references.
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=HERE,
                             capture_output=True, text=True, errors="replace")
        if run.returncode:
            raise RuntimeError(run.stdout[-2500:])
    lines = [line for line in run.stdout.splitlines() if "Overfull" in line or "undefined" in line]
    print("\n".join(lines) or "no LaTeX warnings")
    for suffix in (".aux", ".log", ".out", ".toc"):
        (HERE / f"report{suffix}").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
