"""
Evaluation modes, parallel runs and reproducibility
====================================================

The same run, computed five different ways, gives bit-identical results; only
the time changes.

You will learn:

- the three ways an objective can be evaluated: fully in C++, as one Python
  call per iteration (vectorized), or one Python call per particle;
- running in parallel with ``gfo.ParallelSettings``, and that the number of
  cores never changes a result;
- how to read the timings in ``result.diagnostics``, and what
  ``diagnostics=True`` prints.

Run it from the repository root::

    python examples/07_speed_and_reproducibility.py

Figures are saved to ``figures/07_speed_and_reproducibility/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem
SETTINGS = {"d": 20, "n_particles": 60, "iterations": 1000, "seed": 5}

problem = gfo.cpp_problems.Griewank()

# %%
# One objective, five ways to run it
# ----------------------------------
# ``problem`` is a C++ problem. Passed directly, the whole run stays in C++.
# Its ``evaluate`` method is an ordinary Python callable on ``(n, d)`` arrays,
# so passing that goes through Python once per iteration. Wrapping it to take
# one point goes through Python once per particle. The values are the same in
# every case, so the swarm must visit exactly the same points.


def evaluate_point(point: np.ndarray) -> float:
    """One point, shape (d,) -> float, through the same C++ function."""
    return float(problem.evaluate(point[np.newaxis, :])[0])


# Runs are serial unless they get ``parallel=``. Configure the parallel part
# first: every physical core, or two of them.
all_cores = gfo.ParallelSettings()
two_cores = gfo.ParallelSettings(threads_per_worker=2)

runs: dict[str, gfo.PSOResult] = {
    "C++, serial": gfo.pso(problem, problem.lo, problem.hi, **SETTINGS),
    "C++, parallel (all cores)": gfo.pso(
        problem, problem.lo, problem.hi, parallel=all_cores, **SETTINGS
    ),
    "C++, parallel (2 cores)": gfo.pso(
        problem, problem.lo, problem.hi, parallel=two_cores, **SETTINGS
    ),
    "Python, vectorized": gfo.pso(
        problem.evaluate, problem.lo, problem.hi, **SETTINGS
    ),
    "Python, one point at a time": gfo.pso(
        evaluate_point, problem.lo, problem.hi, vectorized=False, **SETTINGS
    ),
}

reference = runs["C++, serial"]
print(f"{'mode':<28} {'best value':>12} {'time (ms)':>10}  identical")
for name, result in runs.items():
    identical = np.array_equal(result.loss_history, reference.loss_history)
    time_ms = result.diagnostics.total_s * 1e3
    print(f"{name:<28} {result.best_val:>12.4e} {time_ms:>10.1f}  {identical}")

# %%
# Why identical? Every random number of a run has a fixed position in one
# random stream started from the seed, so it does not matter which thread
# moves which particle, or in what order. See ``src/pso/README.md``.
#
# Which one is fastest depends on the objective. The particle update is cheap,
# so for a cheap objective like this one a serial run usually wins: starting
# threads costs more than it saves. Running in parallel pays off when every
# evaluation is expensive, or the swarm is large. Calling Python once per particle is always
# the slowest; write vectorized objectives when you can.

# %%
# Where the time goes
# -------------------
# ``result.diagnostics`` always holds the wall times of each part of the run.
# For a Python objective the particle update (``swarm_s``) and the objective
# calls (``evaluate_s``, of which ``objective_s`` inside your function) are
# separate. For a C++ objective both happen in one loop, so ``swarm_s`` holds
# both; ``diagnostics=True`` splits them per thread.

timings = runs["Python, vectorized"].diagnostics.to_dict()
print("\nPython, vectorized:")
for key in ("total_s", "swarm_s", "evaluate_s", "objective_s", "best_s"):
    print(f"  {key:<12} {timings[key] * 1e3:8.2f} ms")

# %%
# ``diagnostics=True`` also prints a breakdown while running:

gfo.pso(
    problem.evaluate,
    problem.lo,
    problem.hi,
    diagnostics=True,
    diagnostics_interval=250,
    **SETTINGS,
)

# %%
# Convergence
# -----------
# One loss curve stands for all five runs, since they are identical.

run_dir = OUTPUT_DIR / "run"
gfo.pso(problem, problem.lo, problem.hi, run_dir=run_dir, save_loss=True, **SETTINGS)
fig = post.plot_loss_curve(post.load_loss(run_dir / "optimizer"))
post.save_figure(fig, OUTPUT_DIR / "loss_curve.png")
plt.close(fig)
print(f"\nSaved {OUTPUT_DIR / 'loss_curve.png'}")
