"""
Looking at higher-dimensional runs
==================================

A landscape can only be drawn in 1 or 2 dimensions, but a saved history can
still be looked at in more. This example optimizes Rosenbrock in 6D and
Rastrigin in 12D and uses the views that scale with d.

You will learn:

- the pair projections (every pair of coordinates, d <= 6) and the
  space-time plot (every coordinate against time, d <= 12);
- that ``post.load_history`` gives plain numpy arrays you can analyse
  yourself, here the swarm's spread per iteration;
- what a history costs: ``n_particles * iterations`` rows of d + 3 numbers.

Run it from the repository root::

    python examples/09_higher_dimensions.py

Figures are saved to ``figures/09_higher_dimensions/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem

# %%
# Rosenbrock in 6D: pair projections
# ----------------------------------
# Rosenbrock's minimum lies at the end of a long, curved, flat-bottomed
# valley (here at x_k = 3). The swarm finds the valley quickly and then
# crawls along it.

rosenbrock = gfo.cpp_problems.Rosenbrock()
run_6d = OUTPUT_DIR / "runs" / "rosenbrock_6d"
result = gfo.pso(
    rosenbrock,
    rosenbrock.lo,
    rosenbrock.hi,
    d=6,
    n_particles=40,
    iterations=400,
    seed=1,
    run_dir=run_6d,
    save_loss=True,
    save_history=True,
)
print(f"Rosenbrock 6D: f = {result.best_val:.3e} at {np.round(result.best_pos, 3)}")

# %%
# With d = 6 there are 15 pairs. Each panel shows two coordinates of every
# particle of every iteration, coloured by iteration. Early points (purple)
# are spread over the box; late points (yellow) form a narrow, elongated
# cloud rather than a dot: the swarm is strung out along the valley, which is
# why it is still improving when the budget runs out (the star is the best
# point, not yet at x_k = 3).

history_6d = post.load_history(run_6d / "optimizer")
fig = post.plot_pair_projections(history_6d)
post.save_figure(fig, OUTPUT_DIR / "rosenbrock_6d" / "pair_projections.png")
plt.close(fig)

fig = post.plot_space_time(history_6d)
post.save_figure(fig, OUTPUT_DIR / "rosenbrock_6d" / "space_time.png")
plt.close(fig)

# %%
# Rastrigin in 12D: space-time
# ----------------------------
# Twelve panels, one per coordinate. Rastrigin in 12D is hard for a
# global-best swarm: watch for coordinates that settle on a wrong integer
# offset from the optimum at x_k = 2. Each is one of Rastrigin's local minima.

rastrigin = gfo.cpp_problems.Rastrigin()
run_12d = OUTPUT_DIR / "runs" / "rastrigin_12d"
result = gfo.pso(
    rastrigin,
    rastrigin.lo,
    rastrigin.hi,
    d=12,
    n_particles=60,
    iterations=400,
    seed=3,
    run_dir=run_12d,
    save_loss=True,
    save_history=True,
)
print(f"Rastrigin 12D: f = {result.best_val:.3f}")
print(f"  best position: {np.round(result.best_pos, 2)}")

history_12d = post.load_history(run_12d / "optimizer")
fig = post.plot_space_time(history_12d)
post.save_figure(fig, OUTPUT_DIR / "rastrigin_12d" / "space_time.png")
plt.close(fig)

# %%
# Analyse the history yourself
# ----------------------------
# ``history.positions`` has shape ``(iterations, particles, d)``. The swarm's
# spread, the mean distance of the particles from their centre as a fraction
# of the domain width, shows how fast it contracts.

for name, history in (("Rosenbrock 6D", history_6d), ("Rastrigin 12D", history_12d)):
    unit = (history.positions - history.lo) / (history.hi - history.lo)
    centre = unit.mean(axis=1, keepdims=True)
    spread = np.linalg.norm(unit - centre, axis=2).mean(axis=1)
    checkpoints = [0, 50, 100, 200, len(spread) - 1]
    values = ", ".join(f"it {i}: {spread[i]:.1e}" for i in checkpoints)
    print(f"{name} spread  {values}")

# %%
# What a history costs
# --------------------
# ``history.csv`` stores ``n_particles * iterations`` rows of d + 3 numbers
# as text. That is fine here, but grows fast: keep ``save_history`` off for
# benchmarks and very long runs, and use ``save_loss`` instead.

for run_dir in (run_6d, run_12d):
    size_mb = (run_dir / "optimizer" / "history.csv").stat().st_size / 1e6
    print(f"{run_dir.name}: history.csv is {size_mb:.1f} MB")
print(f"Saved figures to {OUTPUT_DIR}")
