"""
Your first optimization
=======================

Minimize a 10-dimensional function in one call, read the result, and plot the
convergence.

You will learn:

- the shape of a ``gfo.pso`` call: an objective, bounds, and keyword options;
- what is in the result (``best_val``, ``best_pos``, ``loss_history``, ...);
- how to save the run and plot it with ``gfo.post``: the convergence curve,
  and every coordinate of every particle in one picture.

Run it from the repository root::

    python examples/01_first_optimization.py

Figures are saved to ``figures/01_first_optimization/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem

# %%
# Pick a problem
# --------------
# gfo ships seven classic test functions. Ackley is a good first one: a nearly
# flat outer region full of shallow dips, and one narrow basin in the middle.
# Every problem knows its default bounds (``lo``, ``hi``) and its known minimum
# (``f_opt``, ``calc_x_opt(d)``), so we can check how well we did.

problem = gfo.problems.Ackley()
print(problem)
print(f"Search box: [{problem.lo}, {problem.hi}] in every dimension")

# %%
# Run the optimizer
# -----------------
# The objective and the bounds are positional, everything else is a keyword.
# A scalar bound applies to every dimension, so we also pass ``d``.
# ``problem.evaluate`` takes a whole batch of points, shape ``(n, d)``, and
# returns ``n`` values: gfo calls it once per iteration with the whole swarm.
#
# ``save_loss=True`` writes ``loss.csv`` (the best value after every
# iteration) and ``save_history=True`` writes ``history.csv`` (every particle
# of every iteration) to ``<run_dir>/optimizer/``.

result = gfo.pso(
    problem.evaluate,
    problem.lo,
    problem.hi,
    d=10,
    n_particles=40,
    iterations=500,
    seed=42,
    run_dir=OUTPUT_DIR / "run",
    save_loss=True,
    save_history=True,
)

# %%
# Read the result
# ---------------
# Positions are in the units of your bounds (gfo searches a unit box
# internally and maps back).

x_opt: np.ndarray = problem.calc_x_opt(10)
distance = float(np.linalg.norm(result.best_pos - x_opt))
print(f"Best value      : {result.best_val:.3e}  (known minimum {problem.f_opt})")
print(f"Best position   : {np.round(result.best_pos, 6)}")
print(f"Distance to x*  : {distance:.2e}")
print(f"Evaluations     : {result.evaluations}  (= 40 particles x 500 iterations)")
print(f"Wall time       : {result.diagnostics.total_s * 1e3:.1f} ms")

# ``loss_history`` is the global best after every iteration.
print(f"Best after 10, 100, 500 iterations: "
      f"{result.loss_history[9]:.2e}, {result.loss_history[99]:.2e}, "
      f"{result.loss_history[-1]:.2e}")

# %%
# Plot the convergence
# --------------------
# ``gfo.post`` reads the files a run saved. Every plot function returns a
# matplotlib figure; ``post.save_figure`` writes it and we close it when done.
# The loss axis switches to a log scale by itself when the loss spans several
# decades. The straight line on it is the linear convergence PSO is known for.

loss = post.load_loss(OUTPUT_DIR / "run" / "optimizer")
fig = post.plot_loss_curve(loss)
post.save_figure(fig, OUTPUT_DIR / "loss_curve.png")
plt.close(fig)
print(f"Saved {OUTPUT_DIR / 'loss_curve.png'}")

# %%
# See the whole run at once
# -------------------------
# Ten dimensions cannot be drawn as a landscape, but each coordinate can be
# drawn against time. The space-time plot has one panel per dimension: every
# dot is one particle in one iteration, coloured by its loss, and the black
# line is the global best. The swarm starts spread over the whole box and
# funnels onto x_k = 2 in every dimension.

history = post.load_history(OUTPUT_DIR / "run" / "optimizer")
fig = post.plot_space_time(history)
post.save_figure(fig, OUTPUT_DIR / "space_time.png")
plt.close(fig)
print(f"Saved {OUTPUT_DIR / 'space_time.png'}")

# %%
# Try next
# --------
# - Swap ``gfo.problems.Ackley()`` for ``gfo.problems.Rastrigin()``: same
#   dimension, much harder. The swarm gets stuck in one of its many local
#   minima. Example 04 shows which settings help.
# - Use ``gfo.cpp_problems.Ackley()`` and pass the problem itself instead of
#   ``problem.evaluate``: the whole run then stays in C++ (example 07).
