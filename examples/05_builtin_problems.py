"""
The built-in test problems
==========================

A tour of the seven example problems gfo ships, each optimized in 2D and
animated.

You will learn:

- what each problem looks like, and why it is hard (or easy) for a swarm;
- that every problem exists in numpy (``gfo.problems``) and in C++
  (``gfo.cpp_problems``) with the same parameters and interface;
- how to move a problem's minimum with its parameters.

Run it from the repository root (one 3D animation per problem, about a minute
each; set ``ANIMATE = False`` for the static figures only)::

    python examples/05_builtin_problems.py

Figures are saved to ``figures/05_builtin_problems/<Problem>/``.
"""

from pathlib import Path

import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem
LABELS = ("$x_1$", "$x_2$")
ANIMATE = True

# %%
# Two versions of every problem
# -----------------------------
# The numpy and C++ versions share parameters, defaults, bounds and known
# minimum, and give the same values (to rounding).

points = np.random.default_rng(0).uniform(-5.0, 5.0, size=(4, 2))
numpy_values = gfo.problems.Rastrigin().evaluate(points)
cpp_values = gfo.cpp_problems.Rastrigin().evaluate(points)
print(f"numpy: {numpy_values}\nC++  : {cpp_values}")

# %%
# Parameters are keyword arguments. Every problem except Schwefel is shifted
# away from the origin by default (``shift``), so an optimizer cannot win by
# being drawn to the centre of the box.

moved = gfo.problems.Rastrigin(shift=-1.0)
print(f"{moved} has its minimum at {moved.calc_x_opt(2)}")

# %%
# The gallery
# -----------
# Every problem with its default bounds, as its C++ twin (fast), with the same
# seed and budget. ``f_opt`` is the known minimum, so we can print the error.
#
# What makes each one interesting:
#
# - Sphere: a smooth bowl, the easy baseline.
# - Ellipsoid: a bowl stretched more in every dimension.
# - Rosenbrock: a curved, flat-bottomed valley; easy to find, slow to follow.
# - Rastrigin: a regular grid of local minima.
# - Ackley: flat outskirts with one narrow funnel.
# - Griewank: a huge domain with small ripples on a gentle bowl.
# - Schwefel: deceptive; the best basin is in a corner, far from the second
#   best. In 2D random search often beats a swarm here.

PROBLEMS: list[gfo.CppProblem] = [
    gfo.cpp_problems.Sphere(),
    gfo.cpp_problems.Ellipsoid(),
    gfo.cpp_problems.Rosenbrock(),
    gfo.cpp_problems.Rastrigin(),
    gfo.cpp_problems.Ackley(),
    gfo.cpp_problems.Griewank(),
    gfo.cpp_problems.Schwefel(),
]

animation_format = post.EAnimationFormat.GIF if ANIMATE else None
for problem in PROBLEMS:
    run_dir = OUTPUT_DIR / "runs" / problem.name
    result = gfo.pso(
        problem,
        problem.lo,
        problem.hi,
        d=2,
        n_particles=30,
        iterations=120,
        seed=7,
        run_dir=run_dir,
        save_loss=True,
        save_history=True,
    )
    error = result.best_val - problem.f_opt
    print(f"{problem.name:<11} error {error:.2e} at {np.round(result.best_pos, 4)}")
    post.save_optimizer_figures(
        run_dir / "optimizer",
        OUTPUT_DIR / problem.name,
        labels=LABELS,
        animation_format=animation_format,
    )
print(f"Saved figures to {OUTPUT_DIR}")
