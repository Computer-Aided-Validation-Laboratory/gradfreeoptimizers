"""
One and three dimensions
========================

Optimize a wiggly 1D function and a classic 3D test function, and see the
figures gfo makes for each.

``save_history=True`` works in any dimension, and ``gfo.post`` picks the
figures that fit:

- **1D:** the explored landscape (every sampled point traces the curve) and
  an animation of the swarm sliding along it.
- **3D:** the swarm bouncing around its search box, with fading trails and a
  cloud of explored points that shows the loss as a fourth dimension; pair
  projections (x-y, x-z, y-z).
- **any d up to 12:** the space-time plot, every coordinate against time.

You will learn:

- that the same ``gfo.pso`` call works for d = 1 and d = 3;
- which figures exist for which dimension, and how to label the axes;
- how ``post.save_optimizer_figures`` adapts to the dimension by itself.

Run it from the repository root (the 3D animation takes about a minute)::

    python examples/08_one_and_three_dimensions.py

Figures are saved to ``figures/08_one_and_three_dimensions/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem

# %%
# 1D: the Gramacy and Lee function
# --------------------------------
# A standard 1D test function: fast oscillations that die out to the right,
# on top of a quartic. Its minimum, about -0.869 at x = 0.5486, sits in the
# first, deepest dip, right next to the left edge of the domain [0.5, 2.5].


def evaluate_gramacy_lee(points: np.ndarray) -> np.ndarray:
    """Gramacy and Lee (2012), points shape (n, 1) -> values shape (n,)."""
    x = points[:, 0]
    return np.sin(10.0 * np.pi * x) / (2.0 * x) + (x - 1.0) ** 4


# %%
# With one dimension the bounds are scalars, so ``d`` must be given. A small
# swarm is plenty in 1D.

run_1d = OUTPUT_DIR / "runs" / "gramacy_lee_1d"
result = gfo.pso(
    evaluate_gramacy_lee,
    0.5,
    2.5,
    d=1,
    n_particles=12,
    iterations=60,
    seed=4,
    run_dir=run_1d,
    save_loss=True,
    save_history=True,
)
print(f"1D: f = {result.best_val:.6f} at x = {result.best_pos[0]:.6f}")

# %%
# The explored landscape: every point the swarm evaluated, coloured by
# iteration. Early points are spread over the whole domain and trace the
# curve; late points pile up in the deepest dip.

history_1d = post.load_history(run_1d / "optimizer")
fig = post.plot_landscape_1d(history_1d, labels=("$x$",))
post.save_figure(fig, OUTPUT_DIR / "1d" / "landscape.png")
plt.close(fig)

# %%
# The swarm sliding along the landscape, next to the convergence curve.

fig, anim = post.animate_swarm_1d(history_1d, labels=("$x$",))
post.save_animation(anim, OUTPUT_DIR / "1d" / "swarm.gif")
plt.close(fig)

# %%
# 3D: the Hartmann function
# -------------------------
# Hartmann-3 is a classic test function on the unit cube: four Gaussian wells
# of different depths. The deepest, about -3.8628, is at
# (0.1146, 0.5556, 0.8525).

HARTMANN_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
HARTMANN_A = np.array(
    [[3.0, 10.0, 30.0], [0.1, 10.0, 35.0], [3.0, 10.0, 30.0], [0.1, 10.0, 35.0]]
)
HARTMANN_P = 1e-4 * np.array(
    [
        [3689.0, 1170.0, 2673.0],
        [4699.0, 4387.0, 7470.0],
        [1091.0, 8732.0, 5547.0],
        [381.0, 5743.0, 8828.0],
    ]
)


def evaluate_hartmann3(points: np.ndarray) -> np.ndarray:
    """Hartmann-3, points shape (n, 3) -> values shape (n,)."""
    # offsets: shape=(n, 4, 3), point minus the centre of each well.
    offsets = points[:, np.newaxis, :] - HARTMANN_P[np.newaxis, :, :]
    exponents = np.sum(HARTMANN_A * offsets**2, axis=2)
    return -np.sum(HARTMANN_ALPHA * np.exp(-exponents), axis=1)


run_3d = OUTPUT_DIR / "runs" / "hartmann_3d"
result = gfo.pso(
    evaluate_hartmann3,
    0.0,
    1.0,
    d=3,
    n_particles=30,
    iterations=120,
    seed=2,
    run_dir=run_3d,
    save_loss=True,
    save_history=True,
)
print(f"3D: f = {result.best_val:.6f} at {np.round(result.best_pos, 4)}")

# %%
# Three labels for three dimensions. The 3D animation shows the search box,
# the particles coloured by loss with short fading trails, and every point
# explored so far, more opaque where the loss is low: the wells light up as
# the swarm finds them. The camera turns slowly for depth.
#
# ``cloud_opacity`` sets how visible that cloud is, from the worst to the
# best point. The default (0.02, 0.5) keeps it faint; here it is raised so
# the explored region shows in colour. Example 10 does this on harder
# landscapes.

labels_3d = ("$x_1$", "$x_2$", "$x_3$")
vivid = post.AnimationSettings(cloud_opacity=(0.15, 0.9))
history_3d = post.load_history(run_3d / "optimizer")
fig, anim = post.animate_swarm_3d(history_3d, labels=labels_3d, animation=vivid)
post.save_animation(anim, OUTPUT_DIR / "3d" / "swarm_3d.gif", animation=vivid)
plt.close(fig)

# %%
# Pair projections: the trajectories seen along each axis, coloured by
# iteration, with the global best path in black.

fig = post.plot_pair_projections(history_3d, labels=labels_3d)
post.save_figure(fig, OUTPUT_DIR / "3d" / "pair_projections.png")
plt.close(fig)

# %%
# The space-time plot works for both runs (and any d up to 12).

for name, history, labels in (
    ("1d", history_1d, ("$x$",)),
    ("3d", history_3d, labels_3d),
):
    fig = post.plot_space_time(history, labels=labels)
    post.save_figure(fig, OUTPUT_DIR / name / "space_time.png")
    plt.close(fig)

# %%
# Or all at once
# --------------
# ``save_optimizer_figures`` reads the dimension from the files and makes
# every figure that fits it. Here without animations, which are made above.

for name, run_dir in (("1d", run_1d), ("3d", run_3d)):
    saved = post.save_optimizer_figures(
        run_dir / "optimizer", OUTPUT_DIR / name / "one_call", animation_format=None
    )
    print(f"{name}: {[path.name for path in saved]}")
print(f"Saved figures to {OUTPUT_DIR}")
