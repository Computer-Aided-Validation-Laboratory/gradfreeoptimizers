"""
Watching the swarm: saving a run and animating it
=================================================

Save a 2D run to disk and turn it into every figure and animation
``gfo.post`` can make.

You will learn:

- which files a run writes (``loss.csv``, ``history.csv``, ``domain.csv``);
- the step by step post-processing API: load, plot or animate, save;
- how to set the length and speed of an animation;
- the one call that does all of it, ``post.save_optimizer_figures``.

Run it from the repository root (the 3D animation takes about a minute)::

    python examples/03_watch_the_swarm.py

Figures are saved to ``figures/03_watch_the_swarm/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem
RUN_DIR = OUTPUT_DIR / "run"
LABELS = ("$x_1$", "$x_2$")

# %%
# Run and save
# ------------
# This time the objective is a C++ problem, passed directly (not its
# ``evaluate``): the whole run stays in C++. ``save_history`` records every
# particle of every iteration, in any dimension. This example is 2D, which
# has the most figures; example 08 shows 1D and 3D.
#
# 120 iterations is on purpose: animations show at most 120 frames by
# default, so every iteration gets its own frame.

problem = gfo.cpp_problems.Ackley()
result = gfo.pso(
    problem,
    problem.lo,
    problem.hi,
    d=2,
    n_particles=30,
    iterations=120,
    seed=7,
    run_dir=RUN_DIR,
    save_loss=True,
    save_history=True,
)
print(f"Best value {result.best_val:.2e} at {result.best_pos}")
print("Files written:", sorted(path.name for path in (RUN_DIR / "optimizer").iterdir()))

# %%
# Load the run
# ------------
# ``load_history`` returns plain numpy arrays. ``positions`` has shape
# ``(iterations, particles, d)``, ``f`` has shape ``(iterations, particles)``,
# and ``lo``, ``hi`` are the bounds.

history = post.load_history(RUN_DIR / "optimizer")
loss = post.load_loss(RUN_DIR / "optimizer")
print(f"positions {history.positions.shape}, f {history.f.shape}")
print(f"bounds lo = {history.lo}, hi = {history.hi}")

# %%
# Static figures
# --------------
# Every particle position coloured by iteration, with the global best's path.

fig = post.plot_particle_paths(history, labels=LABELS)
post.save_figure(fig, OUTPUT_DIR / "particle_paths.png")
plt.close(fig)

# %%
# The loss landscape, reconstructed from nothing but the points the swarm
# evaluated (no extra function calls). ``cumulative=True`` uses every
# iteration and shows everything the swarm explored. The default uses only
# the final swarm, zoomed in on where it converged.

fig = post.plot_loss_contour(history, labels=LABELS, cumulative=True)
post.save_figure(fig, OUTPUT_DIR / "contour_explored.png")
plt.close(fig)

fig = post.plot_loss_contour(history, labels=LABELS)
post.save_figure(fig, OUTPUT_DIR / "contour_final.png")
plt.close(fig)

fig = post.plot_loss_curve(loss)
post.save_figure(fig, OUTPUT_DIR / "loss_curve.png")
plt.close(fig)

# %%
# The space-time plot works in any dimension (up to 12): one panel per
# coordinate against iteration, dots coloured by loss.

fig = post.plot_space_time(history, labels=LABELS)
post.save_figure(fig, OUTPUT_DIR / "space_time.png")
plt.close(fig)

# %%
# Animations
# ----------
# ``animate_*`` returns the figure and the animation; keep the animation until
# it is saved. GIF needs nothing extra, ``.mp4`` needs ffmpeg.
#
# ``post.AnimationSettings`` sets the length and speed: at most ``max_frames``
# iterations (evenly spread over the run) played at ``fps``. The default is
# 120 frames at 12 fps (10 s). Pass the same settings to ``save_animation``.
#
# The swarm over the domain, next to the loss curve:

fig, anim = post.animate_swarm(history, labels=LABELS)
post.save_animation(anim, OUTPUT_DIR / "swarm.gif")
plt.close(fig)

# %%
# A short, fast preview: 40 frames at 20 fps (2 s), and quicker to render.

preview = post.AnimationSettings(max_frames=40, fps=20)
fig, anim = post.animate_swarm(history, labels=LABELS, animation=preview)
post.save_animation(anim, OUTPUT_DIR / "swarm_preview.gif", animation=preview)
plt.close(fig)

# %%
# A 3D loss surface that grows as the swarm explores (slow to render):

fig, anim = post.animate_landscape_3d(history, labels=LABELS)
post.save_animation(anim, OUTPUT_DIR / "landscape_3d.gif")
plt.close(fig)
print(f"Saved figures and animations to {OUTPUT_DIR}")

# %%
# All of it in one call
# ---------------------
# Every figure of the run's dimension, made, saved and closed by one
# function. Skip the animations with ``animation_format=None``, or shorten
# them with ``animation=post.AnimationSettings(...)``.

saved = post.save_optimizer_figures(
    RUN_DIR / "optimizer",
    OUTPUT_DIR / "one_call",
    labels=LABELS,
    animation_format=None,
)
print("save_optimizer_figures wrote:", [path.name for path in saved])

# %%
# The same from the command line:
# ``python scripts/plot_optimizer.py -r figures/03_watch_the_swarm/run``.
