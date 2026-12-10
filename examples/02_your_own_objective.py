"""
Your own objective: Himmelblau's four minima
============================================

Write an objective in numpy, optimize it, and see what the seed does.

Himmelblau's function has **four** global minima, all with f = 0. Which one
the swarm finds depends only on the seed: different seeds can find different
minima, and the same seed always finds the same one, exactly.

You will learn:

- how to write a vectorized objective, ``(n, d) -> (n,)``, and a one point at
  a time objective (``vectorized=False``);
- that a run is fully determined by its seed and settings;
- how to save a 2D run and plot the swarm's trajectories.

Run it from the repository root::

    python examples/02_your_own_objective.py

Figures are saved to ``figures/02_your_own_objective/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem

# The four global minima of Himmelblau's function (f = 0 at each).
MINIMA = np.array(
    [
        [3.0, 2.0],
        [-2.805118, 3.131312],
        [-3.779310, -3.283186],
        [3.584428, -1.848126],
    ]
)
SETTINGS = {"d": 2, "n_particles": 20, "iterations": 120}

# %%
# Write the objective
# -------------------
# A vectorized objective gets every particle at once: ``points`` has shape
# ``(n, d)``, one row per particle, in the units of your bounds. It returns one
# value per row. Plain numpy, no loops.


def evaluate_himmelblau(points: np.ndarray) -> np.ndarray:
    """Himmelblau's function, points shape (n, 2) -> values shape (n,)."""
    x, y = points[:, 0], points[:, 1]
    return (x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2


# %%
# If your function only handles one point, pass ``vectorized=False``: gfo then
# calls it once per particle with shape ``(d,)``. Slower, same result.


def evaluate_himmelblau_point(point: np.ndarray) -> float:
    """The same function for one point, shape (2,) -> float."""
    x, y = point
    return float((x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2)


batch = gfo.pso(evaluate_himmelblau, -5.0, 5.0, seed=0, **SETTINGS)
single = gfo.pso(
    evaluate_himmelblau_point, -5.0, 5.0, seed=0, vectorized=False, **SETTINGS
)
print(f"Vectorized : f = {batch.best_val:.3e} at {np.round(batch.best_pos, 4)}")
print(f"One point  : f = {single.best_val:.3e} at {np.round(single.best_pos, 4)}")
print(f"Identical  : {np.array_equal(batch.best_pos, single.best_pos)}")

# %%
# Which minimum does each seed find?
# ----------------------------------
# Run a few seeds and record the nearest minimum. Each run is fully
# determined by its seed, so we can come back to any of them later.

seed_for_minimum: dict[int, int] = {}
for seed in range(40):
    result = gfo.pso(evaluate_himmelblau, -5.0, 5.0, seed=seed, **SETTINGS)
    nearest = int(np.argmin(np.linalg.norm(MINIMA - result.best_pos, axis=1)))
    seed_for_minimum.setdefault(nearest, seed)
    if len(seed_for_minimum) == len(MINIMA):
        break

for index, seed in sorted(seed_for_minimum.items()):
    print(f"Minimum {index} at {MINIMA[index]} first found with seed {seed}")

# %%
# Plot one run per minimum
# ------------------------
# Rerun the chosen seeds with ``save_history=True`` (2D runs only): this
# writes every particle of every iteration to ``history.csv``. Rerunning gives
# exactly the same run, which we check against the first time.

for index, seed in sorted(seed_for_minimum.items()):
    run_dir = OUTPUT_DIR / "runs" / f"seed_{seed}"
    result = gfo.pso(
        evaluate_himmelblau,
        -5.0,
        5.0,
        seed=seed,
        run_dir=run_dir,
        save_history=True,
        **SETTINGS,
    )
    first_time = gfo.pso(evaluate_himmelblau, -5.0, 5.0, seed=seed, **SETTINGS)
    assert np.array_equal(result.loss_history, first_time.loss_history)

    history = post.load_history(run_dir / "optimizer")
    fig = post.plot_particle_paths(history)
    path = OUTPUT_DIR / f"paths_minimum_{index}_seed_{seed}.png"
    post.save_figure(fig, path)
    plt.close(fig)
    print(f"Saved {path}")

# %%
# Try next
# --------
# - Change ``n_particles`` or ``iterations``: a different run, so possibly a
#   different minimum, but still exactly repeatable.
# - Use your own function: anything that maps ``(n, d)`` to ``(n,)`` works.
