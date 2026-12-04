"""
A tour of famous test landscapes
================================

Six well known 2D test functions, written as plain numpy objectives and
handed to gfo, with a 3D animation of each landscape being discovered.

You will learn:

- that any vectorized numpy function is a valid objective, including ones
  with negative minima, huge domains and minima on the boundary;
- how to keep several objectives, their bounds and known minima together;
- what the swarm does on landscapes with several equal minima, sharp ridges
  or a minimum in a corner.

Run it from the repository root (one 3D animation per landscape, about a
minute each; set ``ANIMATE = False`` for the static figures only)::

    python examples/06_famous_landscapes.py

Figures are saved to ``figures/06_famous_landscapes/<name>/``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem
LABELS = ("$x$", "$y$")
ANIMATE = True

# %%
# The landscapes
# --------------
# Each function maps points of shape ``(n, 2)`` to ``n`` values.


def evaluate_eggholder(points: np.ndarray) -> np.ndarray:
    """Eggholder. Minimum -959.6407 at (512, 404.2319), on the boundary."""
    x, y = points[:, 0], points[:, 1]
    shifted = y + 47.0
    return -shifted * np.sin(np.sqrt(np.abs(x / 2.0 + shifted))) - x * np.sin(
        np.sqrt(np.abs(x - shifted))
    )


def evaluate_holder_table(points: np.ndarray) -> np.ndarray:
    """Holder table. Minimum -19.2085 at (+-8.055, +-9.665), four corners."""
    x, y = points[:, 0], points[:, 1]
    radius = np.sqrt(x**2 + y**2)
    return -np.abs(np.sin(x) * np.cos(y) * np.exp(np.abs(1.0 - radius / np.pi)))


def evaluate_drop_wave(points: np.ndarray) -> np.ndarray:
    """Drop-wave. Minimum -1 at (0, 0), inside concentric ripples."""
    radius_sq = np.sum(points**2, axis=1)
    return -(1.0 + np.cos(12.0 * np.sqrt(radius_sq))) / (0.5 * radius_sq + 2.0)


def evaluate_cross_in_tray(points: np.ndarray) -> np.ndarray:
    """Cross-in-tray. Minimum -2.06261 at (+-1.349, +-1.349)."""
    x, y = points[:, 0], points[:, 1]
    radius = np.sqrt(x**2 + y**2)
    inner = np.abs(np.sin(x) * np.sin(y) * np.exp(np.abs(100.0 - radius / np.pi)))
    return -0.0001 * (inner + 1.0) ** 0.1


def evaluate_levi13(points: np.ndarray) -> np.ndarray:
    """Levi N.13. Minimum 0 at (1, 1)."""
    x, y = points[:, 0], points[:, 1]
    return (
        np.sin(3.0 * np.pi * x) ** 2
        + (x - 1.0) ** 2 * (1.0 + np.sin(3.0 * np.pi * y) ** 2)
        + (y - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * y) ** 2)
    )


def evaluate_himmelblau(points: np.ndarray) -> np.ndarray:
    """Himmelblau. Minimum 0 at four points (see example 02)."""
    x, y = points[:, 0], points[:, 1]
    return (x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2


# %%
# A small dataclass keeps each objective with its square domain and known
# minimum.


@dataclass(slots=True)
class Landscape:
    """A 2D test landscape: objective, square domain and known minimum."""

    evaluate: Callable[[np.ndarray], np.ndarray]
    lo: float
    hi: float
    f_opt: float


LANDSCAPES: dict[str, Landscape] = {
    "Eggholder": Landscape(evaluate_eggholder, -512.0, 512.0, -959.6407),
    "HolderTable": Landscape(evaluate_holder_table, -10.0, 10.0, -19.2085),
    "DropWave": Landscape(evaluate_drop_wave, -5.12, 5.12, -1.0),
    "CrossInTray": Landscape(evaluate_cross_in_tray, -10.0, 10.0, -2.06261),
    "Levi13": Landscape(evaluate_levi13, -10.0, 10.0, 0.0),
    "Himmelblau": Landscape(evaluate_himmelblau, -5.0, 5.0, 0.0),
}

# %%
# Optimize and animate each one
# -----------------------------
# A slightly bigger swarm (40) than usual: these landscapes are rugged.

animation_format = post.EAnimationFormat.GIF if ANIMATE else None
for name, landscape in LANDSCAPES.items():
    run_dir = OUTPUT_DIR / "runs" / name
    result = gfo.pso(
        landscape.evaluate,
        landscape.lo,
        landscape.hi,
        d=2,
        n_particles=40,
        iterations=120,
        seed=3,
        run_dir=run_dir,
        save_loss=True,
        save_history=True,
    )
    error = result.best_val - landscape.f_opt
    print(f"{name:<12} f = {result.best_val:.6g} at {np.round(result.best_pos, 4)}")
    print(f"{'':<12} error against the published minimum: {error:.1e}")
    post.save_optimizer_figures(
        run_dir / "optimizer",
        OUTPUT_DIR / name,
        labels=LABELS,
        animation_format=animation_format,
    )

# %%
# The published minima are rounded, so an "error" a little below zero just
# means gfo found more digits than the reference value has.
print(f"Saved figures to {OUTPUT_DIR}")
