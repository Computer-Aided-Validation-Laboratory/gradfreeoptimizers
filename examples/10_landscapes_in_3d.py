"""
Famous landscapes in three dimensions
=====================================

Several of the 2D test functions from example 06 have standard n-dimensional
forms. Written for any d, the same numpy function runs in 2D, 3D or 30D.
Here they run in 3D, where ``gfo.post`` animates the swarm inside its search
box, with a cloud of every explored point coloured by its loss.

- Drop-wave: the 2D ripples become concentric spherical shells.
- Levi N.13: ripples along every axis over a tilted valley.
- Styblinski-Tang: one well per corner region, 2^d = 8 in 3D; the deepest
  is at x_k = -2.9035.
- Eggholder: the 2D function chained over neighbouring coordinates; a
  rugged landscape with its best regions on the boundary.
- Rastrigin (built in): a 3D grid of local minima.

You will learn:

- how to write an objective that works for any dimension;
- how the swarm's exploration shows up in the 3D animation: the longer it
  explores, the more of the landscape the coloured cloud reveals;
- how a bigger swarm and higher inertia keep it exploring;
- how ``post.AnimationSettings(cloud_opacity=...)`` brings out the cloud.

Run it from the repository root (about a minute per landscape; set
``ANIMATE = False`` for the static figures only)::

    python examples/10_landscapes_in_3d.py

Figures are saved to ``figures/10_landscapes_in_3d/<name>/``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem
LABELS = ("$x_1$", "$x_2$", "$x_3$")
ANIMATE = True

# %%
# Objectives for any dimension
# ----------------------------
# Every function takes points of shape ``(n, d)`` for any d. Sums over
# coordinates use ``axis=1``; functions that couple neighbouring coordinates
# pair column k with column k + 1 by slicing.


def evaluate_drop_wave(points: np.ndarray) -> np.ndarray:
    """Drop-wave in d dimensions. Minimum -1 at the origin."""
    radius_sq = np.sum(points**2, axis=1)
    return -(1.0 + np.cos(12.0 * np.sqrt(radius_sq))) / (0.5 * radius_sq + 2.0)


def evaluate_levi13(points: np.ndarray) -> np.ndarray:
    """Levi N.13 in d dimensions. Minimum 0 at x_k = 1."""
    first, last = points[:, 0], points[:, -1]
    body = np.sum(
        (points[:, :-1] - 1.0) ** 2 * (1.0 + np.sin(3.0 * np.pi * points[:, 1:]) ** 2),
        axis=1,
    )
    return (
        np.sin(3.0 * np.pi * first) ** 2
        + body
        + (last - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * last) ** 2)
    )


def evaluate_styblinski_tang(points: np.ndarray) -> np.ndarray:
    """Styblinski-Tang in d dimensions. Minimum -39.166 d at x_k = -2.9035."""
    return 0.5 * np.sum(points**4 - 16.0 * points**2 + 5.0 * points, axis=1)


def evaluate_eggholder(points: np.ndarray) -> np.ndarray:
    """Eggholder chained over neighbouring coordinates (x_k, x_k+1)."""
    x, y = points[:, :-1], points[:, 1:]
    shifted = y + 47.0
    terms = -shifted * np.sin(np.sqrt(np.abs(x / 2.0 + shifted))) - x * np.sin(
        np.sqrt(np.abs(x - shifted))
    )
    return np.sum(terms, axis=1)


# %%
# Each landscape with its square domain and, where it is known in 3D, its
# minimum.


@dataclass(slots=True)
class Landscape:
    """A test landscape for any d: objective, square domain, known minimum."""

    evaluate: Callable[[np.ndarray], np.ndarray]
    lo: float
    hi: float
    f_opt: float | None


rastrigin = gfo.problems.Rastrigin()
LANDSCAPES: dict[str, Landscape] = {
    "DropWave": Landscape(evaluate_drop_wave, -5.12, 5.12, -1.0),
    "Levi13": Landscape(evaluate_levi13, -10.0, 10.0, 0.0),
    "StyblinskiTang": Landscape(evaluate_styblinski_tang, -5.0, 5.0, -39.16617 * 3),
    "Eggholder": Landscape(evaluate_eggholder, -512.0, 512.0, None),
    "Rastrigin": Landscape(rastrigin.evaluate, rastrigin.lo, rastrigin.hi, 0.0),
}

# %%
# The same objective in other dimensions
# --------------------------------------
# Nothing in the functions fixes d: the 2D values match example 06, and the
# same call works in 10D.

print("Drop-wave at the origin, d = 2, 3, 10:",
      [float(evaluate_drop_wave(np.zeros((1, d)))[0]) for d in (2, 3, 10)])

# %%
# Optimize and animate in 3D
# --------------------------
# Two settings make the landscape visible:
#
# - The swarm has to explore. A large swarm (60 particles) with high inertia
#   (0.9 instead of 0.729) keeps flying around longer before it settles, so
#   it samples much more of the box (example 04 shows what inertia does).
#   On Drop-wave this also gets it off the first shell it lands on and down
#   to the true minimum.
# - The cloud of explored points has to show. ``cloud_opacity`` sets its
#   opacity from the worst to the best point. The default, (0.02, 0.5),
#   keeps it faint so the particles stand out; (0.15, 0.9) shows the
#   explored landscape in full colour.

VIVID = post.AnimationSettings(cloud_opacity=(0.15, 0.9))
animation_format = post.EAnimationFormat.GIF if ANIMATE else None
for name, landscape in LANDSCAPES.items():
    run_dir = OUTPUT_DIR / "runs" / name
    result = gfo.pso(
        landscape.evaluate,
        landscape.lo,
        landscape.hi,
        d=3,
        n_particles=60,
        iterations=120,
        inertia=0.9,
        seed=5,
        run_dir=run_dir,
        save_loss=True,
        save_history=True,
    )
    position = np.round(result.best_pos, 3)
    print(f"{name:<15} f = {result.best_val:.6g} at {position}", end="")
    if landscape.f_opt is not None:
        print(f"  (error {result.best_val - landscape.f_opt:.1e})", end="")
    print()
    post.save_optimizer_figures(
        run_dir / "optimizer",
        OUTPUT_DIR / name,
        labels=LABELS,
        animation_format=animation_format,
        animation=VIVID,
    )
print(f"Saved figures to {OUTPUT_DIR}")
