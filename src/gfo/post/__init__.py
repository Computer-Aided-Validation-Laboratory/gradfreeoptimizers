"""Post-processing of saved optimizer runs: loss curve, swarm figures, animations.

The optimizer saves its files when asked to (``gfo.pso(..., run_dir="run1",
save_loss=True, save_history=True)``). This package turns them into figures.
Every function is silent and raises on missing or malformed files::

    from pathlib import Path

    import matplotlib.pyplot as plt

    from gfo import post

    # Everything in one call.
    saved = post.save_optimizer_figures(Path("run1/optimizer"), Path("figures"))

    # Shorter, faster animations for a long run: 60 frames at 20 fps (3 s).
    saved = post.save_optimizer_figures(
        Path("run1/optimizer"),
        Path("figures"),
        animation=post.AnimationSettings(max_frames=60, fps=20),
    )

    # Or step by step: load, plot, then save and/or show.
    history = post.load_history(Path("run1/optimizer"))
    fig = post.plot_particle_paths(history, labels=("Size (px)", "Ratio"))
    post.save_figure(fig, Path("figures/paths.png"))
    plt.show()

    # The inertia weight over the run, straight from the result of gfo.pso.
    fig = post.plot_inertia_curve(result.inertia_history)

Histories are saved for any dimension. Which figures a run gets depends on
it: d = 1 an explored landscape and a swarm animation on it, d = 2 paths,
contours and animations, d = 3 pair projections and a swarm animation in the
3D search box, and every d <= 12 a space-time plot (see ``gfo.post.plots``).
"""

from gfo.post.loaders import (
    OptimizerHistory,
    OptimizerLoss,
    load_history,
    load_loss,
)
from gfo.post.options import AnimationSettings
from gfo.post.plots import (
    DEFAULT_LABELS,
    animate_landscape_3d,
    animate_swarm,
    animate_swarm_1d,
    animate_swarm_3d,
    plot_inertia_curve,
    plot_landscape_1d,
    plot_loss_contour,
    plot_loss_curve,
    plot_pair_projections,
    plot_particle_paths,
    plot_space_time,
)
from gfo.post.savers import EAnimationFormat, save_animation, save_figure
from gfo.post.workflow import save_optimizer_figures

__all__ = [
    "DEFAULT_LABELS",
    "AnimationSettings",
    "EAnimationFormat",
    "OptimizerHistory",
    "OptimizerLoss",
    "animate_landscape_3d",
    "animate_swarm",
    "animate_swarm_1d",
    "animate_swarm_3d",
    "load_history",
    "load_loss",
    "plot_inertia_curve",
    "plot_landscape_1d",
    "plot_loss_contour",
    "plot_loss_curve",
    "plot_pair_projections",
    "plot_particle_paths",
    "plot_space_time",
    "save_animation",
    "save_figure",
    "save_optimizer_figures",
]
