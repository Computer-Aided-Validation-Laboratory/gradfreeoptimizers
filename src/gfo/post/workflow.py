"""Make and save every optimizer figure of one run in a single call."""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure

from gfo.constants.post_constants import HISTORY_FILENAME, LOSS_FILENAME
from gfo.post.loaders import OptimizerHistory, OptimizerLoss, load_history, load_loss
from gfo.post.plots import (
    DEFAULT_LABELS,
    MAX_PAIR_DIMS,
    MAX_SPACE_TIME_DIMS,
    AxisLabels,
    animate_landscape_3d,
    animate_swarm,
    animate_swarm_1d,
    animate_swarm_3d,
    plot_landscape_1d,
    plot_loss_contour,
    plot_loss_curve,
    plot_pair_projections,
    plot_particle_paths,
    plot_space_time,
)
from gfo.post.options import (
    DEFAULT_ANIMATION,
    AnimationSettings,
    validate_animation_settings,
)
from gfo.post.savers import EAnimationFormat, save_animation, save_figure


def save_and_close_figure(fig: Figure, path: Path) -> Path:
    """Save a figure, close it even if saving fails, and return its path."""
    try:
        save_figure(fig, path)
    finally:
        plt.close(fig)
    return path


StaticPlot = Callable[[OptimizerHistory, AxisLabels | None], Figure]
# Called as animate(history, labels=..., animation=...).
AnimatedPlot = Callable[..., tuple[Figure, FuncAnimation]]


def select_static_figures(dims: int) -> list[tuple[str, StaticPlot]]:
    """Select the static history figures (file stem, plot) for ``dims``."""
    figures: list[tuple[str, StaticPlot]] = []
    if dims == 1:
        figures.append(
            ("landscape", lambda h, labels: plot_landscape_1d(h, labels=labels))
        )
    if dims == 2:
        figures += [
            ("particle_paths", lambda h, labels: plot_particle_paths(h, labels=labels)),
            ("contour_final", lambda h, labels: plot_loss_contour(h, labels=labels)),
            (
                "contour_explored",
                lambda h, labels: plot_loss_contour(h, labels=labels, cumulative=True),
            ),
        ]
    if dims <= MAX_SPACE_TIME_DIMS:
        figures.append(
            ("space_time", lambda h, labels: plot_space_time(h, labels=labels))
        )
    if 3 <= dims <= MAX_PAIR_DIMS:
        figures.append(
            (
                "pair_projections",
                lambda h, labels: plot_pair_projections(h, labels=labels),
            )
        )
    return figures


def select_animations(dims: int) -> list[tuple[str, AnimatedPlot]]:
    """Select the animations (file stem, animation) for ``dims`` (d <= 3).

    Every animation is called as ``animate(history, labels=..., animation=...)``.
    """
    if dims == 1:
        return [("swarm", animate_swarm_1d)]
    if dims == 2:
        return [("swarm", animate_swarm), ("landscape_3d", animate_landscape_3d)]
    if dims == 3:
        return [("swarm_3d", animate_swarm_3d)]
    return []


def save_optimizer_figures(
    optimizer_dir: Path,
    output_dir: Path,
    *,
    labels: AxisLabels | None = DEFAULT_LABELS,
    include_static: bool = True,
    animation_format: EAnimationFormat | None = EAnimationFormat.GIF,
    animation: AnimationSettings = DEFAULT_ANIMATION,
) -> list[Path]:
    """Make and save every optimizer figure of one run.

    Every run gets the loss curve. Runs saved with ``save_history=True`` also
    get the figures of their dimension:

    - d = 1: explored landscape, space-time plot; animated swarm on the
      landscape.
    - d = 2: trajectories, loss contours, space-time plot; animated swarm and
      3D landscape.
    - d = 3: space-time plot, pair projections; animated swarm in the 3D box.
    - d > 3: space-time plot (d <= 12) and pair projections (d <= 6).

    The function is silent and closes every figure it makes.

    Inputs
    ------
    optimizer_dir : Path
        Optimizer folder of the run, ``<run_dir>/<optimizer_dir>`` of
        ``gfo.pso``.
    output_dir : Path
        Folder the figures are saved in, created if needed.
    labels : tuple of str, optional
        Axis labels, one per optimized parameter. Default: x, y, z for
        d <= 3, x0, x1, ... above.
    include_static : bool
        Save the static history figures.
    animation_format : EAnimationFormat or None
        Format of the animations (d <= 3), None to skip them. The animations
        are the slow part: up to about a minute each for 120 frames (the 2D
        landscape and the 3D swarm are the slowest).
    animation : AnimationSettings
        Most frames shown and playback speed of every animation. Each lasts
        about ``max_frames / fps`` seconds; rendering time grows with
        ``max_frames``, so lower it for long runs or quick previews.

    Returns
    -------
    list of Path
        Every file saved, in the order it was saved.

    Raises
    ------
    FileNotFoundError
        If ``optimizer_dir`` does not exist or holds neither ``loss.csv`` nor
        ``history.csv``.
    ValueError
        If a file is malformed, ``labels`` does not have one entry per
        dimension, or the animation settings are invalid.
    RuntimeError
        If an MP4 is requested and ffmpeg is not installed.
    """
    source = Path(optimizer_dir)
    destination = Path(output_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Optimizer folder not found: {source}")

    has_history: bool = (source / HISTORY_FILENAME).is_file()
    has_loss: bool = (source / LOSS_FILENAME).is_file()
    if not has_history and not has_loss:
        raise FileNotFoundError(
            f"No {LOSS_FILENAME} or {HISTORY_FILENAME} in {source}. Run gfo.pso "
            "with save_loss=True and/or save_history=True."
        )

    history: OptimizerHistory | None = load_history(source) if has_history else None
    if has_loss:
        loss: OptimizerLoss = load_loss(source)
    else:
        loss = OptimizerLoss(
            iterations=history.iterations, best=history.calc_best_so_far()
        )

    saved: list[Path] = []
    saved.append(
        save_and_close_figure(plot_loss_curve(loss), destination / "loss_curve.png")
    )
    if history is None:
        return saved

    dims: int = history.calc_dimension()
    if include_static:
        for stem, plot in select_static_figures(dims):
            fig: Figure = plot(history, labels)
            saved.append(save_and_close_figure(fig, destination / f"{stem}.png"))

    if animation_format is not None:
        validate_animation_settings(animation)
        for stem, animate in select_animations(dims):
            fig, anim = animate(history, labels=labels, animation=animation)
            path: Path = destination / f"{stem}{animation_format.value}"
            try:
                save_animation(anim, path, animation=animation)
            finally:
                plt.close(fig)
            saved.append(path)

    return saved
