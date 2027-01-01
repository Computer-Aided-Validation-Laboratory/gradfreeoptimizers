"""Optimizer figures and animations.

Which figures a run can have depends on its dimension d:

- any d: loss curve (needs only ``loss.csv``), inertia weight curve (needs only
  the result of ``gfo.pso``), space-time plot (every coordinate against
  iteration, one panel per dimension, d <= 12).
- d = 1: explored landscape (every sampled point), animated swarm on the
  landscape.
- d = 2: trajectories, loss contours, animated swarm, animated 3D landscape.
- d >= 2: pair projections (every pair of coordinates, d <= 6).
- d = 3: animated swarm in the 3D search box, with fading trails and a cloud
  of explored points whose opacity follows the loss.

Every function only builds the figure and raises ``ValueError`` for a history
of the wrong dimension. Animations take an ``AnimationSettings`` (most frames
shown and playback speed). Save it with ``gfo.post.save_figure`` or
``gfo.post.save_animation``, show it with ``plt.show()``, and close it with
``plt.close(fig)`` when done.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from gfo.post.loaders import OptimizerHistory, OptimizerLoss
from gfo.post.options import (
    DEFAULT_ANIMATION,
    AnimationSettings,
    validate_animation_settings,
)

# One label per optimized parameter. None: x, y, z for d <= 3, else x0, x1...
AxisLabels = tuple[str, ...]
DEFAULT_LABELS: AxisLabels | None = None
SHORT_LABELS = ("x", "y", "z")

LOSS_LABEL = "Loss $f$"
BEST_LOSS_LABEL = "Global best loss $f$"
INERTIA_LABEL = "Inertia weight $w$"
LANDSCAPE_CMAP = "viridis"
ITERATION_CMAP = "plasma"

CONTOUR_LEVELS = 15
LOG_SCALE_MIN_RATIO = 10.0  # Log loss axis only if the loss spans this ratio.
LOG_PAD_FACTOR = 1.5  # Headroom on a log loss axis (multiplicative).
MIN_TRIANGULATION_POINTS = 3
# Distance (as a fraction of the domain) under which two particles are one point.
DUPLICATE_TOLERANCE = 1e-9
Z_MARGIN_FRACTION = 0.05  # Headroom on the 3D loss axis.
ZOOM_MARGIN_FRACTION = 0.1  # Margin around the particles on contour plots.
MIN_ZOOM_FRACTION = 0.01  # Zoom half-width (of the domain) if particles coincide.
LANDSCAPE_ELEVATION = 28.0  # 3D view angles in degrees.
LANDSCAPE_AZIMUTH = -58.0

MAX_SPACE_TIME_DIMS = 12  # More panels than this are unreadable.
MAX_PAIR_DIMS = 6  # 15 pair panels.
# 3D swarm animation.
TRAIL_LENGTH = 6  # Earlier positions drawn behind every particle.
TRAIL_MAX_ALPHA = 0.6
MAX_CLOUD_POINTS = 4000  # Explored points drawn per frame (evenly subsampled).
# Cloud opacity is set by AnimationSettings.cloud_opacity.
ROTATION_DEGREES = 90.0  # Camera turn over the whole animation.
BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)  # Corners are numbered by their (x, y, z) bits.


def select_frames(n_iter: int, animation: AnimationSettings) -> np.ndarray:
    """Select the iteration indices to animate, evenly spread above the limit.

    Returns
    -------
    np.ndarray
        Sorted unique iteration indices, shape (<= animation.max_frames,).

    Raises
    ------
    ValueError
        If the animation settings are invalid.
    """
    validate_animation_settings(animation)
    n_frames: int = min(n_iter, animation.max_frames)
    frames: np.ndarray = np.linspace(0, n_iter - 1, n_frames)
    return np.unique(np.round(frames).astype(int))


def resolve_labels(history: OptimizerHistory, labels: AxisLabels | None) -> AxisLabels:
    """Resolve the axis labels to use, one per dimension.

    Raises
    ------
    ValueError
        If ``labels`` does not have one entry per dimension.
    """
    dims: int = history.calc_dimension()
    if labels is None:
        if dims <= len(SHORT_LABELS):
            return SHORT_LABELS[:dims]
        return tuple(f"x{k}" for k in range(dims))
    if len(labels) != dims:
        raise ValueError(
            f"Expected {dims} axis labels (one per dimension), got {labels}"
        )
    return tuple(labels)


def validate_dimension(history: OptimizerHistory, allowed: range, name: str) -> None:
    """Raise if the history's dimension is not in ``allowed``.

    Raises
    ------
    ValueError
        If ``history.calc_dimension()`` is not in ``allowed``.
    """
    dims: int = history.calc_dimension()
    if dims not in allowed:
        raise ValueError(
            f"{name} needs a run with d in [{allowed.start}, {allowed.stop - 1}], "
            f"got d = {dims}"
        )


def build_triangulation(
    x: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[Triangulation, np.ndarray] | None:
    """Delaunay triangulate scattered 2D particles.

    The triangulation is built in unit domain coordinates (the axes can have
    very different scales, e.g. size in px against a ratio) and then reused
    with the physical coordinates. Repeated positions are dropped.

    Inputs
    ------
    x, y : np.ndarray
        Particle coordinates, shape (n_points,).
    lo, hi : np.ndarray
        Search bounds, shape (2,).

    Returns
    -------
    (Triangulation, np.ndarray) or None
        The triangulation and the indices of the points it uses, shape
        (n_used,), or None if there are too few distinct or non-collinear
        points.
    """
    unit_x: np.ndarray = (x - lo[0]) / (hi[0] - lo[0])
    unit_y: np.ndarray = (y - lo[1]) / (hi[1] - lo[1])

    keys: np.ndarray = np.round(np.column_stack((unit_x, unit_y)) / DUPLICATE_TOLERANCE)
    _, first_seen = np.unique(keys, axis=0, return_index=True)
    keep: np.ndarray = np.sort(first_seen)
    if keep.size < MIN_TRIANGULATION_POINTS:
        return None

    try:
        unit_tri = Triangulation(unit_x[keep], unit_y[keep])
    except (ValueError, RuntimeError):  # Collinear points.
        return None
    if unit_tri.triangles.shape[0] == 0:
        return None

    tri = Triangulation(x[keep], y[keep], triangles=unit_tri.triangles)
    return tri, keep


def calc_loss_range(history: OptimizerHistory) -> tuple[float, float]:
    """Calculate the loss range of a history, never empty (colour scales need it)."""
    f_min = float(history.f.min())
    f_max = float(history.f.max())
    if f_max <= f_min:
        f_max = f_min + 1.0
    return f_min, f_max


def check_log_scale(values: np.ndarray) -> bool:
    """Check whether positive ``values`` span enough decades for a log axis."""
    if values.min() <= 0:
        return False
    return float(values.max() / values.min()) >= LOG_SCALE_MIN_RATIO


def make_loss_norm(history: OptimizerHistory) -> Normalize:
    """Make the colour scale of the loss: logarithmic when it spans enough decades."""
    if check_log_scale(history.f):
        return LogNorm(vmin=float(history.f.min()), vmax=float(history.f.max()))
    f_min, f_max = calc_loss_range(history)
    return Normalize(vmin=f_min, vmax=f_max)


def style_domain_axes(ax: Axes, history: OptimizerHistory, labels: AxisLabels) -> None:
    """Set the limits of a 2D ``ax`` to the search domain and label both axes."""
    ax.set_xlim(history.lo[0], history.hi[0])
    ax.set_ylim(history.lo[1], history.hi[1])
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])


def calc_zoom_limits(
    values: np.ndarray, domain_lo: float, domain_hi: float
) -> tuple[float, float]:
    """Calculate the particle extent plus a margin, never outside the domain."""
    low = float(values.min())
    high = float(values.max())
    pad: float = (high - low) * ZOOM_MARGIN_FRACTION
    if pad == 0.0:
        pad = (domain_hi - domain_lo) * MIN_ZOOM_FRACTION
    return max(low - pad, domain_lo), min(high + pad, domain_hi)


def calc_padded_limits(values: np.ndarray, *, log_scale: bool) -> tuple[float, float]:
    """Calculate axis limits around ``values`` with some headroom."""
    low = float(values.min())
    high = float(values.max())
    if log_scale:
        return low / LOG_PAD_FACTOR, high * LOG_PAD_FACTOR
    pad: float = (high - low) * Z_MARGIN_FRACTION
    if pad == 0.0:
        pad = 1.0
    return low - pad, high + pad


def style_loss_panel(ax: Axes, history: OptimizerHistory) -> None:
    """Style the convergence panel shown next to every animation.

    The axes are fixed to the whole run (all iterations, the whole range of the
    best loss) before the first frame, so the curve grows into them instead of
    rescaling every frame. Log scale when the best loss spans enough decades.
    """
    best_loss: np.ndarray = history.calc_best_so_far()
    ax.set_xlim(history.iterations[0], history.iterations[-1])
    is_log: bool = check_log_scale(best_loss)
    if is_log:
        ax.set_yscale("log")
    ax.set_ylim(*calc_padded_limits(best_loss, log_scale=is_log))
    ax.set_title("Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(BEST_LOSS_LABEL)
    ax.grid(alpha=0.3)


#### ANY DIMENSION ####


def plot_loss_curve(loss: OptimizerLoss) -> Figure:
    """Plot the global best loss against iteration (any dimension).

    The loss axis is logarithmic when the loss is positive and spans at least
    ``LOG_SCALE_MIN_RATIO``.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.plot(loss.iterations, loss.best, color="tab:blue", linewidth=1.8)
    if check_log_scale(loss.best):
        ax.set_yscale("log")
    ax.set_title("Optimizer Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(BEST_LOSS_LABEL)
    ax.grid(alpha=0.3)
    return fig


def plot_inertia_curve(inertia_history: np.ndarray | None) -> Figure:
    """Plot the inertia weight against iteration (any dimension).

    It takes the result of a run directly, no saved files are needed::

        fig = post.plot_inertia_curve(result.inertia_history)

    Inputs
    ------
    inertia_history : np.ndarray
        Inertia weight of every iteration, shape (iterations,). Iteration 0 has
        none and is left out.

    Returns
    -------
    Figure
        The curve, not saved or shown yet.

    Raises
    ------
    ValueError
        If the history is None (``iteration_fitness`` and ``rank`` give every
        particle its own inertia weight, and with several swarms, methods that
        depend on the swarm give every swarm its own), not one-dimensional, or
        shorter than 2 iterations.
    """
    if inertia_history is None:
        raise ValueError(
            "This run has no single inertia curve: with the methods "
            "'iteration_fitness' and 'rank' every particle has its own inertia weight, "
            "and several swarms can have different ones"
        )
    history: np.ndarray = np.asarray(inertia_history, dtype=float)
    if history.ndim != 1 or len(history) < 2:
        raise ValueError(
            "inertia_history must have shape (iterations,) with at least 2 "
            f"iterations, got {history.shape}"
        )

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.plot(np.arange(1, len(history)), history[1:], color="tab:blue", linewidth=1.8)
    ax.set_title("Inertia Weight")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(INERTIA_LABEL)
    ax.grid(alpha=0.3)
    return fig


def plot_space_time(
    history: OptimizerHistory, *, labels: AxisLabels | None = DEFAULT_LABELS
) -> Figure:
    """Plot every coordinate of every particle against iteration.

    One panel per dimension (d <= MAX_SPACE_TIME_DIMS): each dot is one
    particle in one iteration, coloured by its loss, and the black line is
    the global best. Shows the whole run, exploration and convergence, in a
    single image.
    """
    validate_dimension(history, range(1, MAX_SPACE_TIME_DIMS + 1), "plot_space_time")
    names: AxisLabels = resolve_labels(history, labels)
    dims: int = history.calc_dimension()
    columns: int = min(dims, 3)
    rows: int = -(-dims // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.6 * columns, 3.2 * rows + 0.6),
        squeeze=False,
        layout="constrained",
    )
    norm: Normalize = make_loss_norm(history)
    best_path: np.ndarray = history.calc_best_path()
    # iteration_grid: shape=(n_iter, n_particles), the iteration of each point.
    iteration_grid: np.ndarray = np.broadcast_to(
        history.iterations[:, np.newaxis], history.f.shape
    )
    points = None
    for k in range(rows * columns):
        ax: Axes = axes[k // columns, k % columns]
        if k >= dims:
            ax.set_visible(False)
            continue
        points = ax.scatter(
            iteration_grid.ravel(),
            history.positions[:, :, k].ravel(),
            c=history.f.ravel(),
            cmap=LANDSCAPE_CMAP,
            norm=norm,
            s=5,
            alpha=0.7,
            linewidths=0,
        )
        ax.plot(history.iterations, best_path[:, k], color="black", linewidth=1.2)
        ax.set_ylim(history.lo[k], history.hi[k])
        ax.set_xlabel("Iteration")
        ax.set_ylabel(names[k])
        ax.grid(alpha=0.3)
    fig.colorbar(points, ax=axes, label=LOSS_LABEL, shrink=0.9)
    fig.suptitle("Particle coordinates against iteration (black: global best)")
    return fig


def plot_pair_projections(
    history: OptimizerHistory, *, labels: AxisLabels | None = DEFAULT_LABELS
) -> Figure:
    """Plot every pair of coordinates, particles coloured by iteration.

    For d = 3 this gives the x-y, x-z and y-z projections of the trajectories
    (2 <= d <= MAX_PAIR_DIMS). The black line is the global best path.
    """
    validate_dimension(history, range(2, MAX_PAIR_DIMS + 1), "plot_pair_projections")
    names: AxisLabels = resolve_labels(history, labels)
    pairs: list[tuple[int, int]] = list(
        itertools.combinations(range(history.calc_dimension()), 2)
    )
    columns: int = min(len(pairs), 3)
    rows: int = -(-len(pairs) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.4 * columns, 4.0 * rows + 0.6),
        squeeze=False,
        layout="constrained",
    )
    iteration_grid: np.ndarray = np.broadcast_to(
        history.iterations[:, np.newaxis], history.f.shape
    )
    best_path: np.ndarray = history.calc_best_path()
    points = None
    for index in range(rows * columns):
        ax: Axes = axes[index // columns, index % columns]
        if index >= len(pairs):
            ax.set_visible(False)
            continue
        first, second = pairs[index]
        points = ax.scatter(
            history.positions[:, :, first].ravel(),
            history.positions[:, :, second].ravel(),
            c=iteration_grid.ravel(),
            cmap=ITERATION_CMAP,
            s=6,
            alpha=0.7,
            linewidths=0,
        )
        ax.plot(best_path[:, first], best_path[:, second], color="black", linewidth=1)
        ax.scatter(
            best_path[-1, first],
            best_path[-1, second],
            marker="*",
            s=180,
            color="gold",
            edgecolors="black",
            zorder=5,
        )
        ax.set_xlim(history.lo[first], history.hi[first])
        ax.set_ylim(history.lo[second], history.hi[second])
        ax.set_xlabel(names[first])
        ax.set_ylabel(names[second])
    fig.colorbar(points, ax=axes, label="Iteration", shrink=0.9)
    fig.suptitle("Pair projections of the swarm trajectories")
    return fig


#### d = 1 ####


def plot_landscape_1d(
    history: OptimizerHistory, *, labels: AxisLabels | None = DEFAULT_LABELS
) -> Figure:
    """Plot every sampled point (x, f) of a 1D run, coloured by iteration.

    The samples trace the landscape the swarm explored; the final swarm and
    the best point are marked.
    """
    validate_dimension(history, range(1, 2), "plot_landscape_1d")
    names: AxisLabels = resolve_labels(history, labels)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    iteration_grid: np.ndarray = np.broadcast_to(
        history.iterations[:, np.newaxis], history.f.shape
    )
    points = ax.scatter(
        history.positions[:, :, 0].ravel(),
        history.f.ravel(),
        c=iteration_grid.ravel(),
        cmap=ITERATION_CMAP,
        s=10,
        alpha=0.8,
        linewidths=0,
    )
    ax.scatter(
        history.positions[-1, :, 0],
        history.f[-1],
        s=40,
        facecolors="none",
        edgecolors="black",
        label="Final swarm",
    )
    best: tuple[int, int] = np.unravel_index(np.argmin(history.f), history.f.shape)
    ax.scatter(
        history.positions[best[0], best[1], 0],
        history.f[best],
        marker="*",
        s=260,
        color="gold",
        edgecolors="black",
        zorder=5,
        label="Best",
    )
    if check_log_scale(history.f):
        ax.set_yscale("log")
    ax.set_xlim(history.lo[0], history.hi[0])
    ax.set_xlabel(names[0])
    ax.set_ylabel(LOSS_LABEL)
    ax.set_title("Explored Loss Landscape")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.colorbar(points, ax=ax, label="Iteration")
    return fig


def animate_swarm_1d(
    history: OptimizerHistory,
    *,
    labels: AxisLabels | None = DEFAULT_LABELS,
    animation: AnimationSettings = DEFAULT_ANIMATION,
) -> tuple[Figure, FuncAnimation]:
    """Animate a 1D swarm moving over the landscape it explores.

    Left: every point sampled so far (grey) traces the landscape, the current
    particles sit on it coloured by loss, the star is the global best. Right:
    the growing convergence curve.

    Returns
    -------
    (Figure, FuncAnimation)
        The figure and its animation. Keep a reference to the animation until
        it is saved or shown.
    """
    validate_dimension(history, range(1, 2), "animate_swarm_1d")
    names: AxisLabels = resolve_labels(history, labels)
    fig, (ax_swarm, ax_loss) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    x: np.ndarray = history.positions[:, :, 0]
    norm: Normalize = make_loss_norm(history)
    best_path: np.ndarray = history.calc_best_path()[:, 0]
    best_loss: np.ndarray = history.calc_best_so_far()

    explored = ax_swarm.scatter([], [], s=6, color="0.75", zorder=1, label="Sampled")
    swarm = ax_swarm.scatter(
        x[0], history.f[0], c=history.f[0], cmap=LANDSCAPE_CMAP, norm=norm, s=50,
        edgecolors="black", linewidths=0.5, zorder=3,
    )
    star = ax_swarm.scatter(
        [], [], marker="*", s=260, color="gold", edgecolors="black", zorder=4,
        label="Global best",
    )
    is_log: bool = check_log_scale(history.f)
    if is_log:
        ax_swarm.set_yscale("log")
    ax_swarm.set_xlim(history.lo[0], history.hi[0])
    ax_swarm.set_ylim(*calc_padded_limits(history.f, log_scale=is_log))
    ax_swarm.set_xlabel(names[0])
    ax_swarm.set_ylabel(LOSS_LABEL)
    ax_swarm.set_title("Swarm on the explored landscape")
    ax_swarm.grid(alpha=0.3)
    ax_swarm.legend(loc="upper right", fontsize=8)
    fig.colorbar(swarm, ax=ax_swarm, label=LOSS_LABEL)

    (line,) = ax_loss.plot([], [], color="tab:blue", linewidth=1.8)
    (dot,) = ax_loss.plot([], [], "o", color="tab:red")
    style_loss_panel(ax_loss, history)

    def draw_frame(frame: int) -> tuple[Artist, ...]:
        """Update the artists to iteration ``frame``: points explored before
        it, the swarm now, the best point, and the convergence curve so far."""
        explored.set_offsets(
            np.column_stack((x[:frame].ravel(), history.f[:frame].ravel()))
        )
        swarm.set_offsets(np.column_stack((x[frame], history.f[frame])))
        swarm.set_array(history.f[frame])
        star.set_offsets([[best_path[frame], best_loss[frame]]])
        line.set_data(history.iterations[: frame + 1], best_loss[: frame + 1])
        dot.set_data([history.iterations[frame]], [best_loss[frame]])
        fig.suptitle(
            f"Iteration {int(history.iterations[frame])}  |  "
            f"best $f$ = {best_loss[frame]:.4g}"
        )
        return explored, swarm, star, line, dot

    anim = FuncAnimation(
        fig,
        draw_frame,
        frames=select_frames(history.f.shape[0], animation),
        interval=1000 / animation.fps,
        blit=False,
    )
    return fig, anim


#### d = 2 ####


def plot_particle_paths(
    history: OptimizerHistory, *, labels: AxisLabels | None = DEFAULT_LABELS
) -> Figure:
    """Plot every particle position of a 2D run coloured by iteration, and the
    global best path."""
    validate_dimension(history, range(2, 3), "plot_particle_paths")
    names: AxisLabels = resolve_labels(history, labels)
    x: np.ndarray = history.positions[:, :, 0]
    y: np.ndarray = history.positions[:, :, 1]
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    # iteration_grid: shape=(n_iter, n_particles), the iteration of each point.
    iteration_grid: np.ndarray = np.broadcast_to(
        history.iterations[:, np.newaxis], x.shape
    )

    points = ax.scatter(
        x.ravel(),
        y.ravel(),
        c=iteration_grid.ravel(),
        cmap=ITERATION_CMAP,
        s=14,
        alpha=0.8,
    )
    best_path: np.ndarray = history.calc_best_path()
    ax.plot(
        best_path[:, 0], best_path[:, 1], color="black", linewidth=1.2,
        label="Global best path",
    )
    ax.scatter(
        x[0],
        y[0],
        marker="s",
        s=40,
        facecolors="none",
        edgecolors="black",
        label="Initial swarm",
    )
    ax.scatter(
        best_path[-1, 0],
        best_path[-1, 1],
        marker="*",
        s=260,
        color="gold",
        edgecolors="black",
        zorder=5,
        label="Final best",
    )

    style_domain_axes(ax, history, names)
    ax.set_title("Swarm Trajectories")
    ax.legend(loc="best", fontsize=8)
    fig.colorbar(points, ax=ax, label="Iteration")
    return fig


def plot_loss_contour(
    history: OptimizerHistory,
    *,
    labels: AxisLabels | None = DEFAULT_LABELS,
    cumulative: bool = False,
) -> Figure:
    """Plot filled loss contours of a 2D run reconstructed from the particles.

    When there are too few distinct particle positions to triangulate, only
    the particles are drawn.

    Inputs
    ------
    history : OptimizerHistory
        Particle history of a 2D run.
    labels : tuple of str, optional
        Axis labels ``(x, y)``.
    cumulative : bool
        False uses only the final swarm. True uses every particle of every
        iteration, which shows everything the swarm explored.
    """
    validate_dimension(history, range(2, 3), "plot_loss_contour")
    names: AxisLabels = resolve_labels(history, labels)
    if cumulative:
        x: np.ndarray = history.positions[:, :, 0].ravel()
        y: np.ndarray = history.positions[:, :, 1].ravel()
        f: np.ndarray = history.f.ravel()
        title = "Explored Loss Landscape (all iterations)"
    else:
        x = history.positions[-1, :, 0]
        y = history.positions[-1, :, 1]
        f = history.f[-1]
        title = "Loss Landscape at Final Iteration"

    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    built = build_triangulation(x, y, history.lo, history.hi)
    if built is not None:
        tri, keep = built
        f_min = float(f[keep].min())
        f_max = float(f[keep].max())
        if f_max <= f_min:
            f_max = f_min + 1.0
        levels: np.ndarray = np.linspace(f_min, f_max, CONTOUR_LEVELS)
        filled = ax.tricontourf(tri, f[keep], levels=levels, cmap=LANDSCAPE_CMAP)
        ax.tricontour(
            tri, f[keep], levels=levels, colors="black", linewidths=0.4, alpha=0.5
        )
        fig.colorbar(filled, ax=ax, label=LOSS_LABEL)

    ax.scatter(
        x, y, s=22, color="white", edgecolors="black", linewidths=0.6, label="Particles"
    )
    best = int(np.argmin(f))
    ax.scatter(
        x[best],
        y[best],
        marker="*",
        s=260,
        color="gold",
        edgecolors="black",
        zorder=5,
        label="Best",
    )

    # Zoom to the particles, a converged swarm is a speck on the full domain.
    style_domain_axes(ax, history, names)
    ax.set_xlim(*calc_zoom_limits(x, history.lo[0], history.hi[0]))
    ax.set_ylim(*calc_zoom_limits(y, history.lo[1], history.hi[1]))
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    return fig


def animate_swarm(
    history: OptimizerHistory,
    *,
    labels: AxisLabels | None = DEFAULT_LABELS,
    animation: AnimationSettings = DEFAULT_ANIMATION,
) -> tuple[Figure, FuncAnimation]:
    """Animate a 2D swarm over the search domain next to a growing loss curve.

    Returns
    -------
    (Figure, FuncAnimation)
        The figure and its animation. Keep a reference to the animation until
        it is saved or shown.
    """
    validate_dimension(history, range(2, 3), "animate_swarm")
    names: AxisLabels = resolve_labels(history, labels)
    x: np.ndarray = history.positions[:, :, 0]
    y: np.ndarray = history.positions[:, :, 1]
    fig, (ax_swarm, ax_loss) = plt.subplots(
        1,
        2,
        figsize=(12, 5.5),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    f_min, f_max = calc_loss_range(history)
    norm = Normalize(vmin=f_min, vmax=f_max)
    best_path: np.ndarray = history.calc_best_path()
    best_loss: np.ndarray = history.calc_best_so_far()

    # Swarm panel.
    explored = ax_swarm.scatter(
        [], [], s=6, color="0.75", zorder=1, label="Previously visited"
    )
    swarm = ax_swarm.scatter(
        x[0],
        y[0],
        c=history.f[0],
        cmap=LANDSCAPE_CMAP,
        norm=norm,
        s=50,
        edgecolors="black",
        linewidths=0.5,
        zorder=3,
    )
    (trail,) = ax_swarm.plot(
        [], [], color="red", linewidth=1.5, zorder=2, label="Global best path"
    )
    star = ax_swarm.scatter(
        [],
        [],
        marker="*",
        s=240,
        color="gold",
        edgecolors="black",
        zorder=4,
        label="Global best",
    )
    style_domain_axes(ax_swarm, history, names)
    ax_swarm.set_title("Swarm")
    ax_swarm.legend(loc="upper right", fontsize=8)
    fig.colorbar(swarm, ax=ax_swarm, label=LOSS_LABEL)

    # Loss panel.
    (line,) = ax_loss.plot([], [], color="tab:blue", linewidth=1.8)
    (dot,) = ax_loss.plot([], [], "o", color="tab:red")
    style_loss_panel(ax_loss, history)

    def draw_frame(frame: int) -> tuple[Artist, ...]:
        """Update the artists to iteration ``frame``: the swarm now, every
        earlier position, the global best path, and the convergence curve."""
        swarm.set_offsets(np.column_stack((x[frame], y[frame])))
        swarm.set_array(history.f[frame])
        # visited: shape=(frame * n_particles, 2), every earlier position.
        visited: np.ndarray = np.column_stack((x[:frame].ravel(), y[:frame].ravel()))
        explored.set_offsets(visited)
        trail.set_data(best_path[: frame + 1, 0], best_path[: frame + 1, 1])
        star.set_offsets([best_path[frame]])
        line.set_data(history.iterations[: frame + 1], best_loss[: frame + 1])
        dot.set_data([history.iterations[frame]], [best_loss[frame]])
        fig.suptitle(
            f"Iteration {int(history.iterations[frame])}  |  "
            f"best $f$ = {best_loss[frame]:.4g}"
        )
        return swarm, explored, trail, star, line, dot

    anim = FuncAnimation(
        fig,
        draw_frame,
        frames=select_frames(history.f.shape[0], animation),
        interval=1000 / animation.fps,
        blit=False,
    )
    return fig, anim


def animate_landscape_3d(
    history: OptimizerHistory,
    *,
    labels: AxisLabels | None = DEFAULT_LABELS,
    animation: AnimationSettings = DEFAULT_ANIMATION,
) -> tuple[Figure, FuncAnimation]:
    """Animate the loss landscape of a 2D run as a surface that fills in as the
    swarm explores.

    The axes start empty. Each frame triangulates every particle position seen
    so far into a surface, so the landscape grows out from the initial swarm
    and settles as the swarm converges. Slow to render, every frame is
    triangulated from scratch.

    Returns
    -------
    (Figure, FuncAnimation)
        The figure and its animation. Keep a reference to the animation until
        it is saved or shown.
    """
    validate_dimension(history, range(2, 3), "animate_landscape_3d")
    names: AxisLabels = resolve_labels(history, labels)
    fig = plt.figure(figsize=(9, 7), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")

    f_min, f_max = calc_loss_range(history)
    norm = Normalize(vmin=f_min, vmax=f_max)
    z_low, z_high = calc_padded_limits(np.array([f_min, f_max]), log_scale=False)
    best_loss: np.ndarray = history.calc_best_so_far()

    scalar_map = ScalarMappable(norm=norm, cmap=LANDSCAPE_CMAP)
    fig.colorbar(scalar_map, ax=ax, shrink=0.6, aspect=14, pad=0.08, label=LOSS_LABEL)

    def draw_frame(frame: int) -> None:
        """Draw iteration ``frame``: the surface through every point seen so
        far, and the swarm on it. Redrawn from scratch, because the surface
        changes shape every frame."""
        ax.cla()
        ax.set_xlim(history.lo[0], history.hi[0])
        ax.set_ylim(history.lo[1], history.hi[1])
        ax.set_zlim(z_low, z_high)
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.set_zlabel(LOSS_LABEL)
        ax.view_init(elev=LANDSCAPE_ELEVATION, azim=LANDSCAPE_AZIMUTH)

        # seen: shape=((frame + 1) * n_particles, 2), every position so far.
        seen: np.ndarray = history.positions[: frame + 1].reshape(-1, 2)
        seen_f: np.ndarray = history.f[: frame + 1].ravel()
        built = build_triangulation(seen[:, 0], seen[:, 1], history.lo, history.hi)
        if built is not None:
            tri, keep = built
            ax.plot_trisurf(
                tri,
                seen_f[keep],
                cmap=LANDSCAPE_CMAP,
                norm=norm,
                linewidth=0,
                antialiased=False,
                alpha=0.9,
            )

        ax.scatter(
            history.positions[frame, :, 0],
            history.positions[frame, :, 1],
            history.f[frame],
            c="red",
            s=18,
            depthshade=False,
        )
        ax.set_title(
            f"Iteration {int(history.iterations[frame])}  |  "
            f"best $f$ = {best_loss[frame]:.4g}"
        )

    anim = FuncAnimation(
        fig,
        draw_frame,
        frames=select_frames(history.f.shape[0], animation),
        interval=1000 / animation.fps,
        blit=False,
    )
    return fig, anim


#### d = 3 ####


def animate_swarm_3d(
    history: OptimizerHistory,
    *,
    labels: AxisLabels | None = DEFAULT_LABELS,
    animation: AnimationSettings = DEFAULT_ANIMATION,
) -> tuple[Figure, FuncAnimation]:
    """Animate a 3D swarm bouncing around its search box.

    Left: the search box as a wireframe, the current particles coloured by
    loss, a fading trail of each particle's last ``TRAIL_LENGTH`` positions,
    and a cloud of every point explored so far whose opacity follows the
    loss (good regions opaque, poor ones nearly transparent), so the loss
    landscape shows as a fourth dimension. ``animation.cloud_opacity`` sets
    the opacity range: the default keeps the cloud faint, ``(0.15, 0.9)``
    shows the explored landscape in full colour. The camera turns slowly for
    depth.
    Right: the growing convergence curve.

    Every frame is redrawn and the cloud is subsampled to
    ``MAX_CLOUD_POINTS``, so rendering takes a few seconds per 10 frames.

    Returns
    -------
    (Figure, FuncAnimation)
        The figure and its animation. Keep a reference to the animation until
        it is saved or shown.
    """
    validate_dimension(history, range(3, 4), "animate_swarm_3d")
    names: AxisLabels = resolve_labels(history, labels)
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])
    ax = fig.add_subplot(grid[0, 0], projection="3d")
    ax_loss = fig.add_subplot(grid[0, 1])

    norm: Normalize = make_loss_norm(history)
    cmap = plt.get_cmap(LANDSCAPE_CMAP)
    best_path: np.ndarray = history.calc_best_path()
    best_loss: np.ndarray = history.calc_best_so_far()
    frames: np.ndarray = select_frames(history.f.shape[0], animation)
    # corners: shape=(8, 3), corner c has coordinate k at hi if bit k of c is set.
    corners: np.ndarray = np.array(
        [[(history.hi if (c >> k) & 1 else history.lo)[k] for k in range(3)]
         for c in range(8)]
    )
    # Loss rank of every explored point, 1 for the best: drives the opacity.
    all_f: np.ndarray = history.f.ravel()
    rank: np.ndarray = np.empty(all_f.size)
    rank[np.argsort(all_f)] = np.linspace(1.0, 0.0, all_f.size)
    rank = rank.reshape(history.f.shape)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.1,
                 label=LOSS_LABEL)

    (line,) = ax_loss.plot([], [], color="tab:blue", linewidth=1.8)
    (dot,) = ax_loss.plot([], [], "o", color="tab:red")
    style_loss_panel(ax_loss, history)

    def draw_frame(frame: int) -> None:
        """Draw iteration ``frame`` from scratch: the search box, the cloud of
        earlier points, fading trails, the swarm and the best point, with the
        view turning a little every frame. Updates the convergence curve."""
        ax.cla()
        for start, end in BOX_EDGES:
            ax.plot(*corners[[start, end]].T, color="0.4", linewidth=0.8)

        # Explored cloud: every earlier point, evenly subsampled, opacity by loss.
        cloud: np.ndarray = history.positions[:frame].reshape(-1, 3)
        if cloud.shape[0] > 0:
            step: int = max(1, cloud.shape[0] // MAX_CLOUD_POINTS)
            cloud_f: np.ndarray = history.f[:frame].ravel()[::step]
            cloud_rank: np.ndarray = rank[:frame].ravel()[::step]
            colours: np.ndarray = cmap(norm(cloud_f))
            worst_alpha, best_alpha = animation.cloud_opacity
            colours[:, 3] = worst_alpha + (best_alpha - worst_alpha) * cloud_rank**2
            ax.scatter(*cloud[::step].T, c=colours, s=6, depthshade=False,
                       linewidths=0)

        # Fading trails: the last TRAIL_LENGTH positions of every particle.
        first: int = max(0, frame - TRAIL_LENGTH)
        for age, index in enumerate(range(first, frame)):
            alpha: float = TRAIL_MAX_ALPHA * (age + 1) / (frame - first + 1)
            segment: np.ndarray = history.positions[index : index + 2]
            for particle in range(segment.shape[1]):
                ax.plot(*segment[:, particle].T, color="tab:red", alpha=alpha,
                        linewidth=0.8)

        ax.scatter(*history.positions[frame].T, c=history.f[frame], cmap=cmap,
                   norm=norm, s=36, edgecolors="black", linewidths=0.4,
                   depthshade=False)
        ax.scatter(*best_path[frame], marker="*", s=260, color="gold",
                   edgecolors="black", depthshade=False)

        ax.set_xlim(history.lo[0], history.hi[0])
        ax.set_ylim(history.lo[1], history.hi[1])
        ax.set_zlim(history.lo[2], history.hi[2])
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.set_zlabel(names[2])
        progress: float = float(np.searchsorted(frames, frame)) / max(len(frames), 1)
        ax.view_init(elev=LANDSCAPE_ELEVATION,
                     azim=LANDSCAPE_AZIMUTH + ROTATION_DEGREES * progress)
        ax.set_title("Swarm in the search box")

        line.set_data(history.iterations[: frame + 1], best_loss[: frame + 1])
        dot.set_data([history.iterations[frame]], [best_loss[frame]])
        fig.suptitle(
            f"Iteration {int(history.iterations[frame])}  |  "
            f"best $f$ = {best_loss[frame]:.4g}"
        )

    anim = FuncAnimation(
        fig,
        draw_frame,
        frames=frames,
        interval=1000 / animation.fps,
        blit=False,
    )
    return fig, anim
