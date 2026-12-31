"""Post-processing of saved optimizer runs, in every dimension."""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

import gfo
from gfo import post
from pso_testing import SwarmBests, SwarmRecorder, replay_bests
from tolerances import CSV_RTOL

N_PARTICLES = 12
ITERATIONS = 30


@pytest.fixture
def run_2d(tmp_path: Path) -> tuple[Path, gfo.PSOResult]:
    """A saved 2D Rastrigin run: its optimizer folder and its result."""
    problem = gfo.problems.Rastrigin()
    result = gfo.pso(
        problem.evaluate,
        problem.lo,
        problem.hi,
        d=2,
        n_particles=N_PARTICLES,
        iterations=ITERATIONS,
        run_dir=tmp_path / "run",
        save_loss=True,
        save_history=True,
    )
    return tmp_path / "run" / "optimizer", result


def save_short_run(tmp_path: Path, d: int, *, iterations: int = ITERATIONS) -> Path:
    """Save a short Sphere run with its history: its optimizer folder."""
    problem = gfo.problems.Sphere()
    gfo.pso(
        problem.evaluate,
        problem.lo,
        problem.hi,
        d=d,
        n_particles=6,
        iterations=iterations,
        run_dir=tmp_path,
        save_history=True,
    )
    return tmp_path / "optimizer"


def test_load_history_matches_the_run(run_2d: tuple[Path, gfo.PSOResult]) -> None:
    """The best of the saved history equals the optimizer's loss history."""
    optimizer_dir, result = run_2d
    history = post.load_history(optimizer_dir)

    assert history.positions.shape == (ITERATIONS, N_PARTICLES, 2)
    assert history.calc_dimension() == 2
    np.testing.assert_array_equal(history.lo, [-5.12, -5.12])
    np.testing.assert_array_equal(history.hi, [5.12, 5.12])
    # The best of every particle seen so far is the optimizer's global best.
    np.testing.assert_allclose(
        history.calc_best_so_far(), result.loss_history, rtol=CSV_RTOL
    )


@pytest.mark.parametrize("d", [1, 2, 3, 5])
def test_load_history_returns_every_evaluated_point(tmp_path: Path, d: int) -> None:
    """history.csv holds exactly the points and values the objective saw, in
    every dimension, with per-dimension bounds."""
    lo = [-32.768, -10.0, 0.0, -1.0, 2.0][:d]
    hi = [32.768, 5.0, 1.0, 1.0, 3.0][:d]
    recorder = SwarmRecorder(gfo.problems.Ackley().evaluate)
    gfo.pso(
        recorder.evaluate,
        lo,
        hi,
        d=d,
        n_particles=N_PARTICLES,
        iterations=ITERATIONS,
        run_dir=tmp_path,
        save_history=True,
    )
    history = post.load_history(tmp_path / "optimizer")

    np.testing.assert_array_equal(history.lo, lo)
    np.testing.assert_array_equal(history.hi, hi)
    np.testing.assert_array_equal(history.iterations, np.arange(ITERATIONS))
    np.testing.assert_allclose(
        history.positions, recorder.stack_points(), rtol=CSV_RTOL
    )
    np.testing.assert_allclose(
        history.f, recorder.stack_values(), rtol=CSV_RTOL, atol=1e-300
    )


def save_recorded_2d_run(
    tmp_path: Path, objective: Callable[[np.ndarray], np.ndarray]
) -> tuple[post.OptimizerHistory, SwarmBests]:
    """Save a 2D run on [-5, 5]^2: its loaded history and its replayed bests."""
    recorder = SwarmRecorder(objective)
    gfo.pso(
        recorder.evaluate,
        -5.0,
        5.0,
        d=2,
        n_particles=N_PARTICLES,
        iterations=ITERATIONS,
        seed=1,
        run_dir=tmp_path,
        save_history=True,
    )
    bests = replay_bests(recorder.stack_points(), recorder.stack_values())
    return post.load_history(tmp_path / "optimizer"), bests


def test_best_path_follows_the_optimizer(tmp_path: Path) -> None:
    """calc_best_path follows the optimizer's global best, iteration by
    iteration (replayed from the recorded run)."""
    history, bests = save_recorded_2d_run(tmp_path, gfo.problems.Ackley().evaluate)

    np.testing.assert_allclose(history.calc_best_path(), bests.gbest_pos, rtol=CSV_RTOL)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "calc_best_path moves to a later point on an exact tie (<=), the "
        "optimizer keeps the earliest best (<)"
    ),
)
def test_best_path_follows_the_optimizer_on_ties(tmp_path: Path) -> None:
    """Known difference on exact ties, pinned with a strict xfail.

    calc_best_path uses "<=" and moves to a later point on a tie, the optimizer
    keeps the earliest best. If this starts passing, the xfail must go.
    """
    history, bests = save_recorded_2d_run(
        tmp_path, lambda points: np.sum(np.floor(np.abs(points - 0.3) * 4.0), axis=1)
    )

    np.testing.assert_allclose(history.calc_best_path(), bests.gbest_pos, rtol=CSV_RTOL)


def test_load_loss_matches_the_run(run_2d: tuple[Path, gfo.PSOResult]) -> None:
    """loss.csv read back equals the result's loss history."""
    optimizer_dir, result = run_2d
    loss = post.load_loss(optimizer_dir)

    np.testing.assert_array_equal(loss.iterations, np.arange(ITERATIONS))
    np.testing.assert_allclose(loss.best, result.loss_history, rtol=CSV_RTOL)


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (1, ["landscape.png", "loss_curve.png", "space_time.png"]),
        (
            2,
            [
                "contour_explored.png",
                "contour_final.png",
                "loss_curve.png",
                "particle_paths.png",
                "space_time.png",
            ],
        ),
        (3, ["loss_curve.png", "pair_projections.png", "space_time.png"]),
        (5, ["loss_curve.png", "pair_projections.png", "space_time.png"]),
        (20, ["loss_curve.png"]),
    ],
)
def test_static_figures_depend_on_the_dimension(
    tmp_path: Path, d: int, expected: list[str]
) -> None:
    """Every dimension gets the static figures that suit it."""
    optimizer_dir = save_short_run(tmp_path, d)
    saved = post.save_optimizer_figures(
        optimizer_dir, tmp_path / "figures", animation_format=None
    )

    assert sorted(path.name for path in saved) == expected
    assert all(path.stat().st_size > 0 for path in saved)


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (1, ["loss_curve.png", "swarm.gif"]),
        (2, ["loss_curve.png", "swarm.gif", "landscape_3d.gif"]),
        (3, ["loss_curve.png", "swarm_3d.gif"]),
        (4, ["loss_curve.png"]),
    ],
)
def test_animations_depend_on_the_dimension(
    tmp_path: Path, d: int, expected: list[str]
) -> None:
    """d = 1, 2, 3 get their animations, higher dimensions none."""
    optimizer_dir = save_short_run(tmp_path, d, iterations=8)
    saved = post.save_optimizer_figures(
        optimizer_dir,
        tmp_path / "figures",
        include_static=False,
        animation_format=post.EAnimationFormat.GIF,
    )

    assert [path.name for path in saved] == expected
    assert all(path.stat().st_size > 0 for path in saved)


def test_custom_labels_need_one_per_dimension(tmp_path: Path) -> None:
    optimizer_dir = save_short_run(tmp_path, 3)
    saved = post.save_optimizer_figures(
        optimizer_dir,
        tmp_path / "figures",
        labels=("Size (px)", "Ratio", "Angle"),
        animation_format=None,
    )

    assert len(saved) == 3
    with pytest.raises(ValueError, match="3 axis labels"):
        post.save_optimizer_figures(
            optimizer_dir, tmp_path / "other", labels=("a", "b"), animation_format=None
        )


@pytest.mark.parametrize(
    ("plot", "d"),
    [
        (post.plot_particle_paths, 3),
        (post.plot_loss_contour, 1),
        (post.animate_swarm, 3),
        (post.animate_landscape_3d, 1),
        (post.plot_landscape_1d, 2),
        (post.animate_swarm_1d, 2),
        (post.animate_swarm_3d, 2),
        (post.plot_pair_projections, 1),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_plots_reject_the_wrong_dimension(
    tmp_path: Path, plot: Callable, d: int
) -> None:
    history = post.load_history(save_short_run(tmp_path, d, iterations=3))
    with pytest.raises(ValueError, match="needs a run with d"):
        plot(history)


def test_run_without_history_only_gets_the_loss_curve(tmp_path: Path) -> None:
    problem = gfo.problems.Sphere()
    gfo.pso(
        problem.evaluate,
        problem.lo,
        problem.hi,
        d=5,
        iterations=20,
        run_dir=tmp_path,
        save_loss=True,
    )
    saved = post.save_optimizer_figures(tmp_path / "optimizer", tmp_path / "figures")

    assert [path.name for path in saved] == ["loss_curve.png"]


def test_inertia_curve_shows_the_history_of_the_run() -> None:
    """The curve is the run's inertia weight, without iteration 0 (it has none)."""
    result = gfo.pso(
        gfo.cpp_problems.Sphere(),
        -5.0,
        5.0,
        d=2,
        iterations=20,
        inertia=gfo.InertiaSettings("linear"),
    )
    fig = post.plot_inertia_curve(result.inertia_history)
    (line,) = fig.axes[0].lines
    np.testing.assert_array_equal(line.get_xdata(), np.arange(1, 20))
    np.testing.assert_array_equal(line.get_ydata(), result.inertia_history[1:])
    plt.close(fig)


def test_inertia_curve_rejects_a_run_without_one() -> None:
    result = gfo.pso(
        gfo.cpp_problems.Sphere(),
        -5.0,
        5.0,
        d=2,
        iterations=5,
        inertia=gfo.InertiaSettings("rank"),
    )
    with pytest.raises(ValueError, match="every particle has its own"):
        post.plot_inertia_curve(result.inertia_history)


@pytest.mark.parametrize("shape", [(0,), (1,), (5, 2)])
def test_inertia_curve_rejects_a_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        post.plot_inertia_curve(np.zeros(shape))


def test_missing_optimizer_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        post.save_optimizer_figures(tmp_path / "missing", tmp_path / "figures")


def test_optimizer_folder_without_data_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="save_loss"):
        post.save_optimizer_figures(tmp_path, tmp_path / "figures")


def test_malformed_csv_raises(tmp_path: Path) -> None:
    (tmp_path / "loss.csv").write_text("iteration,wrong\n0,1.0\n")

    with pytest.raises(ValueError, match="'f'"):
        post.load_loss(tmp_path)


def test_history_without_position_columns_raises(tmp_path: Path) -> None:
    (tmp_path / "history.csv").write_text("iteration,particle,f\n0,0,1.0\n")
    (tmp_path / "domain.csv").write_text("dim,lo,hi\n0,0,1\n")

    with pytest.raises(ValueError, match="position columns"):
        post.load_history(tmp_path)


def test_domain_that_does_not_match_the_history_raises(tmp_path: Path) -> None:
    (tmp_path / "history.csv").write_text("iteration,particle,x0,x1,f\n0,0,0.5,0.5,1\n")
    (tmp_path / "domain.csv").write_text("dim,lo,hi\n0,0,1\n")

    with pytest.raises(ValueError, match="one row per dimension"):
        post.load_history(tmp_path)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_animation_settings_set_frames_and_speed(tmp_path: Path, d: int) -> None:
    """max_frames caps the frames of a long run, fps sets the frame duration."""
    optimizer_dir = save_short_run(tmp_path, d, iterations=40)
    settings = post.AnimationSettings(max_frames=5, fps=4)
    saved = post.save_optimizer_figures(
        optimizer_dir,
        tmp_path / "figures",
        include_static=False,
        animation=settings,
    )

    for path in saved[1:]:
        with Image.open(path) as gif:
            assert gif.n_frames == settings.max_frames
            assert gif.info["duration"] == pytest.approx(1000 / settings.fps)


def test_cloud_opacity_controls_the_explored_cloud(tmp_path: Path) -> None:
    """A more opaque cloud paints more of the last 3D frame."""
    optimizer_dir = save_short_run(tmp_path, 3, iterations=30)
    history = post.load_history(optimizer_dir)
    painted: list[int] = []
    for opacity in ((0.0, 0.0), (0.6, 1.0)):
        settings = post.AnimationSettings(max_frames=3, cloud_opacity=opacity)
        fig, anim = post.animate_swarm_3d(history, animation=settings)
        path = tmp_path / f"cloud_{opacity[1]}.gif"
        post.save_animation(anim, path, animation=settings)
        plt.close(fig)
        with Image.open(path) as gif:
            gif.seek(gif.n_frames - 1)
            pixels = np.asarray(gif.convert("RGB"))
        painted.append(int(np.sum(pixels.min(axis=2) < 200)))

    assert painted[1] > painted[0]


@pytest.mark.parametrize(
    "settings",
    [
        {"max_frames": 0},
        {"max_frames": 2.5},
        {"max_frames": True},
        {"fps": 0},
        {"fps": -1.0},
        {"fps": float("nan")},
        {"cloud_opacity": (0.5, 0.2)},
        {"cloud_opacity": (-0.1, 0.5)},
        {"cloud_opacity": (0.1, 1.5)},
        {"cloud_opacity": (0.1,)},
        {"cloud_opacity": [0.1, 0.5]},
    ],
)
def test_invalid_animation_settings_raise(tmp_path: Path, settings: dict) -> None:
    optimizer_dir = save_short_run(tmp_path, 2, iterations=3)
    with pytest.raises(ValueError):
        post.save_optimizer_figures(
            optimizer_dir,
            tmp_path / "figures",
            animation=post.AnimationSettings(**settings),
        )
