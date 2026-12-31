"""Make the optimizer figures and animations of one run folder.

Example
-------
    python scripts/plot_optimizer.py -r run1
    python scripts/plot_optimizer.py -r run1 --labels "Size (px)" "Ratio"
    python scripts/plot_optimizer.py -r run1 --no-animations
    python scripts/plot_optimizer.py -r run1 --max-frames 60 --fps 20

Reads ``run1/optimizer/`` (written by ``gfo.pso(..., run_dir="run1",
save_loss=True, save_history=True)`` or the C++ optimizer) and saves the
figures to ``run1_post/optimizer/``. Which figures a run gets depends on its
dimension (see ``gfo.post.save_optimizer_figures``).
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

from gfo import post
from gfo.constants.pso_defaults import DEFAULT_OPTIMIZER_DIR

POST_SUFFIX = "_post"  # Default output: <run>_post/optimizer/ next to the run.
POST_SUBDIR = "optimizer"


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, save the figures and report what was saved."""
    parser = argparse.ArgumentParser(
        description="Plot and animate the optimizer data of a run folder."
    )
    parser.add_argument(
        "-r",
        "--run-dir",
        type=Path,
        required=True,
        help="Run folder that contains the optimizer folder.",
    )
    parser.add_argument(
        "--optimizer-dir",
        default=DEFAULT_OPTIMIZER_DIR,
        help=f"Name of the optimizer folder (default: {DEFAULT_OPTIMIZER_DIR}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output folder (default: <run-dir>_post/optimizer).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="One label per parameter (default: x, y, z for d <= 3, else x0...).",
    )
    parser.add_argument(
        "--no-static", action="store_true", help="Skip the static history figures."
    )
    parser.add_argument(
        "--no-animations",
        action="store_true",
        help="Skip the animations (they are the slow part).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=post.AnimationSettings().max_frames,
        help="Most frames per animation (render time grows with it, default: "
        "%(default)s).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=post.AnimationSettings().fps,
        help="Animation playback speed (default: %(default)s fps).",
    )
    parser.add_argument(
        "--cloud-opacity",
        type=float,
        nargs=2,
        metavar=("WORST", "BEST"),
        default=post.AnimationSettings().cloud_opacity,
        help="3D runs: opacity of the explored-point cloud for the worst and best "
        "point, in [0, 1] (default: %(default)s; try 0.15 0.9 for full colour).",
    )
    parser.add_argument(
        "--format",
        choices=[file_format.name.lower() for file_format in post.EAnimationFormat],
        default="gif",
        help="Animation format (mp4 needs ffmpeg, default: gif).",
    )
    args = parser.parse_args(argv)

    # Figures are only saved: no GUI backend (works without a display).
    matplotlib.use("Agg")
    run_dir: Path = args.run_dir.resolve()
    output_dir: Path = args.output
    if output_dir is None:
        output_dir = run_dir.parent / f"{run_dir.name}{POST_SUFFIX}" / POST_SUBDIR

    animation_format: post.EAnimationFormat | None = None
    if not args.no_animations:
        animation_format = post.EAnimationFormat[args.format.upper()]

    print(f"Optimizer post-processing of: {run_dir}")
    print(f"Saving to: {output_dir}")
    start: float = time.perf_counter()
    saved: list[Path] = post.save_optimizer_figures(
        run_dir / args.optimizer_dir,
        output_dir,
        labels=None if args.labels is None else tuple(args.labels),
        include_static=not args.no_static,
        animation_format=animation_format,
        animation=post.AnimationSettings(
            max_frames=args.max_frames,
            fps=args.fps,
            cloud_opacity=tuple(args.cloud_opacity),
        ),
    )
    for path in saved:
        print(f"Saved: {path}")
    print(f"Saved {len(saved)} file(s) in {time.perf_counter() - start:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
