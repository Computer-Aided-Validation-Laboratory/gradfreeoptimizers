"""Save figures and animations to disk."""

from enum import Enum
from pathlib import Path

from matplotlib import animation as matplotlib_animation
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure

from gfo.constants.post_constants import ANIMATION_DPI, FIGURE_DPI
from gfo.post.options import (
    DEFAULT_ANIMATION,
    AnimationSettings,
    validate_animation_settings,
)


class EAnimationFormat(Enum):
    """File format of a saved animation (the value is the file suffix)."""

    GIF = ".gif"  # Needs only Pillow (a matplotlib dependency).
    MP4 = ".mp4"  # Needs ffmpeg on the PATH.


def save_figure(fig: Figure, path: Path) -> None:
    """Save a figure, creating the parent folder if needed.

    The figure is left open: close it with ``plt.close(fig)`` when done.

    Inputs
    ------
    fig : Figure
        Finished figure.
    path : Path
        Destination file. The suffix picks the format (``.png``, ``.pdf``...).
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=FIGURE_DPI, bbox_inches="tight")


def save_animation(
    anim: FuncAnimation,
    path: Path,
    *,
    animation: AnimationSettings = DEFAULT_ANIMATION,
) -> None:
    """Render and save an animation, creating the parent folder if needed.

    Inputs
    ------
    anim : FuncAnimation
        Finished animation.
    path : Path
        Destination file, ending in ``.gif`` or ``.mp4``.
    animation : AnimationSettings
        Its ``fps`` sets the playback speed of the file. Pass the settings
        the animation was made with.

    Raises
    ------
    ValueError
        If the suffix is not one of ``EAnimationFormat`` or the settings are
        invalid.
    RuntimeError
        If an MP4 is requested and ffmpeg is not installed.
    """
    validate_animation_settings(animation)
    destination = Path(path)
    valid_suffixes: list[str] = [file_format.value for file_format in EAnimationFormat]
    if destination.suffix not in valid_suffixes:
        raise ValueError(
            f"Animations are saved as one of {valid_suffixes}, got {destination.name}"
        )

    file_format = EAnimationFormat(destination.suffix)
    if file_format is EAnimationFormat.MP4:
        if not matplotlib_animation.writers.is_available("ffmpeg"):
            raise RuntimeError("Saving an MP4 needs ffmpeg, save a .gif instead")
        writer: matplotlib_animation.AbstractMovieWriter = (
            matplotlib_animation.FFMpegWriter(fps=animation.fps)
        )
    else:
        writer = matplotlib_animation.PillowWriter(fps=animation.fps)

    destination.parent.mkdir(parents=True, exist_ok=True)
    anim.save(destination, writer=writer, dpi=ANIMATION_DPI)
