"""Options shared by the post-processing functions."""

from dataclasses import dataclass

from gfo.constants.post_constants import (
    ANIMATION_FPS,
    CLOUD_MAX_ALPHA,
    CLOUD_MIN_ALPHA,
    MAX_ANIMATION_FRAMES,
)

OPACITY_RANGE_SIZE = 2  # (worst, best)


@dataclass(frozen=True, slots=True)
class AnimationSettings:
    """Length, speed and look of an animation.

    An animation shows at most ``max_frames`` iterations, evenly spread over
    the run (every iteration if the run is shorter), played at ``fps``
    frames per second. It lasts about ``max_frames / fps`` seconds, and
    rendering time grows with ``max_frames`` (every frame is drawn), so lower
    ``max_frames`` for quick previews of long runs.

    Attributes
    ----------
    max_frames : int
        Most frames (iterations) shown, at least 1.
    fps : float
        Playback speed in frames per second, greater than 0.
    cloud_opacity : tuple of float
        3D swarm animation only: opacity ``(worst, best)`` of the cloud of
        explored points, each in [0, 1] with worst <= best. A point's opacity
        follows its loss rank between the two. The default keeps the cloud
        faint, so the particles stand out; raise both (e.g. ``(0.15, 0.9)``)
        to see the explored landscape in colour.
    """

    max_frames: int = MAX_ANIMATION_FRAMES
    fps: float = ANIMATION_FPS
    cloud_opacity: tuple[float, float] = (CLOUD_MIN_ALPHA, CLOUD_MAX_ALPHA)


DEFAULT_ANIMATION = AnimationSettings()


def validate_animation_settings(settings: AnimationSettings) -> None:
    """Raise if the settings cannot make an animation.

    Raises
    ------
    TypeError
        If ``settings`` is not an ``AnimationSettings``.
    ValueError
        If ``max_frames`` is not an integer >= 1, ``fps`` is not > 0, or
        ``cloud_opacity`` is not two numbers 0 <= worst <= best <= 1.
    """
    if not isinstance(settings, AnimationSettings):
        raise TypeError(f"Expected AnimationSettings, got {settings!r}")
    is_bool: bool = isinstance(settings.max_frames, bool)
    if is_bool or not isinstance(settings.max_frames, int) or settings.max_frames < 1:
        raise ValueError(
            f"max_frames must be an integer >= 1, got {settings.max_frames!r}"
        )
    if not settings.fps > 0:
        raise ValueError(f"fps must be greater than 0, got {settings.fps!r}")
    opacity = settings.cloud_opacity
    is_pair: bool = isinstance(opacity, tuple) and len(opacity) == OPACITY_RANGE_SIZE
    if not is_pair or not 0.0 <= opacity[0] <= opacity[1] <= 1.0:
        raise ValueError(
            "cloud_opacity must be (worst, best) with 0 <= worst <= best <= 1, "
            f"got {opacity!r}"
        )
