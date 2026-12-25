"""What a particle learns from: ``gfo.LearningSettings``.

In the standard PSO every particle is pulled towards its own best and the
global best. A learning method changes that. Configure it first, then hand it
to the optimizer::

    learning_settings = gfo.LearningSettings("comprehensive")
    result = gfo.pso(objective, lo, hi, d=10, learning=learning_settings)

It is independent of the other settings, so every learning method works with
every inertia method. The methods are in C++ (src/pso/learning/), and so are
their names, parameters and defaults. src/pso/learning/README.md describes them
and when to use them.
"""

from dataclasses import dataclass, fields
from typing import Literal

from gfo import _pso

LearningMethod = Literal["standard", "comprehensive"]


@dataclass(slots=True)
class LearningSettings:
    """Which bests a particle is pulled towards.

    ``method`` picks the rule, and the other settings belong to it. Leave a
    setting out to use the method's default. A setting that the method does not
    use is an error. ``gfo.LearningSettings()`` is the standard PSO, the same as
    not using ``learning=`` at all.

    =================  ======================================================
    ``method``         settings (defaults)
    =================  ======================================================
    ``standard``       none. Own best and global best.
    ``comprehensive``  ``refreshing_gap`` (7), ``pc_min`` (0.05),
                       ``pc_max`` (0.5). CLPSO: in every dimension the best
                       of one particle, itself or another. No global best.
    =================  ======================================================

    CLPSO converges more slowly than the standard PSO, but gets stuck in local
    minima less often. It needs at least 3 particles. Its acceleration is
    ``acceleration1``. ``acceleration2`` has no effect, so changing it is an
    error. The paper lets the inertia weight fall from 0.9 to 0.4::

        gfo.pso(
            objective, lo, hi, d=10,
            learning=gfo.LearningSettings("comprehensive"),
            inertia=gfo.InertiaSettings("linear"),
        )

    Attributes
    ----------
    method : str
        Name of the method, see the table (default ``"standard"``).
    refreshing_gap : int, optional
        How often a particle may fail to improve before it chooses new
        particles to learn from. 0 chooses new ones in every iteration.
    pc_min, pc_max : float, optional
        Probability of learning from another particle in a dimension, for the
        first and the last particle. It rises in between, slowly at first.
    """

    method: LearningMethod = "standard"
    refreshing_gap: int | None = None
    pc_min: float | None = None
    pc_max: float | None = None


def build_cpp_learning(learning: LearningSettings) -> _pso.LearningSettings:
    """Turn the ``learning`` argument of ``gfo.pso`` into the C++ settings.

    C++ fills in the defaults and checks the values when the run starts.

    Inputs
    ------
    learning : LearningSettings
        The settings of a method.

    Returns
    -------
    _pso.LearningSettings
        The same settings for the C++ engine.

    Raises
    ------
    TypeError
        If ``learning`` is something else, or one of its values is not a number.
    ValueError
        If there is no method with this name.
    """
    if not isinstance(learning, LearningSettings):
        raise TypeError(
            "learning must be a gfo.LearningSettings, for example "
            f'learning=gfo.LearningSettings("comprehensive"), got {learning!r}'
        )
    if not isinstance(learning.method, str):
        raise TypeError(f"The learning method must be a name, got {learning.method!r}")
    settings = _pso.LearningSettings(learning.method)
    for field in fields(learning):
        value = getattr(learning, field.name)
        if field.name == "method" or value is None:
            continue
        if isinstance(value, str):
            raise TypeError(f"Learning: {field.name} must be a number, got {value!r}")
        setattr(settings, field.name, float(value))
    return settings
