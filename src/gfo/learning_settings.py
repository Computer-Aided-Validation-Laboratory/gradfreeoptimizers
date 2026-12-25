"""Settings for the learning method of the particle swarm optimizer.

A learning method decides which best positions attract a particle. In the
standard PSO these are its personal best and the global best. Other methods
are selected with a ``LearningSettings``::

    learning_settings = gfo.LearningSettings("comprehensive")
    result = gfo.pso(objective, lo, hi, d=10, learning=learning_settings)

Every learning method can be combined with every inertia method. The methods
are implemented in C++ (src/pso/learning/), which also defines their names,
parameters and defaults. src/pso/learning/README.md has the formulas and advice
on when to use which method.
"""

from dataclasses import dataclass, fields
from typing import Literal

from gfo import _pso

LearningMethod = Literal["standard", "comprehensive"]


@dataclass(slots=True)
class LearningSettings:
    """Learning method, with its parameters.

    Parameters left at ``None`` get the default of the method. Setting a
    parameter that the method does not use is an error. The default,
    ``gfo.LearningSettings()``, is the standard PSO.

    =================  ======================================================
    ``method``         settings (defaults)
    =================  ======================================================
    ``standard``       none. Personal best and global best.
    ``comprehensive``  ``refreshing_gap`` (7), ``pc_min`` (0.05),
                       ``pc_max`` (0.5). CLPSO: a mix of personal bests, in
                       every dimension from one particle. No global best.
    =================  ======================================================

    CLPSO (comprehensive learning PSO, Liang et al. 2006) is meant for problems
    with many local minima. It converges more slowly than the standard PSO, but
    gets stuck less often. It needs at least 3 particles. ``acceleration1``
    scales its attraction. Changing ``acceleration2`` is an error, because there
    is no attraction to the global best. The paper combines it with a decreasing
    inertia weight::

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
        Number of iterations without improvement after which a particle chooses
        new particles to learn from. With 0 it does so in every iteration.
    pc_min, pc_max : float, optional
        Probability of learning from another particle in a dimension, for the
        first and the last particle. The particles in between get values in
        between, most of them close to ``pc_min``.
    """

    method: LearningMethod = "standard"
    refreshing_gap: int | None = None
    pc_min: float | None = None
    pc_max: float | None = None


def build_cpp_learning(learning: LearningSettings) -> _pso.LearningSettings:
    """Convert the ``learning`` argument of ``gfo.pso`` to the C++ settings.

    Only types and the method name are checked here. The C++ optimizer checks
    the values and fills in the defaults when the run starts.

    Inputs
    ------
    learning : LearningSettings
        The method and its parameters.

    Returns
    -------
    _pso.LearningSettings
        The same settings for the C++ engine.

    Raises
    ------
    TypeError
        If ``learning`` is not a ``LearningSettings``, or one of its parameters
        is not a number.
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
