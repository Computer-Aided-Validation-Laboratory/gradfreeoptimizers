"""Settings for the inertia weight of the particle swarm optimizer.

The inertia weight w scales a particle's previous velocity. A large weight
makes the swarm explore, a small one makes it converge. ``gfo.pso`` takes
either a number, for a constant weight, or an ``InertiaSettings``::

    inertia_settings = gfo.InertiaSettings("linear", w_start=0.9, w_end=0.4)
    result = gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

The methods are implemented in C++ (src/pso/inertia/), which also defines
their names, parameters and defaults. src/pso/inertia/README.md has the
formulas and advice on when to use which method.
"""

from dataclasses import dataclass, fields
from typing import Literal

from gfo import _pso

InertiaMethod = Literal[
    "constant",
    "linear",
    "exponential_1",
    "exponential_2",
    "exponential_regulated",
    "logarithmic",
    "oscillating",
    "random",
    "chaotic_linear",
    "chaotic_random",
    "success_rate",
    "global_best",
    "iteration_fitness",
    "rank",
]


@dataclass(slots=True)
class InertiaSettings:
    """Method for the inertia weight, with its parameters.

    Parameters left at ``None`` get the default of the method. Setting a
    parameter that the method does not use is an error. The default,
    ``gfo.InertiaSettings()``, is a constant weight of 0.729.

    Methods that follow a fixed curve over the run:

    =========================  ==============================================
    ``method``                 settings (defaults)
    =========================  ==============================================
    ``constant``               ``weight`` (0.729)
    ``linear``                 ``w_start`` (0.9), ``w_end`` (0.4)
    ``exponential_1``          ``w_start`` (0.9), ``w_end`` (0.4)
    ``exponential_2``          ``w_start`` (0.9), ``w_end`` (0.4)
    ``exponential_regulated``  ``w_max`` (0.9), ``w_min`` (0.4),
                               ``d1`` (0.15), ``d2`` (1)
    ``logarithmic``            ``w_start`` (0.9), ``w_end`` (0.4)
    ``oscillating``            ``w_max`` (0.9), ``w_min`` (0.4), ``k`` (7),
                               ``oscillating_fraction`` (0.75)
    =========================  ==============================================

    Random methods, reproducible from the seed of the run:

    =========================  ==============================================
    ``method``                 settings (defaults)
    =========================  ==============================================
    ``random``                 none, uniform on [0.5, 1)
    ``chaotic_linear``         ``w_start`` (0.9), ``w_end`` (0.4)
    ``chaotic_random``         none, between 0 and 1
    =========================  ==============================================

    Adaptive methods, which depend on the state of the swarm:

    =========================  ==============================================
    ``method``                 settings (defaults)
    =========================  ==============================================
    ``success_rate``           ``w_max`` (1), ``w_min`` (0)
    ``global_best``            ``offset`` (1.1)
    ``iteration_fitness``      ``w_initial`` (0.65), ``alpha`` (0.3),
                               ``beta`` (0.1)
    ``rank``                   ``w_max`` (0.9), ``w_min`` (0.4)
    =========================  ==============================================

    ``global_best`` and ``iteration_fitness`` depend on ratios of objective
    values, calculated as smaller magnitude over larger magnitude (0 for values
    of opposite sign). With these two methods, adding a constant to the
    objective changes the run.

    Attributes
    ----------
    method : str
        Name of the method, see the tables (default ``"constant"``).
    weight : float, optional
        The weight, for ``constant``.
    w_start, w_end : float, optional
        Weight at the start and at the end of the run. ``w_start`` may be
        smaller than ``w_end``.
    w_min, w_max : float, optional
        Smallest and largest weight. For ``exponential_regulated`` they are only
        parameters of the formula, not limits of the weight.
    d1, d2 : float, optional
        Shift and speed of the ``exponential_regulated`` decrease.
    k : int, optional
        Number of waves of ``oscillating``, which are k + 1.5.
    oscillating_fraction : float, optional
        Fraction of the run in which ``oscillating`` oscillates, in (0, 1].
        The weight is ``w_min`` afterwards.
    offset : float, optional
        Largest weight of ``global_best``.
    w_initial : float, optional
        Weight of ``iteration_fitness`` before the corrections by ``alpha`` and
        ``beta``.
    alpha, beta : float, optional
        ``iteration_fitness``: how much the weight is lowered for a particle
        that improves quickly, and raised when the swarm has contracted.
    """

    method: InertiaMethod = "constant"
    weight: float | None = None
    w_start: float | None = None
    w_end: float | None = None
    w_min: float | None = None
    w_max: float | None = None
    d1: float | None = None
    d2: float | None = None
    k: int | None = None
    oscillating_fraction: float | None = None
    offset: float | None = None
    w_initial: float | None = None
    alpha: float | None = None
    beta: float | None = None


def build_cpp_inertia(inertia: float | InertiaSettings) -> _pso.InertiaSettings:
    """Convert the ``inertia`` argument of ``gfo.pso`` to the C++ settings.

    Only types and the method name are checked here. The C++ optimizer checks
    the values and fills in the defaults when the run starts.

    Inputs
    ------
    inertia : float or InertiaSettings
        A constant weight, or the settings of a method.

    Returns
    -------
    _pso.InertiaSettings
        The same settings for the C++ engine.

    Raises
    ------
    TypeError
        If ``inertia`` is neither a number nor an ``InertiaSettings``, or one of
        its parameters is not a number.
    ValueError
        If there is no method with this name.
    """
    if not isinstance(inertia, InertiaSettings):
        try:
            if isinstance(inertia, str):
                raise TypeError
            return _pso.InertiaSettings(float(inertia))
        except TypeError:
            raise TypeError(
                "inertia must be a number or a gfo.InertiaSettings, for example "
                f'inertia=gfo.InertiaSettings("linear"), got {inertia!r}'
            ) from None

    if not isinstance(inertia.method, str):
        raise TypeError(f"The inertia method must be a name, got {inertia.method!r}")
    settings = _pso.InertiaSettings(inertia.method)
    for field in fields(inertia):
        value = getattr(inertia, field.name)
        if field.name == "method" or value is None:
            continue
        if isinstance(value, str):
            raise TypeError(f"Inertia: {field.name} must be a number, got {value!r}")
        setattr(settings, field.name, float(value))
    return settings
