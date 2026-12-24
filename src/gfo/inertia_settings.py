"""How the inertia weight changes during a run: ``gfo.InertiaSettings``.

The inertia weight w is the factor on a particle's previous velocity. A large
one keeps the swarm exploring, a small one lets it settle. ``gfo.pso`` keeps it
constant unless ``inertia=`` gets settings instead of a number. Configure them
first, then hand them to the optimizer::

    inertia_settings = gfo.InertiaSettings("linear", w_start=0.9, w_end=0.4)
    result = gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

The formulas are in C++ (src/pso/inertia/), and so are the names, parameters
and defaults of the methods. src/pso/inertia/README.md describes every method
and when to use it.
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
    """How the inertia weight is set in every iteration.

    ``method`` picks the rule, and the other settings belong to it. Leave a
    setting out to use the method's default. A setting that the method does not
    use is an error. ``gfo.InertiaSettings()`` is the constant default, the same
    as not using ``inertia=`` at all.

    Weights that follow a fixed curve over the run:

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

    Random weights, drawn from the run's seed:

    =========================  ==============================================
    ``method``                 settings (defaults)
    =========================  ==============================================
    ``random``                 none, uniform on [0.5, 1)
    ``chaotic_linear``         ``w_start`` (0.9), ``w_end`` (0.4)
    ``chaotic_random``         none, between 0 and 1
    =========================  ==============================================

    Weights that react to the swarm:

    =========================  ==============================================
    ``method``                 settings (defaults)
    =========================  ==============================================
    ``success_rate``           ``w_max`` (1), ``w_min`` (0)
    ``global_best``            ``offset`` (1.1)
    ``iteration_fitness``      ``w_initial`` (0.65), ``alpha`` (0.3),
                               ``beta`` (0.1)
    ``rank``                   ``w_max`` (0.9), ``w_min`` (0.4)
    =========================  ==============================================

    ``global_best`` and ``iteration_fitness`` compare objective values by their
    ratio, smaller magnitude over larger magnitude. It is always between 0 and
    1, also for negative values (two values of opposite sign give 0). But it
    depends on where zero is: adding a constant to the objective changes the
    run, which no other method does.

    Attributes
    ----------
    method : str
        Name of the method, see the tables (default ``"constant"``).
    weight : float, optional
        The constant weight.
    w_start, w_end : float, optional
        Weight at the start and at the end of the run. ``w_start < w_end``
        gives an increasing weight.
    w_min, w_max : float, optional
        Smallest and largest weight. For ``exponential_regulated`` they only
        enter the formula, the weight does not stay between them.
    d1, d2 : float, optional
        Shift and speed of the ``exponential_regulated`` decrease.
    k : int, optional
        ``oscillating`` runs through k + 1.5 waves.
    oscillating_fraction : float, optional
        Part of the run that oscillates. After it the weight stays at ``w_min``.
    offset : float, optional
        Largest weight of ``global_best``.
    w_initial : float, optional
        Weight of ``iteration_fitness`` without its two corrections.
    alpha, beta : float, optional
        ``iteration_fitness``: how much a particle's fast improvement lowers its
        weight, and how much a gathered swarm raises it.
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
    """Turn the ``inertia`` argument of ``gfo.pso`` into the C++ settings.

    C++ fills in the defaults and checks the values when the run starts.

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
        If ``inertia`` is neither, or one of its values is not a number.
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
