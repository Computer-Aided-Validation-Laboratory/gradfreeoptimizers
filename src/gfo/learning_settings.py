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

import warnings
from dataclasses import dataclass, fields, replace
from typing import Literal

from gfo import _pso

LearningMethod = Literal[
    "standard", "comprehensive", "enhanced_comprehensive", "dimensional"
]

# Makes the warning point to the line that calls gfo.pso: past
# replace_disabled_eclpso, build_cpp_learning and gfo.pso itself.
WARNING_STACK_LEVEL = 4


@dataclass(slots=True)
class LearningSettings:
    """Learning method, with its parameters.

    Parameters left at ``None`` get the default of the method. Setting a
    parameter that the method does not use is an error. The default,
    ``gfo.LearningSettings()``, is the standard PSO.

    ==========================  =============================================
    ``method``                  settings (defaults)
    ==========================  =============================================
    ``standard``                none. Personal best and global best.
    ``comprehensive``           ``refreshing_gap`` (7), ``pc_min`` (0.05),
                                ``pc_max`` (0.5). CLPSO: a mix of personal
                                bests, in every dimension from one particle.
                                No global best.
    ``enhanced_comprehensive``  ``refreshing_gap`` (7), ``pc_min`` (0.05),
                                ``exploit_ratio`` (0.002), ``exploit_bound``
                                (off).
                                Part 1: ``perturbation`` (True),
                                ``perturbation_inertia`` (0.5),
                                ``perturbation_std`` (0.65).
                                Part 2: ``ranked_probabilities`` (True),
                                ``pc_max_start`` (0.3), ``pc_max_end`` (0.75),
                                or ``pc_max`` (0.5) without part 2.
                                ECLPSO: CLPSO with two additions.
    ``dimensional``             ``share_trials`` (True). DLS: an improved
                                personal best, and the global best.
    ==========================  =============================================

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

    ECLPSO (enhanced CLPSO, Yu and Zhang 2014) makes CLPSO more precise. A
    dimension is exploited while the personal bests of all particles lie close
    together in it.

    - Part 1, the perturbation: in exploited dimensions, particles search
      randomly around the middle of the personal bests.
    - Part 2, ranked probabilities: particles with a good personal best learn
      less from others. The more dimensions have been exploited, the more the
      others learn.

    Each part can be switched off, and its parameters are then an error. With
    both parts off, the run is a CLPSO run, and ``gfo.pso`` warns about it.

    DLS (dimensional learning strategy, Xu et al. 2019) improves the personal
    bests before particles learn from them. When a particle has found a new
    personal best, it tries the coordinate of the global best in one dimension
    after the other, and keeps those that give a better value. These trials cost
    up to ``d`` more evaluations per particle and iteration. A trial that is
    better than the global best becomes the new global best, unless
    ``share_trials`` is switched off.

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
    perturbation : bool, optional
        Switch for part 1 of ECLPSO.
    perturbation_inertia : float, optional
        Inertia weight in exploited dimensions, whatever ``inertia`` is.
    perturbation_std : float, optional
        Strength of the perturbation: standard deviation of its random
        coefficient, which has the mean 1.
    ranked_probabilities : bool, optional
        Switch for part 2 of ECLPSO.
    pc_max_start, pc_max_end : float, optional
        With ranked probabilities, the probability of the worst particle: while
        no dimension has been exploited, and once all of them have.
    exploit_ratio : float, optional
        A dimension is exploited while the interval of all personal bests is at
        most this fraction of the search range. The ECLPSO paper uses 0.01, which
        can get stuck if the range is wide compared to the distance between
        local minima.
    exploit_bound : float, optional
        Additional limit for the width of the interval, in the units of the
        problem. The ECLPSO paper uses 2. Off by default, because the run would
        otherwise depend on the units.
    share_trials : bool, optional
        With DLS, let a trial that is better than the global best replace it, so
        that it attracts the whole swarm. On by default. When it is off, only the
        particle that found the trial uses it. The best trial counts for
        ``best_val``, ``best_pos`` and ``loss_history`` in both cases.
    """

    method: LearningMethod = "standard"
    refreshing_gap: int | None = None
    pc_min: float | None = None
    pc_max: float | None = None
    perturbation: bool | None = None
    perturbation_inertia: float | None = None
    perturbation_std: float | None = None
    ranked_probabilities: bool | None = None
    pc_max_start: float | None = None
    pc_max_end: float | None = None
    exploit_ratio: float | None = None
    exploit_bound: float | None = None
    share_trials: bool | None = None


def replace_disabled_eclpso(learning: LearningSettings) -> LearningSettings:
    """Replace ECLPSO by CLPSO, with a warning, if both of its parts are off.

    The two runs are the same, but CLPSO skips the additional calculations.

    Inputs
    ------
    learning : LearningSettings
        The settings given by the user.

    Returns
    -------
    LearningSettings
        The settings to run with.
    """
    is_disabled: bool = (
        learning.method == "enhanced_comprehensive"
        and learning.perturbation is not None
        and learning.ranked_probabilities is not None
        and not learning.perturbation
        and not learning.ranked_probabilities
    )
    if not is_disabled:
        return learning
    warnings.warn(
        "Both ECLPSO parts are turned off, running CLPSO instead.",
        stacklevel=WARNING_STACK_LEVEL,
    )
    return replace(
        learning, method="comprehensive", perturbation=None, ranked_probabilities=None
    )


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
    learning = replace_disabled_eclpso(learning)
    settings = _pso.LearningSettings(learning.method)
    for field in fields(learning):
        value = getattr(learning, field.name)
        if field.name == "method" or value is None:
            continue
        if isinstance(value, str):
            raise TypeError(f"Learning: {field.name} must be a number, got {value!r}")
        setattr(settings, field.name, float(value))
    return settings
