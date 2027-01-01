"""Settings for running several swarms that solve one problem together.

The standard PSO uses one swarm. Other methods are selected with a
``MultiSwarmSettings``::

    multi_swarm_settings = gfo.MultiSwarmSettings("cooperative", n_swarms=6)
    result = gfo.pso(objective, lo, hi, d=30, multiswarm=multi_swarm_settings)

Every multi-swarm method can be combined with every inertia and learning method.
The methods are implemented in C++ (src/pso/multi_swarm/), which also defines
their names and parameters. src/pso/multi_swarm/README.md has the algorithms and
advice on when to use which method.
"""

from dataclasses import dataclass
from typing import Literal

from gfo import _pso
from gfo.method_settings import build_cpp_settings

MultiSwarmMethod = Literal["single", "cooperative", "cooperative_hybrid"]


@dataclass(slots=True)
class MultiSwarmSettings:
    """Multi-swarm method, with its parameters.

    Setting a parameter that the method does not use is an error. The default,
    ``gfo.MultiSwarmSettings()``, is a single swarm.

    ======================  =================================================
    ``method``              settings (defaults)
    ======================  =================================================
    ``single``              none. One swarm with all dimensions.
    ``cooperative``         ``n_swarms`` (about 5 dimensions per swarm),
                            ``parallel_swarms`` (False).
                            CPSO-S_K: every swarm optimizes some of the
                            dimensions.
    ``cooperative_hybrid``  ``n_swarms`` (about 5 dimensions per swarm),
                            ``parallel_swarms`` (False).
                            CPSO-H_K: the same swarms, and one more with all
                            dimensions. They exchange their best points.
    ======================  =================================================

    Both cooperative methods are by van den Bergh and Engelbrecht (2004). They
    split the dimensions between ``n_swarms`` swarms, so that each one solves a
    smaller problem. To evaluate a particle, its missing dimensions are taken
    from the best positions of the other swarms. The swarms take turns, and each
    one already uses what the others have found.

    Swarms that take turns cannot be evaluated at the same time. With
    ``parallel_swarms=True`` all swarms move together instead: a vectorized
    objective gets the particles of all swarms in one call, and workers and
    threads share all of them. This is a different algorithm with different
    results, because the swarms only see what the others had found in the
    iteration before.

    Splitting works best if the dimensions hardly influence each other.
    Neighbouring dimensions end up in the same swarm, so put parameters that
    belong together next to each other. The hybrid is the safer choice if they
    do influence each other.

    ``n_particles`` counts per swarm. An iteration of ``cooperative`` therefore
    has ``n_swarms * n_particles`` evaluations, and one of
    ``cooperative_hybrid`` has ``(n_swarms + 1) * n_particles``. Compare runs
    with the same ``result.evaluations``, not with the same ``iterations``.

    Attributes
    ----------
    method : str
        Name of the method, see the table (default ``"single"``).
    n_swarms : int, optional
        Number of swarms that share the dimensions (K in the paper), from 1 to
        ``d``. If ``d`` cannot be divided equally, the first swarms get one
        dimension more. By default every swarm gets about 5 dimensions, and
        there are at least 2 swarms.
    parallel_swarms : bool, optional
        Whether all swarms move at the same time instead of taking turns
        (default False, as in the paper). An iteration then needs one more
        evaluation if several swarms have improved. The result still does not
        depend on the number of cores.
    """

    method: MultiSwarmMethod = "single"
    n_swarms: int | None = None
    parallel_swarms: bool | None = None


def build_cpp_multi_swarm(multiswarm: MultiSwarmSettings) -> _pso.MultiSwarmSettings:
    """Convert the ``multiswarm`` argument of ``gfo.pso`` to the C++ settings.

    Only types and the method name are checked here. The C++ optimizer checks
    the values and fills in the defaults when the run starts.

    Inputs
    ------
    multiswarm : MultiSwarmSettings
        The method and its parameters.

    Returns
    -------
    _pso.MultiSwarmSettings
        The same settings for the C++ engine.

    Raises
    ------
    TypeError
        If ``multiswarm`` is not a ``MultiSwarmSettings``, or its parameter is
        not a number.
    ValueError
        If there is no method with this name.
    """
    if not isinstance(multiswarm, MultiSwarmSettings):
        raise TypeError(
            "multiswarm must be a gfo.MultiSwarmSettings, for example "
            f'multiswarm=gfo.MultiSwarmSettings("cooperative"), got {multiswarm!r}'
        )
    return build_cpp_settings("multi-swarm", multiswarm, _pso.MultiSwarmSettings)
