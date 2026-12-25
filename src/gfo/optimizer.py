"""
optimizer.py
Python interface to the C++ particle swarm optimizer.

``gfo.pso`` picks the evaluation mode from the objective it is given:

- A Python callable: it is called once per iteration with the whole swarm,
  points of shape (n, d), and returns the n values. The swarm update in
  between runs in C++. With ``vectorized=False`` it takes a
  single point of shape (d,) and is called once per particle.
- A built-in problem of ``gfo.cpp_problems``: the whole run stays in C++.

A run is serial unless it gets ``parallel=``, a ``gfo.ParallelSettings``
configured before the call (see gfo/parallel_settings.py). For the same seed
and settings every mode and parallel setting visits exactly the same points.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from gfo import _pso
from gfo.constants.pso_defaults import (
    DEFAULT_ACCELERATION,
    DEFAULT_INERTIA,
    DEFAULT_INITIAL_VELOCITY_RATE,
    DEFAULT_ITERATIONS,
    DEFAULT_MAX_VELOCITY_RATE,
    DEFAULT_OPTIMIZER_DIR,
    DEFAULT_PARTICLES,
    DEFAULT_SEED,
)
from gfo.inertia_settings import InertiaSettings, build_cpp_inertia
from gfo.learning_settings import LearningSettings, build_cpp_learning
from gfo.parallel_settings import (
    ParallelLayout,
    ParallelSettings,
    calc_parallel_layout,
)
from gfo.workers import run_pso_with_workers

# Loading the C++ problems. This is done using the union operator.
CppProblem = (
    _pso.problems.Sphere
    | _pso.problems.Ellipsoid
    | _pso.problems.Rosenbrock
    | _pso.problems.Rastrigin
    | _pso.problems.Ackley
    | _pso.problems.Griewank
    | _pso.problems.Schwefel
)

# Specifying the bounds and objective types. Bounds can be a scalar, a sequence of
# floats.
Bounds = float | Sequence[float] | np.ndarray
BatchObjective = Callable[[np.ndarray], np.ndarray]
PointObjective = Callable[[np.ndarray], float]


def validate_integer(value: int, label: str, minimum: int) -> int:
    """
    Return ``value`` as an int, raising if it is not an integer >= minimum.

    Raises
    ------
    ValueError
        If ``value`` is a bool, not a whole number, or below ``minimum``.
    """

    # Raise required value errors if the type is not int.
    is_bool: bool = isinstance(value, bool)
    if is_bool or int(value) != value or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def pso(
    objective: BatchObjective | PointObjective | CppProblem,
    lo: Bounds,
    hi: Bounds,
    *,
    d: int | None = None,
    n_particles: int = DEFAULT_PARTICLES,
    iterations: int = DEFAULT_ITERATIONS,
    inertia: float | InertiaSettings = DEFAULT_INERTIA,
    learning: LearningSettings | None = None,
    acceleration1: float = DEFAULT_ACCELERATION,
    acceleration2: float = DEFAULT_ACCELERATION,
    max_velocity_rate: float = DEFAULT_MAX_VELOCITY_RATE,
    initial_velocity_rate: float = DEFAULT_INITIAL_VELOCITY_RATE,
    seed: int = DEFAULT_SEED,
    vectorized: bool = True,
    parallel: ParallelSettings | None = None,
    verbose: bool = False,
    verbose_interval: int = 1,
    diagnostics: bool = False,
    diagnostics_interval: int = 0,
    run_dir: str | Path | None = None,
    optimizer_dir: str = DEFAULT_OPTIMIZER_DIR,
    save_loss: bool = False,
    save_history: bool = False,
) -> _pso.PSOResult:
    """
    Minimize ``objective`` with the C++ particle swarm optimizer.

    The problem is rescaled according to bounds and the search is in the unit
    hypercube [0, 1]^d : bounds and objective must use one consistent system of
    units.

    Inputs
    ------
    objective : callable or C++ problem
        A Python callable. By default it is vectorized: it gets points of
        shape (n, d), one row per particle in physical coordinates, and
        returns the n values, shape (n,). With ``vectorized=False`` it gets
        one point of shape (d,) and returns a float. The points passed to it
        are a fresh array every call. A problem of ``gfo.cpp_problems`` also
        works, and runs fully in C++.
    lo, hi : float or sequence of float
        Lower and upper bounds. A scalar applies to every dimension, a
        sequence has one entry per dimension. Every problem in
        ``gfo.problems`` and ``gfo.cpp_problems`` has default bounds in its
        ``lo`` and ``hi`` attributes.
    d : int, optional
        Number of dimensions. Needed when both bounds are scalars, otherwise
        inferred from the bounds.
    n_particles : int
        Swarm size.
    iterations : int
        Self explanatory.
    inertia : float or InertiaSettings
        Inertia weight, the factor on a particle's previous velocity. A number
        keeps it constant (default: the Clerc-Kennedy constriction value). To
        change it during the run, configure a method before the call::

            inertia_settings = gfo.InertiaSettings("linear", w_start=0.9)
            gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

        See ``gfo.InertiaSettings`` for all methods.
    learning : LearningSettings, optional
        Which bests a particle is pulled towards. Its own and the global best if
        not given (the standard PSO). For CLPSO, which gets stuck in local
        minima less often::

            learning_settings = gfo.LearningSettings("comprehensive")
            gfo.pso(objective, lo, hi, d=10, learning=learning_settings)

        See ``gfo.LearningSettings`` for all methods.
    acceleration1, acceleration2 : float
        Cognitive and social coefficients (defaults: Clerc-Kennedy constriction
        values). CLPSO only uses ``acceleration1``.
    max_velocity_rate : float
        Velocity clamp as a fraction of the domain width. This is important to
        specify properly otherwise the swarm can blow up very quickly!
    initial_velocity_rate : float
        Initial velocities are uniform in ``[-rate, rate]`` (fraction of the
        domain width). 0 starts the swarm at rest.
    seed : int
        Seed. The whole run is one random stream (wyrand) started from it:
        the same seed gives the same run, on any thread count.
    vectorized : bool
        Whether a Python objective takes the whole swarm (True) or one point
        (False). Must be True for a C++ problem.
    parallel : ParallelSettings, optional
        Run on several cores; serial (one core) if not given. Configure it
        before the call, then pass it in::

            parallel_settings = gfo.ParallelSettings(workers=8)
            gfo.pso(objective, lo, hi, d=10, parallel=parallel_settings)

        ``gfo.ParallelSettings()`` uses every physical core, see its
        documentation for the options. Worth it for many particles or an
        expensive objective. Same results as a serial run, as long as a
        point's value does not depend on the other points in the call.

        With more than one worker, a vectorized objective gets a group of
        points per call, shape (group, d), instead of the whole swarm. Every
        worker gets its own copy of the objective. If the objective uses
        something that cannot be copied, like an open file, move it to its
        own module, which the workers import. Console output and saved files
        are not available yet.
    verbose : bool
        Print a start and end summary and a line every ``verbose_interval``
        iterations.
    verbose_interval : int
        Iterations between verbose lines.
    diagnostics : bool
        Time every section of the loop and print a breakdown (objective,
        particle update, bookkeeping, output) every ``diagnostics_interval``
        iterations and at the end.
    diagnostics_interval : int
        Iterations between diagnostics lines, 0 = about 10 lines per run.
    run_dir : str or Path, optional
        Folder the optimizer folder is created in (default: current folder).
    optimizer_dir : str
        Name of the optimizer folder inside ``run_dir``.
    save_loss : bool
        Save the global best of every iteration to ``loss.csv``.
    save_history : bool
        Save every particle of every iteration to ``history.csv`` (columns
        iteration, particle, x0 ... x{d-1}, f) and the bounds to
        ``domain.csv`` (read by ``gfo.post``), for any d. Performance:
        the file has ``n_particles * iterations`` rows of d + 3 numbers
        written as text, so large runs get slow and big. Measured: 500
        particles, d = 50, 200 iterations writes 72 MB and takes 12 s,
        against 0.08 s without the history (about 360 MB and a minute for
        1000 iterations). Keep it off for benchmarks.

    Returns
    -------
    gfo.PSOResult
        ``best_pos`` (shape (d,), physical coordinates), ``best_val``,
        ``loss_history`` (shape (iterations,), global best after every
        iteration), ``inertia_history`` (shape (iterations,), inertia weight of
        every iteration, NaN for iteration 0, which has no velocity update; None
        if every particle has its own weight), ``evaluations`` and
        ``diagnostics`` (timings in seconds).

    Raises
    ------
    TypeError
        If ``objective`` is neither callable nor a C++ problem, a Python
        objective returns something that is not numbers, ``inertia`` is
        neither a number nor a ``gfo.InertiaSettings``, or ``learning`` is not a
        ``gfo.LearningSettings``.
    ValueError
        If a setting is invalid, the bounds do not match ``d``, ``lo >= hi``
        in some dimension, or a vectorized objective returns the wrong number
        of values.
    """

    # Check if we are working with a CPP sample problem or anything callable.
    is_cpp_problem: bool = isinstance(objective, CppProblem)
    if not is_cpp_problem and not callable(objective):
        raise TypeError(
            "objective must be callable or a gfo.cpp_problems problem, "
            f"got {type(objective).__name__}"
        )
    if is_cpp_problem and not vectorized:
        raise ValueError(
            "vectorized=False only applies to Python objectives, Don't use it "
            "with a C++ problem!"
        )

    # How the cores are used. None: one core.
    layout: ParallelLayout | None = None
    if parallel is not None:
        layout = calc_parallel_layout(
            parallel, is_cpp_problem=is_cpp_problem, vectorized=vectorized
        )
    uses_workers: bool = layout is not None and layout.workers > 1
    has_output: bool = verbose or diagnostics or save_loss or save_history
    if uses_workers and has_output:
        raise ValueError(
            "Worker processes do not support verbose, diagnostics, save_loss "
            "or save_history yet"
        )

    # lo_array, hi_array: shape=(1,) for a scalar bound, (d,) otherwise.
    lo_array: np.ndarray = np.atleast_1d(np.asarray(lo, dtype=float))
    hi_array: np.ndarray = np.atleast_1d(np.asarray(hi, dtype=float))
    if d is None:
        is_lo_scalar: bool = lo_array.size == 1
        is_hi_scalar: bool = hi_array.size == 1
        if is_lo_scalar and is_hi_scalar:
            raise ValueError("Pass d, it cannot be inferred from scalar bounds")
        dims: int = hi_array.size if is_lo_scalar else lo_array.size
    else:
        dims = validate_integer(d, "d", minimum=1)

    # Loop over the bounds and check if they are valid. If not, raise a ValueError.
    for label, bound in (("lo", lo_array), ("hi", hi_array)):
        is_valid_size: bool = bound.size in (1, dims)
        if bound.ndim != 1 or not is_valid_size:
            raise ValueError(
                f"{label} must be a number or a sequence of d = {dims} numbers, "
                f"got shape {bound.shape}"
            )

    # Type hinting the lists for the C++ interface. They are always of length d, even
    # if the bounds are scalars.
    lo_list: list[float] = np.broadcast_to(lo_array, (dims,)).tolist()
    hi_list: list[float] = np.broadcast_to(hi_array, (dims,)).tolist()

    # Interface with the C++ optimizer while validating the inputs.
    settings = _pso.PSOSettings()
    settings.particles = validate_integer(n_particles, "n_particles", minimum=1)
    settings.iterations = validate_integer(iterations, "iterations", minimum=0)
    settings.seed = validate_integer(seed, "seed", minimum=0)
    # Threads of this process. Worker processes get their own thread count, see
    # run_pso_with_workers.
    threads: int = 1
    if layout is not None and not uses_workers:
        threads = layout.threads_per_worker
    if threads > 1:
        settings.backend = _pso.PSOBackend.CPU_PARALLEL
        settings.threads = threads
    settings.verbose_interval = validate_integer(
        verbose_interval, "verbose_interval", minimum=1
    )
    settings.diagnostics_interval = validate_integer(
        diagnostics_interval, "diagnostics_interval", minimum=0
    )
    settings.inertia = build_cpp_inertia(inertia)
    if learning is not None:
        settings.learning = build_cpp_learning(learning)
    settings.acceleration1 = float(acceleration1)
    settings.acceleration2 = float(acceleration2)
    settings.max_velocity_rate = float(max_velocity_rate)
    settings.initial_velocity_rate = float(initial_velocity_rate)
    settings.verbose = bool(verbose)
    settings.diagnostics = bool(diagnostics)
    settings.run_dir = "" if run_dir is None else str(Path(run_dir))
    settings.optimizer_dir = str(optimizer_dir)
    settings.save_loss = bool(save_loss)
    settings.save_history = bool(save_history)

    # Run the optimizer for C++ problems or vectorized objectives. This is easier to do.
    if is_cpp_problem:
        return _pso.optimize_problem(objective, dims, lo_list, hi_list, settings)
    if uses_workers:
        return run_pso_with_workers(
            objective,
            dims,
            lo_list,
            hi_list,
            settings,
            layout.workers,
            layout.threads_per_worker,
            layout.groups_per_worker,
            vectorized=vectorized,
        )
    if vectorized:
        return _pso.optimize_python_objective(
            objective, dims, lo_list, hi_list, settings
        )

    # Helper function for the non-vectorized case. It evaluates the objective one row
    # at a time.
    def evaluate_rows(points: np.ndarray) -> np.ndarray:
        """Call the one-point objective on every row of ``points``, shape
        (n, d), and return the n values. The engine only calls batches."""
        values: np.ndarray = np.empty(points.shape[0])
        for ii in range(points.shape[0]):
            values[ii] = objective(points[ii])
        return values

    return _pso.optimize_python_objective(
        evaluate_rows, dims, lo_list, hi_list, settings
    )
