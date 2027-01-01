"""Python interface of the C++ particle swarm optimizer.

``gfo.pso`` accepts three kinds of objectives:

- Vectorized Python function (default): called once per iteration with all
  points, shape (n, d), and returns the n values. With several swarms, once per
  swarm.
- Python function of one point (``vectorized=False``): called once per
  particle with a point of shape (d,).
- Problem from ``gfo.cpp_problems``: evaluated in C++, without calling Python.

The algorithm itself always runs in C++. The kind of objective and the
``parallel`` setting do not change the points that are visited, for the same
seed and settings.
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
from gfo.multi_swarm_settings import MultiSwarmSettings, build_cpp_multi_swarm
from gfo.parallel_settings import (
    ParallelLayout,
    ParallelSettings,
    calc_parallel_layout,
)
from gfo.workers import run_pso_with_workers

# The built-in C++ problems, as a union type that also works with isinstance.
CppProblem = (
    _pso.problems.Sphere
    | _pso.problems.Ellipsoid
    | _pso.problems.Rosenbrock
    | _pso.problems.Rastrigin
    | _pso.problems.Ackley
    | _pso.problems.Griewank
    | _pso.problems.Schwefel
)

# A bound is one number for all dimensions, or one number per dimension.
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

    # bool is a subclass of int in Python, so it has to be excluded explicitly.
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
    multiswarm: MultiSwarmSettings | None = None,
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
    Minimize ``objective`` with particle swarm optimization.

    Internally the search space is scaled to the unit hypercube [0, 1]^d. The
    objective always gets points in the units of ``lo`` and ``hi``.

    Inputs
    ------
    objective : callable or C++ problem
        Function to minimize. By default it is vectorized: it gets an array of
        points, shape (n, d), one row per particle, and returns the n values,
        shape (n,). With ``vectorized=False`` it gets one point, shape (d,), and
        returns a float. The function may modify the array it gets. Problems
        from ``gfo.cpp_problems`` are passed directly and run fully in C++.
    lo, hi : float or sequence of float
        Lower and upper bounds: one number for all dimensions, or one number
        per dimension. The example problems have default bounds in their ``lo``
        and ``hi`` attributes.
    d : int, optional
        Number of dimensions. Can be omitted if ``lo`` or ``hi`` has one number
        per dimension.
    n_particles : int
        Number of particles. With several swarms (``multiswarm``), of each swarm.
    iterations : int
        Number of iterations. Each one evaluates every particle of every swarm
        once.
    inertia : float or InertiaSettings
        Inertia weight, the factor on a particle's previous velocity. A number
        gives a constant weight (default: 0.729, the constriction value of Clerc
        and Kennedy). Other methods vary it during the run, see
        ``gfo.InertiaSettings``::

            inertia_settings = gfo.InertiaSettings("linear", w_start=0.9)
            gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

    learning : LearningSettings, optional
        Which best positions attract a particle. Default: its personal best and
        the global best (standard PSO). See ``gfo.LearningSettings`` for the
        alternatives (CLPSO, ECLPSO, DLS), such as CLPSO for problems with many
        local minima::

            learning_settings = gfo.LearningSettings("comprehensive")
            gfo.pso(objective, lo, hi, d=10, learning=learning_settings)

    multiswarm : MultiSwarmSettings, optional
        Several swarms that solve the problem together. Default: a single swarm.
        See ``gfo.MultiSwarmSettings``, for example six swarms that each
        optimize five of the 30 dimensions (CPSO-S_K)::

            multi_swarm_settings = gfo.MultiSwarmSettings("cooperative", n_swarms=6)
            gfo.pso(objective, lo, hi, d=30, multiswarm=multi_swarm_settings)

    acceleration1, acceleration2 : float
        Strength of the attraction to the personal best (cognitive) and to the
        global best (social). The defaults are the constriction values of Clerc
        and Kennedy. CLPSO and ECLPSO only use ``acceleration1``.
    max_velocity_rate : float
        Largest velocity in each dimension, as a fraction of the domain width
        per iteration. Values that are too large can keep the swarm from
        converging.
    initial_velocity_rate : float
        Initial velocities are uniform on ``[-rate, rate)``, as a fraction of
        the domain width. With 0 the swarm starts at rest.
    seed : int
        Seed of all random numbers. The same seed and settings give the same
        run, on any number of cores.
    vectorized : bool
        Whether a Python objective takes many points per call (True) or one
        point (False). Must be True for a C++ problem.
    parallel : ParallelSettings, optional
        Processes and threads to use, see ``gfo.ParallelSettings``. Default: one
        core. Worthwhile for large swarms and expensive objectives::

            parallel_settings = gfo.ParallelSettings(workers=8)
            gfo.pso(objective, lo, hi, d=10, parallel=parallel_settings)

        With several worker processes:

        - A vectorized objective gets only a part of the swarm in each call.
          The value of a point must not depend on the other points in the call.
        - Every process works on its own copy of the objective. Changes the
          objective makes to variables are not visible in the main program.
        - Objects that cannot be copied, like open files, must be created in a
          separate module that the objective imports.
        - Console output and output files are not supported.
    verbose : bool
        Print a summary at the start and end, and progress lines.
    verbose_interval : int
        Iterations between two progress lines.
    diagnostics : bool
        Measure how long each part of the loop takes (objective, particle
        update, bookkeeping, output), and print the times during and after the
        run.
    diagnostics_interval : int
        Iterations between two diagnostics lines. 0: about 10 lines per run.
    run_dir : str or Path, optional
        Folder for the output of the run (default: current folder).
    optimizer_dir : str
        Subfolder of ``run_dir`` for the files of the optimizer.
    save_loss : bool
        Write the best value found so far, for every iteration, to ``loss.csv``.
    save_history : bool
        Write the points that the particles moved to, to ``history.csv``
        (columns iteration, particle, x0 ... x{d-1}, f), and the bounds to
        ``domain.csv``. ``gfo.post`` makes figures from these files. The trials
        of DLS are not included. The file has
        ``n_particles * iterations`` rows per swarm, so long runs become much slower and
        produce large files: 500 particles, 50 dimensions and 200 iterations
        give about 72 MB.

    Returns
    -------
    gfo.PSOResult
        Attributes:

        - ``best_pos``: best position found, shape (d,).
        - ``best_val``: objective value at ``best_pos``.
        - ``loss_history``: best value found after every iteration, shape
          (iterations,).
        - ``inertia_history``: inertia weight of every iteration, shape
          (iterations,). NaN for iteration 0, which has no velocity update.
          None for methods with a separate weight for each particle or swarm.
        - ``evaluations``: number of evaluated points, including the trials of
          DLS.
        - ``diagnostics``: timings in seconds.

    Raises
    ------
    TypeError
        If ``objective`` is neither callable nor a C++ problem, a Python
        objective returns something that is not numbers, ``inertia`` is
        neither a number nor a ``gfo.InertiaSettings``, ``learning`` is not a
        ``gfo.LearningSettings``, or ``multiswarm`` is not a
        ``gfo.MultiSwarmSettings``.
    ValueError
        If a setting is invalid, the bounds do not match ``d``, ``lo >= hi``
        in some dimension, or a vectorized objective returns the wrong number
        of values.
    """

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

    # Number of processes and threads. None: one core.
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

    for label, bound in (("lo", lo_array), ("hi", hi_array)):
        is_valid_size: bool = bound.size in (1, dims)
        if bound.ndim != 1 or not is_valid_size:
            raise ValueError(
                f"{label} must be a number or a sequence of d = {dims} numbers, "
                f"got shape {bound.shape}"
            )

    # C++ expects one number per dimension, so repeat scalar bounds.
    lo_list: list[float] = np.broadcast_to(lo_array, (dims,)).tolist()
    hi_list: list[float] = np.broadcast_to(hi_array, (dims,)).tolist()

    # Copy everything to the C++ settings. C++ checks the remaining values.
    settings = _pso.PSOSettings()
    settings.particles = validate_integer(n_particles, "n_particles", minimum=1)
    settings.iterations = validate_integer(iterations, "iterations", minimum=0)
    settings.seed = validate_integer(seed, "seed", minimum=0)
    # Threads of this process (default 1). The threads of worker processes are
    # passed to run_pso_with_workers instead.
    if layout is not None and not uses_workers:
        settings.threads = layout.threads_per_worker
    settings.verbose_interval = validate_integer(
        verbose_interval, "verbose_interval", minimum=1
    )
    settings.diagnostics_interval = validate_integer(
        diagnostics_interval, "diagnostics_interval", minimum=0
    )
    settings.inertia = build_cpp_inertia(inertia)
    if learning is not None:
        settings.learning = build_cpp_learning(learning)
    if multiswarm is not None:
        settings.multi_swarm = build_cpp_multi_swarm(multiswarm)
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

    # Start the run with the function for this kind of objective.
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

    # C++ only calls vectorized objectives, so wrap an objective that takes one point.
    def evaluate_rows(points: np.ndarray) -> np.ndarray:
        """Evaluate the objective at every row of ``points``, shape (n, d)."""
        values: np.ndarray = np.empty(points.shape[0])
        for ii in range(points.shape[0]):
            values[ii] = objective(points[ii])
        return values

    return _pso.optimize_python_objective(
        evaluate_rows, dims, lo_list, hi_list, settings
    )
