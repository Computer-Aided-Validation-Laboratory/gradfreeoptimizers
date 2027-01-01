"""gfo: gradient-free optimizers written in C++, with a Python interface.

Quick start::

    import gfo

    # The objective gets an array of points, shape (n, d), and returns the n
    # values. It is called once per iteration.
    problem = gfo.problems.Rastrigin()
    result = gfo.pso(problem.evaluate, problem.lo, problem.hi, d=10)

    print(result.best_val, result.best_pos)

A run uses one core by default. ``parallel`` spreads it over several cores,
which is worthwhile for large swarms and expensive objectives. The result does
not change::

    result = gfo.pso(
        problem.evaluate, problem.lo, problem.hi, d=10,
        parallel=gfo.ParallelSettings(),  # All physical cores.
    )

Contents:

- ``gfo.pso``: the particle swarm optimizer.
- ``gfo.InertiaSettings``: methods that vary the inertia weight during a run.
- ``gfo.LearningSettings``: which best positions attract the particles
  (standard PSO, CLPSO, ECLPSO or DLS).
- ``gfo.MultiSwarmSettings``: several swarms that solve the problem together (CPSO).
- ``gfo.ParallelSettings``: number of processes and threads of a run.
- ``gfo.problems``: Python example problems (numpy, vectorized).
- ``gfo.cpp_problems``: the same problems in C++. Pass the problem itself to
  ``gfo.pso``.
- ``gfo.post``: plots and animations of saved optimizer runs. Import it with
  ``from gfo import post`` (it pulls in matplotlib).
- ``gfo.PSOSettings``, ``gfo.PSOResult``, ``gfo.PSODiagnostics``: the C++
  types.
- ``gfo.OPENMP``, ``gfo.MAX_THREADS``: whether the extension was built with
  OpenMP, and the number of threads it can use.

The C++ extension is built with ``python scripts/build.py``.
"""

try:
    from gfo import _pso
except ImportError as exc:
    raise ImportError(
        "The C++ extension gfo._pso is not built, or was built for another "
        "Python. Build it with: python scripts/build.py"
    ) from exc

from gfo import problems
from gfo.inertia_settings import InertiaSettings
from gfo.learning_settings import LearningSettings
from gfo.multi_swarm_settings import MultiSwarmSettings
from gfo.optimizer import CppProblem, pso
from gfo.parallel_settings import ParallelSettings

__version__ = "0.1.0"

cpp_problems = _pso.problems
PSOSettings = _pso.PSOSettings
PSOResult = _pso.PSOResult
PSODiagnostics = _pso.PSODiagnostics
OPENMP: bool = _pso.openmp
MAX_THREADS: int = _pso.max_threads

__all__ = [
    "MAX_THREADS",
    "OPENMP",
    "CppProblem",
    "InertiaSettings",
    "LearningSettings",
    "MultiSwarmSettings",
    "PSODiagnostics",
    "PSOResult",
    "PSOSettings",
    "ParallelSettings",
    "cpp_problems",
    "problems",
    "pso",
]
