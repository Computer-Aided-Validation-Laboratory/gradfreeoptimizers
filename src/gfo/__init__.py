"""gfo: C++ powered gradient free optimizers with a Python interface.

Quick start::

    import gfo

    # Python objective: called once per iteration with the whole swarm,
    # points of shape (n, d), and returns the n values.
    problem = gfo.problems.Rastrigin()
    result = gfo.pso(problem.evaluate, problem.lo, problem.hi, d=10)

    print(result.best_val, result.best_pos)

A run is serial by default. To use several cores, configure the parallel part
first, then pass it in. The result is the same as the serial one::

    parallel_settings = gfo.ParallelSettings()  # Every physical core.
    result = gfo.pso(
        problem.evaluate, problem.lo, problem.hi, d=10,
        parallel=parallel_settings,
    )

This pays off for many particles or an expensive objective.

Contents:

- ``gfo.pso``: the particle swarm optimizer.
- ``gfo.InertiaSettings``: how the inertia weight changes during a run.
- ``gfo.LearningSettings``: what a particle learns from (standard or CLPSO).
- ``gfo.ParallelSettings``: how a run uses several cores.
- ``gfo.problems``: Python example problems (numpy, vectorized).
- ``gfo.cpp_problems``: the same problems in C++, passed to ``gfo.pso`` directly.
- ``gfo.post``: plots and animations of saved optimizer runs. Import it with
  ``from gfo import post`` (it pulls in matplotlib).
- ``gfo.PSOSettings``, ``gfo.PSOResult``, ``gfo.PSODiagnostics``: the C++
  types.
- ``gfo.OPENMP``, ``gfo.MAX_THREADS``: how the extension was built.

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
    "PSODiagnostics",
    "PSOResult",
    "PSOSettings",
    "ParallelSettings",
    "cpp_problems",
    "problems",
    "pso",
]
