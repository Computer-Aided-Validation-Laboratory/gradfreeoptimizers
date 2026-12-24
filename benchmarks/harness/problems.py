"""The benchmark problems, and the checks that their versions agree.

A problem can exist in up to three versions, and a setup uses the one its
library can call:

- Python (numpy, vectorized): ``gfo.problems`` and ``CurveFit``. Used by every
  setup with a Python objective, of every library.
- gfo's C++ twin (``gfo.cpp_problems``): used by gfo's C++ setups.
- pygmo's built-in C++ problem: used by pygmo's C++ setups. pygmo's problems
  are unshifted and have fixed bounds, so the C++ group uses unshifted problems
  with pygmo's bounds for gfo too.

Before a benchmark, ``check_problem_versions`` evaluates the versions on the
same random points and checks every known minimum.
"""

from dataclasses import dataclass

import numpy as np

import gfo
from harness.constants import (
    CONSISTENCY_DIMS,
    CONSISTENCY_POINTS,
    CONSISTENCY_RTOL,
    CURVE_FIT_DATA_POINTS,
    CURVE_FIT_HI,
    CURVE_FIT_LO,
    OPTIMUM_ATOL,
    PYGMO_BOUNDS,
    PYGMO_TWINS,
    SEED_BASE,
)
from harness.settings import calc_swarm_size

CURVE_FIT = "CurveFit"


class CurveFit:
    """Fit a sum of d/2 exponentials to 1000 data points. Python only.

    f(a, b) = mean over t_j of (sum_k a_k exp(-b_k t_j) - y_j)^2, with the
    amplitudes a = x[:d/2], the rates b = x[d/2:] and t_j evenly spaced in
    [0, 1]. The data y comes from x* = d evenly spaced values in [-1, 2], so the
    minimum is f(x*) = 0. A least-squares model fit, with a cost per point a
    few hundred times that of the example problems, and temporary arrays of
    8 KB per point.

    Attributes
    ----------
    t : np.ndarray
        Sample times, shape (CURVE_FIT_DATA_POINTS,).
    data : dict of int to np.ndarray
        The data of every dimension used so far, made on first use.
    """

    __slots__ = ("t", "data")
    name = CURVE_FIT
    f_opt = 0.0
    lo = CURVE_FIT_LO
    hi = CURVE_FIT_HI

    def __init__(self) -> None:
        self.t: np.ndarray = np.linspace(0.0, 1.0, CURVE_FIT_DATA_POINTS)
        self.data: dict[int, np.ndarray] = {}

    def calc_x_opt(self, d: int) -> np.ndarray:
        """Calculate the parameters the data was made from, shape (d,)."""
        if d % 2:
            raise ValueError(f"CurveFit needs an even dimension, got {d}")
        return np.linspace(-1.0, 2.0, d)

    def calc_model(self, points: np.ndarray) -> np.ndarray:
        """Calculate the model curve of every point, shape (n, data points)."""
        terms: int = points.shape[1] // 2
        total = np.zeros((points.shape[0], self.t.size))
        for k in range(terms):
            amplitude = points[:, k : k + 1]
            rate = points[:, terms + k : terms + k + 1]
            total += amplitude * np.exp(-rate * self.t)
        return total

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Evaluate every row of ``points``, shape (n, d). Returns shape (n,)."""
        if points.ndim != 2:
            raise ValueError("points must be two dimensional")
        d: int = points.shape[1]
        if d not in self.data:
            # Made with the same code as the model, so f(x*) is exactly 0.
            self.data[d] = self.calc_model(self.calc_x_opt(d)[np.newaxis, :])[0]
        return np.mean((self.calc_model(points) - self.data[d]) ** 2, axis=1)


@dataclass(slots=True)
class BenchmarkCase:
    """One (problem, d) with every version of the problem a setup may need.

    Attributes
    ----------
    name : str
        Problem name.
    d : int
        Dimensions.
    n : int
        Particles, ``calc_swarm_size(d)``.
    shifted : bool
        False for the unshifted problems of the C++ group.
    py_problem : object
        The Python version: ``evaluate(points)``, ``calc_x_opt(d)``.
    cpp_problem : gfo.CppProblem or None
        gfo's C++ twin, None if there is none.
    pygmo_name : str or None
        pygmo's built-in twin, only for unshifted problems.
    lo, hi : float
        Bounds in every dimension, the same for every setup.
    f_opt : float
        Known minimum.
    optimum_check : float
        f(x*) - f_opt of the Python version, should be about 0.
    """

    name: str
    d: int
    n: int
    shifted: bool
    py_problem: object
    cpp_problem: gfo.CppProblem | None
    pygmo_name: str | None
    lo: float
    hi: float
    f_opt: float
    optimum_check: float


def make_case(name: str, d: int, *, shifted: bool) -> BenchmarkCase:
    """Make every version of problem ``name`` in ``d`` dimensions.

    Inputs
    ------
    name : str
        An example problem (``gfo.problems.EXAMPLE_PROBLEMS``) or "CurveFit".
    d : int
        Dimensions.
    shifted : bool
        True: the problem's default shift and bounds. False: no shift and, if
        pygmo has the problem, pygmo's bounds.

    Returns
    -------
    BenchmarkCase
        The case, with the Python version's distance to its known minimum.
    """
    if name == CURVE_FIT:
        py_problem = CurveFit()
        cpp_problem = None
        pygmo_name = None
        lo, hi = CurveFit.lo, CurveFit.hi
    else:
        shift_option: dict[str, float] = {} if shifted else {"shift": 0.0}
        py_problem = gfo.problems.EXAMPLE_PROBLEMS[name](**shift_option)
        cpp_problem = getattr(gfo.cpp_problems, name)(**shift_option)
        pygmo_name = None if shifted else PYGMO_TWINS.get(name)
        lo, hi = py_problem.lo, py_problem.hi
        if pygmo_name is not None:
            lo, hi = PYGMO_BOUNDS[name]

    x_opt: np.ndarray = py_problem.calc_x_opt(d)[np.newaxis, :]
    optimum_check = float(py_problem.evaluate(x_opt)[0]) - py_problem.f_opt
    return BenchmarkCase(
        name=name,
        d=d,
        n=calc_swarm_size(d),
        shifted=shifted,
        py_problem=py_problem,
        cpp_problem=cpp_problem,
        pygmo_name=pygmo_name,
        lo=float(lo),
        hi=float(hi),
        f_opt=float(py_problem.f_opt),
        optimum_check=optimum_check,
    )


def calc_relative_difference(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate the largest difference, relative to max(1, |value|)."""
    scale: np.ndarray = np.maximum(1.0, np.abs(second))
    return float(np.max(np.abs(first - second) / scale))


def check_problem_versions(names: tuple[str, ...], *, shifted: bool) -> bool:
    """Check that every version of every problem agrees, and print the result.

    For each problem and each dimension in ``CONSISTENCY_DIMS``: the Python
    version, gfo's C++ twin and (unshifted only) pygmo's built-in problem are
    evaluated on the same random points, and must agree within
    ``CONSISTENCY_RTOL``. Every version must reach its known minimum within
    ``OPTIMUM_ATOL``, and pygmo's bounds must be the ones in ``PYGMO_BOUNDS``.

    Inputs
    ------
    names : tuple of str
        Problem names.
    shifted : bool
        Check the shifted (default) or the unshifted versions.

    Returns
    -------
    bool
        True if every check passed.
    """
    rng = np.random.default_rng(SEED_BASE)
    all_ok = True
    print("Checking that the versions of every problem agree...")
    for name in names:
        worst: float = 0.0
        optimum_ok = True
        bounds_ok = True
        for d in CONSISTENCY_DIMS:
            if name == CURVE_FIT and d % 2:
                continue
            case: BenchmarkCase = make_case(name, d, shifted=shifted)
            optimum_ok = optimum_ok and abs(case.optimum_check) < OPTIMUM_ATOL
            # points: shape=(CONSISTENCY_POINTS, d).
            points: np.ndarray = rng.uniform(case.lo, case.hi, (CONSISTENCY_POINTS, d))
            py_values: np.ndarray = case.py_problem.evaluate(points)
            if case.cpp_problem is not None:
                cpp_values: np.ndarray = case.cpp_problem.evaluate(points)
                worst = max(worst, calc_relative_difference(py_values, cpp_values))
                x_opt: np.ndarray = case.cpp_problem.calc_x_opt(d)[np.newaxis, :]
                cpp_optimum = float(case.cpp_problem.evaluate(x_opt)[0])
                optimum_ok = optimum_ok and abs(cpp_optimum - case.f_opt) < OPTIMUM_ATOL
            if case.pygmo_name is not None and d >= 2:
                import pygmo

                pygmo_problem = pygmo.problem(getattr(pygmo, case.pygmo_name)(d))
                pygmo_values = np.array([pygmo_problem.fitness(x)[0] for x in points])
                worst = max(worst, calc_relative_difference(py_values, pygmo_values))
                pygmo_lo, pygmo_hi = pygmo_problem.get_bounds()
                pygmo_bounds = (pygmo_lo[0], pygmo_hi[0])
                bounds_ok = bounds_ok and pygmo_bounds == (case.lo, case.hi)

        ok: bool = worst <= CONSISTENCY_RTOL and optimum_ok and bounds_ok
        all_ok = all_ok and ok
        print(
            f"  {name:<11} largest relative difference = {worst:.1e} | known "
            f"minimum {'ok' if optimum_ok else 'FAILED'} | bounds "
            f"{'ok' if bounds_ok else 'DIFFERENT'} | {'ok' if ok else 'MISMATCH'}"
        )
    return all_ok
