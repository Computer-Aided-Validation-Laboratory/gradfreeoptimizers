"""What one benchmark invocation runs: ``BenchmarkSettings``."""

from dataclasses import dataclass

from harness.constants import (
    MIN_PARTICLES,
    PARTICLES_PER_DIMENSION,
    SEED_BASE,
    SUCCESS_TOLERANCE,
)

DEFAULT_ITERATIONS = 1000
DEFAULT_RUNS = 10
# CurveFit costs about 100 times more per point than the other problems.
DEFAULT_HEAVY_RUNS = 5
DEFAULT_DIMS = (2, 10, 30, 50)


@dataclass(slots=True)
class BenchmarkSettings:
    """Everything that defines one benchmark invocation.

    Attributes
    ----------
    group : str
        Which objective kind is compared: ``"cpp"``, ``"vectorized"`` or
        ``"point"`` (see ``registry.GROUPS``).
    setups : tuple of str
        The setups that take turns, a subset of the group's.
    problems : tuple of str
        Problem names, a subset of the group's.
    dims : tuple of int
        Dimensions to run every problem in.
    iterations : int
        Iterations per run, the same for every setup.
    runs : int
        Runs per (problem, d) and setup.
    heavy_runs : int
        Runs per (problem, d) and setup for the heavy problem, CurveFit.
    cores : int
        Cores of every parallel setup, of every library.
    seed_base : int
        Run r uses seed ``seed_base + r`` in every setup.
    tolerance : float
        A run succeeds if (best value - known minimum) < tolerance.
    time_objective : bool
        Time every objective call that happens in this process.
    """

    group: str
    setups: tuple[str, ...]
    problems: tuple[str, ...]
    dims: tuple[int, ...] = DEFAULT_DIMS
    iterations: int = DEFAULT_ITERATIONS
    runs: int = DEFAULT_RUNS
    heavy_runs: int = DEFAULT_HEAVY_RUNS
    cores: int = 1
    seed_base: int = SEED_BASE
    tolerance: float = SUCCESS_TOLERANCE
    time_objective: bool = True


def calc_swarm_size(d: int) -> int:
    """Calculate the swarm size for dimension ``d`` (grows with the dimension)."""
    return max(MIN_PARTICLES, PARTICLES_PER_DIMENSION * d)
