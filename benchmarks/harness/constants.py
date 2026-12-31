"""Every fixed value of the benchmark, in one place.

Values a run can change from the command line have their default in
``settings.py``. The PSO coefficients are gfo's defaults, and every library
gets the same ones.
"""

from gfo.constants.parallel_defaults import DEFAULT_GROUPS_PER_WORKER
from gfo.constants.pso_defaults import (
    DEFAULT_ACCELERATION,
    DEFAULT_INERTIA,
    DEFAULT_MAX_VELOCITY_RATE,
)

# PSO coefficients for every library (Clerc-Kennedy constriction values).
INERTIA = DEFAULT_INERTIA
ACCELERATION1 = DEFAULT_ACCELERATION
ACCELERATION2 = DEFAULT_ACCELERATION
# Velocity clamp as a fraction of the domain width, the same meaning in every
# library (pymoo: max_velocity_rate, pygmo: max_vel).
MAX_VELOCITY_RATE = DEFAULT_MAX_VELOCITY_RATE

# Budget: n = max(MIN_PARTICLES, PARTICLES_PER_DIMENSION * d) particles, and
# n * iterations evaluations for every setup, checked after every run.
MIN_PARTICLES = 20
PARTICLES_PER_DIMENSION = 10

# A run succeeds if (best value - known minimum) < SUCCESS_TOLERANCE.
SUCCESS_TOLERANCE = 1e-4
# Run r uses seed SEED_BASE + r in every setup.
SEED_BASE = 1000

# Every setup runs once on a small problem before the clock starts, so imports,
# caches and process pools are ready.
WARMUP_ITERATIONS = 20
WARMUP_DIMENSION = 2

# Checks before the benchmark: two versions of a problem (Python and C++, or
# gfo and pygmo) must agree on random points within CONSISTENCY_RTOL, and every
# problem must reach its known minimum within OPTIMUM_ATOL. Schwefel's constant
# is only exact to about 1e-11 per dimension.
CONSISTENCY_POINTS = 256
CONSISTENCY_DIMS = (1, 2, 10, 30)
CONSISTENCY_RTOL = 1e-12
OPTIMUM_ATOL = 1e-8

# Hand-built process pools (pymoo, pygmo) split a call into as many groups as
# gfo's workers use by default, so all libraries send the same group sizes.
POOL_GROUPS_PER_PROCESS = DEFAULT_GROUPS_PER_WORKER

# The heavier problem: a sum of d/2 exponentials fitted to this many points.
CURVE_FIT_DATA_POINTS = 1000
CURVE_FIT_LO = -2.0
CURVE_FIT_HI = 3.0

# pygmo's built-in problems are unshifted and have fixed bounds. The C++ group
# uses these bounds for gfo too (checked against pygmo before every benchmark).
PYGMO_TWINS = {
    "Rosenbrock": "rosenbrock",
    "Rastrigin": "rastrigin",
    "Ackley": "ackley",
    "Griewank": "griewank",
    "Schwefel": "schwefel",
}
PYGMO_BOUNDS = {
    "Rosenbrock": (-5.0, 10.0),
    "Rastrigin": (-5.12, 5.12),
    "Ackley": (-15.0, 30.0),
    "Griewank": (-600.0, 600.0),
    "Schwefel": (-500.0, 500.0),
}

MIN_SECONDS = 1e-12  # Guards divisions by a zero time.
LINE_WIDTH = 120  # Width of the console separators.
