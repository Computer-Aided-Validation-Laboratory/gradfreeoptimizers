"""Default settings of ``gfo.pso``.

They mirror the defaults of the C++ ``PSOSettings`` struct (src/pso/pso.hpp).
tests/test_pso_api.py checks that both stay equal.
"""

DEFAULT_PARTICLES = 20
DEFAULT_ITERATIONS = 100
# Inertia and accelerations are the Clerc-Kennedy constriction values: with
# them the swarm contracts instead of oscillating with a growing amplitude.
DEFAULT_INERTIA = 0.729
DEFAULT_ACCELERATION = 1.49445
# Velocity clamp, as a fraction of the domain width.
DEFAULT_MAX_VELOCITY_RATE = 0.15
# Initial velocities are uniform in +/- this fraction of the domain width.
DEFAULT_INITIAL_VELOCITY_RATE = 0.02
DEFAULT_SEED = 42
# Folder inside run_dir for the files a run saves (loss.csv, history.csv).
DEFAULT_OPTIMIZER_DIR = "optimizer"
