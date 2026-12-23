"""Constants of the post-processing package, ``gfo.post``.

File and column names mirror what the C++ optimizer writes in
``<run_dir>/<optimizer_dir>/`` (src/pso/pso_diagnostics.hpp). If the C++ side
changes them, change them here too.
"""

HISTORY_FILENAME = "history.csv"  # Written with save_history=True, any d.
DOMAIN_FILENAME = "domain.csv"  # Written with history.csv.
LOSS_FILENAME = "loss.csv"

# history.csv: iteration, particle, x0 ... x{d-1}, f (one row per particle).
HISTORY_ITERATION_COLUMN = "iteration"
HISTORY_PARTICLE_COLUMN = "particle"
HISTORY_POSITION_PREFIX = "x"  # Position columns are x0, x1, ...
HISTORY_LOSS_COLUMN = "f"
# domain.csv: one row per dimension.
DOMAIN_COLUMNS = ("dim", "lo", "hi")
LOSS_COLUMNS = ("iteration", "f")

FIGURE_DPI = 300
ANIMATION_DPI = 100  # Far lower than FIGURE_DPI, animations are many frames.
ANIMATION_FPS = 12
MAX_ANIMATION_FRAMES = 120  # Iterations are skipped evenly above this.
# 3D swarm animation: opacity of the explored-point cloud, worst and best point.
CLOUD_MIN_ALPHA = 0.02
CLOUD_MAX_ALPHA = 0.5
