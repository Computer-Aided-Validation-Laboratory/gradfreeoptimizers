"""
What the coefficients do
========================

Run the same problem from the same starting swarm with one setting changed at
a time, and watch how the swarm behaves.

Every particle's velocity is updated as

    v <- w v + c1 r1 (personal best - x) + c2 r2 (global best - x)

with ``w = inertia``, ``c1 = acceleration1`` (pull towards the particle's own
best), ``c2 = acceleration2`` (pull towards the swarm's best), and the step is
clamped to ``max_velocity_rate`` of the domain width.

You will learn:

- what each term of the update does, by switching it off or turning it up;
- that the same seed gives the same initial swarm, so variants differ only in
  the setting under study;
- why the defaults (w = 0.729, c1 = c2 = 1.49445) are a good place to start.

Run it from the repository root::

    python examples/04_tuning_the_swarm.py

Figures are saved to ``figures/04_tuning_the_swarm/<variant>/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt

import gfo
from gfo import post

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "figures" / Path(__file__).stem
LABELS = ("$x_1$", "$x_2$")

# %%
# The variants
# ------------
# Each entry lists only the keyword arguments that differ from the defaults.

VARIANTS: dict[str, dict[str, float]] = {
    # Clerc-Kennedy constriction values: converges without blowing up.
    "default": {},
    # Little inertia: particles stop quickly and the swarm collapses fast.
    "low_inertia": {"inertia": 0.3},
    # Lots of inertia: particles overshoot and keep flying around.
    "high_inertia": {"inertia": 0.95},
    # No social term: every particle is a lone hill climber.
    "cognitive_only": {"acceleration2": 0.0},
    # No memory: the whole swarm herds onto the current global best.
    "social_only": {"acceleration1": 0.0},
    # Small steps: slow but careful.
    "slow_swarm": {"max_velocity_rate": 0.02},
    # Start at rest instead of with small random velocities.
    "at_rest": {"initial_velocity_rate": 0.0},
}

# %%
# Run every variant
# -----------------
# Rastrigin has a regular grid of local minima around one global minimum at
# (2, 2): a good test of exploring against settling down.

problem = gfo.problems.Rastrigin()
print(f"{'variant':<15} best value")
for name, changes in VARIANTS.items():
    run_dir = OUTPUT_DIR / "runs" / name
    result = gfo.pso(
        problem.evaluate,
        problem.lo,
        problem.hi,
        d=2,
        n_particles=25,
        iterations=120,
        seed=11,
        run_dir=run_dir,
        save_history=True,
        **changes,
    )
    print(f"{name:<15} {result.best_val:.3g}")

    history = post.load_history(run_dir / "optimizer")
    fig = post.plot_particle_paths(history, labels=LABELS)
    post.save_figure(fig, OUTPUT_DIR / name / "particle_paths.png")
    plt.close(fig)

    fig, anim = post.animate_swarm(history, labels=LABELS)
    post.save_animation(anim, OUTPUT_DIR / name / "swarm.gif")
    plt.close(fig)

# %%
# What to look for
# ----------------
# - ``cognitive_only`` against ``social_only``: the two halves of the update.
#   Without the social pull each particle only refines its own neighbourhood
#   and most get stuck in the nearest local minimum. Without memory the swarm
#   herds onto the best point found so far.
# - ``low_inertia`` against ``high_inertia``: exploitation against
#   exploration. Low inertia settles in a few iterations; high inertia is
#   still exploring when the budget runs out.
# - ``at_rest`` against ``default``: the initial velocity hardly matters,
#   the swarm gets moving after one iteration either way.
print(f"Saved figures to {OUTPUT_DIR}")
