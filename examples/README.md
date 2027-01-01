# `examples/`: learn gfo by example

Short, numbered tutorials. Each one teaches **one idea**, runs on its own, and saves the figures it makes. The figures in the gfo READMEs and docs come from these scripts, so you can regenerate every one of them yourself.

```bash
python examples/01_first_optimization.py
```

Each example writes to `figures/<example name>/` at the repository root. That folder is gitignored and rebuilt on every run.

## The examples

| | Example | You learn | Makes | Run time |
|---|---|---|---|---|
| 01 | [First optimization](01_first_optimization.py) | The `gfo.pso` call (objective, bounds, keywords), what's in the result, saving the run, and seeing all 10 dimensions at once. | `loss_curve.png`, `space_time.png` | seconds |
| 02 | [Your own objective](02_your_own_objective.py) | Vectorized `(n, d) → (n,)` objectives against `vectorized=False`. Seeds: Himmelblau has four minima, different seeds find different ones, and the same seed always gives the same run. | `paths_minimum_<i>_seed_<s>.png` (one per minimum) | seconds |
| 03 | [Watching the swarm](03_watch_the_swarm.py) | The files a run writes and the history arrays; step-by-step `gfo.post` (load, plot or animate, save); animation length and speed with `AnimationSettings`; the one-call `save_optimizer_figures`. | every 2D figure, `swarm.gif`, `swarm_preview.gif`, `landscape_3d.gif` | ~1 min |
| 04 | [Tuning the swarm](04_tuning_the_swarm.py) | What inertia, the cognitive and social terms, the velocity clamp and the initial velocity do, from the same starting swarm. | `<variant>/particle_paths.png`, `<variant>/swarm.gif` for 7 variants | ~4 min |
| 05 | [Built-in problems](05_builtin_problems.py) | The seven test functions; numpy and C++ versions; moving a minimum with `shift`. | full figure set per problem, including `landscape_3d.gif` | ~9 min |
| 06 | [Famous landscapes](06_famous_landscapes.py) | Any numpy function is an objective: negative minima, huge domains, minima on the boundary. Eggholder, Hölder table, Drop-wave, Cross-in-tray, Lévi N.13, Himmelblau. | full figure set per landscape, including `landscape_3d.gif` | ~12 min |
| 07 | [Speed and reproducibility](07_speed_and_reproducibility.py) | The three evaluation modes, on one core and on several (`gfo.ParallelSettings`), give bit-identical results; reading `result.diagnostics`; `diagnostics=True`. | `loss_curve.png` | seconds |
| 08 | [One and three dimensions](08_one_and_three_dimensions.py) | The same `gfo.pso` call in 1D (Gramacy and Lee) and 3D (Hartmann-3); which figures exist for which dimension; labels per dimension. | `1d/landscape.png`, `1d/swarm.gif`, `3d/swarm_3d.gif`, `3d/pair_projections.png`, space-time for both | ~1 min |
| 09 | [Higher dimensions](09_higher_dimensions.py) | Pair projections (Rosenbrock 6D) and space-time (Rastrigin 12D); analysing `history.positions` with numpy; what a history file costs. | `pair_projections.png`, `space_time.png` | seconds |
| 10 | [Landscapes in 3D](10_landscapes_in_3d.py) | Objectives written for any d; Drop-wave, Lévi N.13, Styblinski–Tang, Eggholder and Rastrigin in 3D; keeping the swarm exploring (more particles, inertia 0.9); `AnimationSettings(cloud_opacity=...)` to show the explored landscape in colour. | full 3D set per landscape, including `swarm_3d.gif` | ~6 min |

In 05, 06 and 10, set `ANIMATE = False` at the top for a fast run without the 3D animations.

### C++

[`cpp_example.cpp`](cpp_example.cpp) uses the engine and the example problems from C++, with no Python. It covers one run with verbose and diagnostics output and saved files, changing a problem's parameters, your own objective (any `double f(const double* x, size_t d)`), and every example problem once.

```bash
python scripts/build.py --target example     # -> build/gfo_example(.exe)
build/gfo_example                            # writes cpp_example_run/optimizer/
python scripts/plot_optimizer.py -r cpp_example_run
```

## How the examples are written

- **Cells.** Lines starting with `# %%` split each script into sections with explanations. VS Code and PyCharm run these as notebook-style cells, so you can step through an example interactively.
- **Docs-ready.** The layout (a reST title in the module docstring, then `# %%` text blocks) is the [Sphinx-Gallery](https://sphinx-gallery.github.io/) format. On Read the Docs, the same scripts can be turned into tutorial pages with their figures, so the docs and the examples can never drift apart.
- **Only gfo.** Everything is done with `gfo.pso`, the example problems and `gfo.post`. The only matplotlib call is `plt.close(fig)` after saving, as the `gfo.post` docs ask.
- **Deterministic.** Every example fixes its seed, so it produces the same numbers and figures on every machine.

## Adding an example

1. Name it `NN_short_topic.py`, with the next number.
2. Start with a docstring: a title underlined with `=`, one paragraph, then "You will learn:" and how to run it.
3. Use `# %%` sections, each with a heading underlined with `-` and a short explanation.
4. Save to `OUTPUT_DIR = <repo>/figures/<script name>`, copying the line from the other examples.
5. Add a row to the tables above.
