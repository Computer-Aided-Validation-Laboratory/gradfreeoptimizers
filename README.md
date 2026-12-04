# gradfreeoptimizers (`gfo`)

[![tests](https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers/actions/workflows/tests.yml/badge.svg)](https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers/actions/workflows/tests.yml)
<!-- BADGE: Read the Docs, once the docs are live. -->

**A collection of gradient-free optimizers for python.**

Currently, this library is v0.1 which includes only a basic particle swarm optimizer. The core is written in C++, this is bound to python, from which it is one function call: `gfo.pso(...)`.

<img width="1300" height="600" alt="swarm_3d" src="https://github.com/user-attachments/assets/bf7aad87-2cd6-435d-a399-b1da365e6887" />

> 3D Swarm Animation for the Eggholder Objective Function. Generated using `examples\10_landscapes_in_3d.py`

## Features (Currently only PSO)

- **Compiled Backend.** The swarm update runs in C++, whether the objective is written in C++ or in Python. A Python objective is called **once per iteration with the whole swarm** (`(n, d)` → `(n,)`), so numpy vectorization pays off.
- **Properly seeded.** A run depends only on its seed and settings, making it fully reproducible. Every random number has a fixed slot in one wyrand stream ([how it works](src/pso/README.md#2-random-numbers-and-reproducibility)).
- **Thorough Testing Workflows.** About 490 tests, including a pure-Python reference engine that recreates runs **bit for bit**, replay checks of every velocity step, and a statistical comparison with pymoo ([tests/](tests/README.md)).
- **Good Post-Processing Power.** `gfo.post` turns a saved run into figures and animations in any dimension: a swarm sliding along a 1D curve, 2D trajectories and loss contours, a swarm bouncing around a 3D box, and space-time and pair-projection views up to 12D.

<img width="3987" height="1414" alt="pair_projections" src="https://github.com/user-attachments/assets/c06abb73-3766-49fc-aca0-367314c9355f" />

> Some pair projections in 3D for the Eggholder objective function. This can be generated in example 10 (landscapes in 3D).

## Install

gfo is built from source. It needs Python ≥ 3.10 and a C++23 compiler with OpenMP (on Windows, MSYS2 ucrt64 g++).

```bash
git clone https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers.git
cd gradfreeoptimizers
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[all]"            # numpy, matplotlib + pybind11, pymoo, pytest
python scripts/build.py            # compiles gfo._pso and checks the import
```

| Extra | Adds | Needed for |
|---|---|---|
| (none) | numpy, matplotlib | using gfo |
| `build` | pybind11 | `scripts/build.py` |
| `benchmark` | pymoo | `scripts/benchmark_pymoo.py`, `tests/test_pso_vs_pymoo.py` |
| `dev` | pytest | the test suite |
| `all` | all of the above | |

See [scripts/README.md](scripts/README.md#build-buildpy) for the build options (`--native`, `--no-openmp`, `--target example`, ...).

**Note:** This `build.py` workflow is only temporary, in the future, there will be a more robust workflow using CMake. This is coming _eventually..._

## Quick start

```python
import numpy as np
import gfo

# A built-in problem, as numpy (Python objective) ...
problem = gfo.problems.Ackley()
result = gfo.pso(problem.evaluate, problem.lo, problem.hi, d=10,
                 n_particles=40, iterations=500)

# ... or as its C++ twin: the whole run stays in C++.
cpp_problem = gfo.cpp_problems.Ackley()
result = gfo.pso(cpp_problem, cpp_problem.lo, cpp_problem.hi, d=10,
                 n_particles=40, iterations=500)

print(result.best_val, result.best_pos)   # best value and position (physical units)
result.loss_history                       # global best after every iteration
result.diagnostics.total_s                # timings


# Your own objective. Vectorized: points has shape (n, d), return n values.
def evaluate_bowl(points: np.ndarray) -> np.ndarray:
    return np.sum((points - 0.5) ** 2, axis=1)

result = gfo.pso(evaluate_bowl, -1.0, 1.0, d=3)

# Or one point at a time (slower, like a pymoo ElementwiseProblem).
result = gfo.pso(lambda x: float(np.sum((x - 0.5) ** 2)), -1.0, 1.0, d=3, vectorized=False)

# Expensive C++ objective? Spread the particles over all cores. The result is identical.
result = gfo.pso(cpp_problem, cpp_problem.lo, cpp_problem.hi, d=10,
                 backend=gfo.EBackend.CPU_PARALLEL)
```

| | |
|:-:|:-:|
| <img width="2134" height="1384" alt="loss_curve" src="https://github.com/user-attachments/assets/508f215b-3c4d-4413-b297-5336593edb14" /> Loss curve of this Ackley 10D run: a straight line on a log axis, from 10 to 1e-12 in 500 iterations. | <img width="4164" height="4054" alt="space_time" src="https://github.com/user-attachments/assets/5c4e8f98-b5c8-4ef7-ab45-76a2a4da4e66" /> Space-time plot of the same run: all 10 coordinates of every particle funnelling onto x_k = 2. |
| `figures/01_first_optimization/loss_curve.png` | `figures/01_first_optimization/space_time.png` |

> Both made by [`examples/01_first_optimization.py`](examples/01_first_optimization.py).

## Example Scripts

[`examples/`](examples/README.md) holds short, numbered tutorials. Each one teaches one idea and generates the figures shown in this README and in the docs:

| | Example | You learn |
|---|---|---|
| 01 | [First optimization](examples/01_first_optimization.py) | The `gfo.pso` call, the result, a loss curve. |
| 02 | [Your own objective](examples/02_your_own_objective.py) | Writing objectives; seeds and exact reproducibility (Himmelblau's four minima). |
| 03 | [Watching the swarm](examples/03_watch_the_swarm.py) | Saving runs; every `gfo.post` figure and animation. |
| 04 | [Tuning the swarm](examples/04_tuning_the_swarm.py) | What inertia and the cognitive and social terms do. |
| 05 | [Built-in problems](examples/05_builtin_problems.py) | A tour of the seven test functions. |
| 06 | [Famous landscapes](examples/06_famous_landscapes.py) | Eggholder, Hölder table, Drop-wave and more, as numpy objectives. |
| 07 | [Speed and reproducibility](examples/07_speed_and_reproducibility.py) | Evaluation modes and backends: identical results, different speed. |
| 08 | [One and three dimensions](examples/08_one_and_three_dimensions.py) | 1D (Gramacy and Lee) and 3D (Hartmann) runs and their figures and animations. |
| 09 | [Higher dimensions](examples/09_higher_dimensions.py) | Pair projections (6D), space-time (12D), analysing the history arrays. |
| 10 | [Landscapes in 3D](examples/10_landscapes_in_3d.py) | Objectives for any d; Drop-wave, Lévi, Styblinski–Tang and Eggholder in 3D, with the explored landscape in colour. |

```bash
python examples/01_first_optimization.py     # figures go to figures/01_first_optimization/
```

_Note that most of these scripts are just kept to generate cool looking animations and plots :). Speaking of which, here is another good one_
<img width="1300" height="600" alt="swarm_3d" src="https://github.com/user-attachments/assets/c2575055-a4ad-4305-bb7d-592fda7368e6" />



## How it runs

| Objective | What runs where |
|---|---|
| `gfo.cpp_problems.*` | Everything is in C++, with the GIL released. |
| Python callable, `vectorized=True` (default) | The swarm update is in C++. Python evaluates the whole swarm in **one call per iteration**. |
| Python callable, `vectorized=False` | Same as above, but gfo calls the function once per particle. |

| `backend` | Particle loop |
|---|---|
| `gfo.EBackend.SERIAL` (default) | One thread. This is the fastest choice unless the objective is expensive. |
| `gfo.EBackend.CPU_PARALLEL` | OpenMP, on `threads` threads (all cores by default). Worth it for expensive C++ objectives. |

For the same seed and settings, **every row of both tables visits exactly the same points**. The algorithm, the update equations and the implementation choices are described in [src/pso/README.md](src/pso/README.md).

## `gfo.pso` reference

`gfo.pso(objective, lo, hi, *, d=None, ...)`. Only the objective and the bounds are required.

| Argument | Default | Meaning |
|---|---|---|
| `lo`, `hi` | required | Bounds. A scalar applies to every dimension; a sequence gives one value per dimension. |
| `d` | from the bounds | Dimension. Required when both bounds are scalars. |
| `n_particles` | 20 | Swarm size. |
| `iterations` | 100 | Every iteration evaluates every particle once: `n_particles × iterations` evaluations. |
| `inertia`, `acceleration1`, `acceleration2` | 0.729, 1.49445, 1.49445 | The standard constriction coefficients. |
| `max_velocity_rate` | 0.15 | Velocity clamp, as a fraction of the domain width. |
| `initial_velocity_rate` | 0.02 | Initial velocities are uniform in ±rate. 0 starts the swarm at rest. |
| `seed` | 42 | The whole run follows from it. |
| `vectorized` | True | Whether a Python objective takes the whole swarm or one point. |
| `backend`, `threads` | `SERIAL`, None | See above. `threads` is only valid with `CPU_PARALLEL`. |
| `verbose`, `verbose_interval` | False, 1 | Start banner, progress lines and an end summary. |
| `diagnostics`, `diagnostics_interval` | False, 0 | Timing breakdown of the loop (0 means about 10 lines per run). |
| `run_dir`, `optimizer_dir` | current folder, `"optimizer"` | Files go to `<run_dir>/<optimizer_dir>/`. |
| `save_loss` | False | Write `loss.csv`. |
| `save_history` | False | Write `history.csv` (every particle of every iteration, any d) and `domain.csv`. The file has `n_particles × iterations` rows, so leave it off for benchmarks and very long runs. |

It returns a `gfo.PSOResult` with these fields:
- `best_pos`, `best_val`;
- `loss_history`;
- `evaluations`;
- `diagnostics` (seconds spent in setup, update, objective, bookkeeping and output).

Invalid input raises before the run starts.

<!-- DOCS: this table moves to the Read the Docs API reference (autodoc of gfo.pso); keep only a link here. -->

## Example problems

| Problem | Character | Default domain | Minimum (f = 0) |
|---|---|---|---|
| Sphere | convex, unimodal | [-5.12, 5.12]^d | x_k = 2 |
| Ellipsoid | convex, ill conditioned | [-5.12, 5.12]^d | x_k = 2 |
| Rosenbrock | curved valley | [-5, 10]^d | x_k = 3 |
| Rastrigin | grid of local minima | [-5.12, 5.12]^d | x_k = 2 |
| Ackley | flat outskirts, one narrow basin | [-32.768, 32.768]^d | x_k = 2 |
| Griewank | coupled dimensions | [-600, 600]^d | x_k = 100 |
| Schwefel | deceptive, minimum in a corner | [-500, 500]^d | x_k ≈ 420.97 |

Each problem comes in two forms with the same parameters and interface (`evaluate`, `lo`, `hi`, `calc_x_opt(d)`, `f_opt`):
- `gfo.problems.X(...)`: numpy;
- `gfo.cpp_problems.X(...)`: C++.

They are shifted away from the origin by default, so an optimizer can't win by being biased towards the centre.

| | | |
|:-:|:-:|:-:|
| **[ GIF placeholder ]** Rastrigin | **[ GIF placeholder ]** Ackley | **[ GIF placeholder ]** Schwefel |
| **[ GIF placeholder ]** Rosenbrock | **[ GIF placeholder ]** Griewank | **[ GIF placeholder ]** Ellipsoid |

> All made by [`examples/05_builtin_problems.py`](examples/05_builtin_problems.py) → `figures/05_builtin_problems/<Problem>/landscape_3d.gif`. Each shows the 3D loss surface filling in as the swarm explores.
> (For a static strip, use `contour_explored.png` from the same folders.)

Any numpy function works as an objective. Here are some famous 2D test landscapes:

| | | |
|:-:|:-:|:-:|
| **[ GIF placeholder ]** Eggholder | **[ GIF placeholder ]** Hölder table | **[ GIF placeholder ]** Drop-wave |

> Made by [`examples/06_famous_landscapes.py`](examples/06_famous_landscapes.py) → `figures/06_famous_landscapes/<name>/landscape_3d.gif`

Written for any dimension, the same functions run in 3D, where the animation shows the swarm inside its search box and the explored points light up in colour:

| | | |
|:-:|:-:|:-:|
| **[ GIF placeholder ]** Drop-wave in 3D: concentric shells | **[ GIF placeholder ]** Lévi N.13 in 3D | **[ GIF placeholder ]** Eggholder in 3D |

> Made by [`examples/10_landscapes_in_3d.py`](examples/10_landscapes_in_3d.py) → `figures/10_landscapes_in_3d/<name>/swarm_3d.gif`

## Plotting a run

```python
from pathlib import Path
import gfo
from gfo import post

problem = gfo.problems.Ackley()
gfo.pso(problem.evaluate, problem.lo, problem.hi, d=2, iterations=120,
        run_dir="run1", save_loss=True, save_history=True)

post.save_optimizer_figures(Path("run1/optimizer"), Path("run1_figures"))

# Shorter, faster animations: at most 60 frames, played at 20 fps.
post.save_optimizer_figures(Path("run1/optimizer"), Path("run1_figures"),
                            animation=post.AnimationSettings(max_frames=60, fps=20))

# 3D runs: show the cloud of explored points in full colour (default (0.02, 0.5)).
post.save_optimizer_figures(Path("run3d/optimizer"), Path("run3d_figures"),
                            animation=post.AnimationSettings(cloud_opacity=(0.15, 0.9)))
```

`save_optimizer_figures` reads the dimension from the files and makes every figure that fits it:

| d | Static figures | Animations |
|---|---|---|
| any | `loss_curve.png` | |
| 1 | `landscape.png` (every sampled point traces the curve), `space_time.png` | `swarm.gif`: the swarm sliding along the curve |
| 2 | `particle_paths.png`, `contour_final.png`, `contour_explored.png`, `space_time.png` | `swarm.gif`, `landscape_3d.gif`: the loss surface filling in |
| 3 | `space_time.png`, `pair_projections.png` | `swarm_3d.gif`: the swarm bouncing around its box, with trails and a cloud of explored points |
| 4 to 12 | `space_time.png`, plus `pair_projections.png` up to d = 6 | |

Each plot is also available on its own (`post.plot_space_time(...)`, `post.animate_swarm_3d(...)`, ...), and `scripts/plot_optimizer.py` does the same from the command line.

| 1D | 2D | 3D |
|:-:|:-:|:-:|
| **[ GIF placeholder ]** Swarm on the Gramacy and Lee curve | **[ GIF placeholder ]** Swarm on Ackley | **[ GIF placeholder ]** Swarm in the Hartmann-3 box |
| `figures/08_one_and_three_dimensions/1d/swarm.gif` | `figures/03_watch_the_swarm/swarm.gif` | `figures/08_one_and_three_dimensions/3d/swarm_3d.gif` |

| | | |
|:-:|:-:|:-:|
| **[ PNG placeholder ]** 2D trajectories | **[ PNG placeholder ]** 2D explored loss contours | **[ PNG placeholder ]** 12D space-time (Rastrigin): coordinates stuck on wrong integers |
| `figures/03_watch_the_swarm/particle_paths.png` | `figures/03_watch_the_swarm/contour_explored.png` | `figures/09_higher_dimensions/rastrigin_12d/space_time.png` |

> Made by examples [03](examples/03_watch_the_swarm.py), [08](examples/08_one_and_three_dimensions.py) and [09](examples/09_higher_dimensions.py).

## Using it from C++

The engine is header-based and has no Python dependency:

```cpp
#include "pso/pso.hpp"
#include "exampleProblems/exampleProblems.hpp"

problems::Rastrigin problem;
std::vector<double> lo(10, problem.lo), hi(10, problem.hi);
PSOSettings settings;
settings.iterations = 500;
PSOResult result {run_pso(problem, 10, lo, hi, settings)};
```

See [src/pso/README.md](src/pso/README.md#6-using-the-engine-from-c) and [src/main.cpp](src/main.cpp).

## Benchmark against pymoo

`scripts/benchmark_pymoo.py` runs gfo and pymoo's PSO on the same problems, with the same budget and coefficients, checking evaluation counts and timing them fairly. `scripts/analyze_benchmark.py` turns the results into figures and LaTeX tables. See [scripts/README.md](scripts/README.md#benchmark-benchmark_pymoopy--analyze_benchmarkpy).

> **[ PNG placeholder ]** Speedup against pymoo by problem and dimension.
> Made by `scripts/analyze_benchmark.py` → `<output>/figures/speedup_vs_dimension.png` (from the benchmark study, not an example).

## Repository layout

| Path | Contents |
|---|---|
| [`src/`](src/README.md) | The C++ engine (`pso/`), C++ example problems (`exampleProblems/`), and the Python package (`gfo/`). |
| [`src/pso/`](src/pso/README.md) | The PSO: math, random number layout, evaluation modes, backends. |
| [`tests/`](tests/README.md) | The verification and validation suites, the reference engine, and the gold files. |
| [`examples/`](examples/README.md) | Numbered tutorials. Each one generates its own figures. |
| [`scripts/`](scripts/README.md) | Tools: build, plotting and benchmark scripts. |
| `figures/` | Gitignored output of the examples. |

## Testing

```bash
pytest                  # everything
pytest -m "not slow"    # quick loop
```

CI runs the suite on Ubuntu with Python 3.10 and 3.12 on every push. See [tests/README.md](tests/README.md).

## Status and roadmap

v0.1 contains one optimizer (global-best PSO), seven example problems, post-processing and a pymoo benchmark.
<!-- TODO: roadmap (more optimizers? topologies? GPU backend? PyPI wheels?) and Read the Docs link. -->

## License

MIT. See [LICENSE](LICENSE). Author: Lavya D. Ghanwat.
<!-- TODO: citation (CITATION.cff) if you want gfo to be citable. -->
Readme
