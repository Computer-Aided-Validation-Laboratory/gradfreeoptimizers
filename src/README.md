# `src/`: source layout

gfo is a C++ library with a thin Python layer on top. This folder holds both. The C++ core never depends on Python, and the Python package never reimplements the algorithm.

```
                    ┌─────────────────────────────────────────────┐
  Python user  ───▶ │ gfo  (src/gfo/)                             │
                    │   gfo.pso ........ argument checks, picks    │
                    │                    the evaluation mode,      │
                    │                    starts worker processes   │
                    │   gfo.problems ... numpy example problems    │
                    │   gfo.post ....... plots and animations      │
                    └───────────────┬─────────────────────────────┘
                                    │ import gfo._pso
                    ┌───────────────▼─────────────────────────────┐
                    │ gfo._pso  (src/pso/pso_bindings.cpp)        │
                    │   pybind11 module, built by scripts/build.py│
                    └───────────────┬─────────────────────────────┘
                                    │ #include
                    ┌───────────────▼─────────────────────────────┐
  C++ user  ──────▶ │ C++ core                                    │
                    │   src/pso/ ............ the PSO engine       │
                    │   src/exampleProblems/  C++ test functions   │
                    └─────────────────────────────────────────────┘
```


## Folders

| Path | Language | What it is |
|---|---|---|
| [`pso/`](pso/) | C++ | The particle swarm engine (`pso.hpp`, `pso.cpp`), the variants (`inertia/`, `learning/`, `multi_swarm/`), the runs on several processes (`pso_workers.hpp`), its timings and output (`pso_diagnostics.hpp/.cpp`), its random number stream (`wyrand.hpp`) and the Python binding (`pso_bindings.cpp`). The [README there](pso/README.md) explains the algorithm and implementation. |
| [`exampleProblems/`](exampleProblems/) | C++ | One header per test function: Sphere, Ellipsoid, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel. `exampleProblems.hpp` includes them all. All of it is header-only. |
| [`gfo/`](gfo/) | Python | The installable package (`import gfo`). |
| [`gfo/optimizer.py`](gfo/optimizer.py) | Python | `gfo.pso`. It validates arguments, turns them into `PSOSettings`, and calls the right C++ entry point. |
| [`gfo/inertia_settings.py`](gfo/inertia_settings.py), [`gfo/learning_settings.py`](gfo/learning_settings.py), [`gfo/multi_swarm_settings.py`](gfo/multi_swarm_settings.py) | Python | `gfo.InertiaSettings`, `gfo.LearningSettings` and `gfo.MultiSwarmSettings`: the variants, with all their parameters. `method_settings.py` has the code they share. |
| [`gfo/parallel_settings.py`](gfo/parallel_settings.py), [`gfo/workers.py`](gfo/workers.py) | Python | `gfo.ParallelSettings`, and the worker processes that evaluate a Python objective on several cores. |
| [`gfo/constants/`](gfo/constants/) | Python | Defaults and fixed values, one file per purpose. The file and column names in `post_constants.py` must match what `pso_diagnostics.cpp` writes. |
| [`gfo/problems/`](gfo/problems/) | Python | numpy versions of the example problems, all implementing `gfo.problems.IProblem`. |
| [`gfo/post/`](gfo/post/) | Python | Post-processing of saved runs, for any dimension. The pieces: <ul><li>`loaders.py` reads the CSV files into `OptimizerHistory` (`positions` with shape `(iterations, particles, d)`, `f`, `lo`, `hi`).</li><li>`plots.py` builds the figures and animations for d = 1, 2 and 3, plus space-time (d ≤ 12), pair projections (d ≤ 6) and the inertia curve.</li><li>`options.py` holds `AnimationSettings` (frames, fps and the 3D cloud opacity).</li><li>`savers.py` writes figures and animations.</li><li>`workflow.py` (`save_optimizer_figures`) picks every figure that fits the run's dimension.</li></ul> |

A standalone C++ example program, which uses the engine and problems with no Python, is in [`examples/cpp_example.cpp`](../examples/cpp_example.cpp).

## Build artifacts

Nothing in `src/` needs compiling except the extension. The sources and compiler flags are listed in [`CMakeLists.txt`](../CMakeLists.txt), which both `pip install` and `python scripts/build.py` use. The script produces:

| Target | Sources | Output |
|---|---|---|
| `--target extension` (default) | the engine (`pso.cpp`, `pso_diagnostics.cpp`, `short_sleep.cpp`, `inertia/inertia.cpp`, `learning/learning.cpp` and `multi_swarm/multi_swarm.cpp` in `pso/`), and `pso/pso_bindings.cpp` | `src/gfo/_pso<EXT_SUFFIX>` (e.g. `_pso.cp312-win_amd64.pyd`), next to the Python files |
| `--target example` | the engine, and `../examples/cpp_example.cpp` | `build/gfo_example(.exe)` |

The build flags are C++23, `-O3`, OpenMP and `-ffp-contract=off` (for bit-exact results). On Windows the runtime is linked statically. `import gfo` fails with a clear message if the extension is missing or was built for another Python.

## Every example problem exists three times

| | Where | Example |
|---|---|---|
| C++ function and struct | `exampleProblems/<name>.hpp` | `problems::rastrigin(x, d, shift, amplitude)`, `problems::Rastrigin{.shift = 1.0}` |
| C++ struct, bound to Python | `pso/pso_bindings.cpp` → `gfo.cpp_problems` | `gfo.cpp_problems.Rastrigin(shift=1.0)` |
| Python dataclass (numpy) | `gfo/problems/<name>.py` | `gfo.problems.Rastrigin(shift=1.0)` |

All three take the same parameters with the same defaults. From Python they share one interface: `evaluate(points)` maps `(n, d)` to `(n,)`, plus `lo`, `hi`, `calc_x_opt(d)`, `f_opt` and `name`. The C++ and Python versions agree to rounding (below 1e-15 relative). `tests/test_problems.py` checks this, and it also checks both against hand-computed values.

### Adding an example problem

1. Write `exampleProblems/<name>.hpp`: a free function, plus a struct with `name`, its parameters, `lo`, `hi`, `operator()`, `x_opt()` and `f_opt()`. Include it from `exampleProblems.hpp`.
2. Bind it in `pso/pso_bindings.cpp`, both the class and an `optimize_problem` overload.
3. Add it to the `CppProblem` union in `gfo/optimizer.py`.
4. Write `gfo/problems/<name>.py` implementing `IProblem`, then export it and add it to `EXAMPLE_PROBLEMS` in `gfo/problems/__init__.py`.
5. Add hand values and a textbook loop version to `tests/test_problems.py`.

## Conventions

- **Python** follows the project style guide:
  - 88 columns and type hints everywhere;
  - functions named as verbs (`calc_x_opt`), `I` prefixes for interfaces and `E` prefixes for enums;
  - `@dataclass(slots=True)`, and no `@property` or custom dunders;
  - fail fast (raise, never log and continue);
  - the library prints nothing unless asked (`verbose`, `diagnostics`), and other printing belongs in `scripts/` and `benchmarks/`.
- **C++** documents every public item with Doxygen-style `/** @brief ... */` comments, which a future C++ API reference (Doxygen + Breathe) can use. Internals live in `namespace pso_detail`, and those of the worker processes in `pso_workers`.
