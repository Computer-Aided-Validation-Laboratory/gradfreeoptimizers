# `src/`: source layout

gfo is a C++ library with a thin Python layer on top. This folder holds both. The C++ core never depends on Python, and the Python package never reimplements the algorithm.

```
                    ┌─────────────────────────────────────────────┐
  Python user  ───▶ │ gfo  (src/gfo/)                             │
                    │   gfo.pso ........ argument checks, picks    │
                    │                    the evaluation mode       │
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

> **[ Diagram placeholder, hand-made ]** The same three layers as a proper figure: the Python package, the pybind11 module and the C++ core, with arrows for the two call paths (a C++ problem staying in C++, and a Python objective called once per iteration).

## Folders

| Path | Language | What it is |
|---|---|---|
| [`pso/`](pso/) | C++ | The particle swarm engine (`pso.hpp`, `pso.cpp`), its timings and output (`pso_diagnostics.hpp/.cpp`), its random number stream (`wyrand.hpp`) and the Python binding (`pso_bindings.cpp`). The [README there](pso/README.md) explains the algorithm and implementation. |
| [`exampleProblems/`](exampleProblems/) | C++ | One header per test function: Sphere, Ellipsoid, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel. `exampleProblems.hpp` includes them all. All of it is header-only. |
| [`gfo/`](gfo/) | Python | The installable package (`import gfo`). |
| [`gfo/optimizer.py`](gfo/optimizer.py) | Python | `gfo.pso` and `gfo.EBackend`. It validates arguments, turns them into `PSOSettings`, and calls the right C++ entry point. |
| [`gfo/problems/`](gfo/problems/) | Python | numpy versions of the example problems, all implementing `gfo.problems.IProblem`. |
| [`gfo/post/`](gfo/post/) | Python | Post-processing of saved runs, for any dimension. The pieces: <ul><li>`loaders.py` reads the CSV files into `OptimizerHistory` (`positions` with shape `(iterations, particles, d)`, `f`, `lo`, `hi`).</li><li>`plots.py` builds the figures and animations for d = 1, 2 and 3, plus space-time (d ≤ 12) and pair projections (d ≤ 6).</li><li>`options.py` holds `AnimationSettings` (frames, fps and the 3D cloud opacity).</li><li>`savers.py` writes figures and animations.</li><li>`workflow.py` (`save_optimizer_figures`) picks every figure that fits the run's dimension.</li><li>`constants.py` holds the file and column names, which must match what `pso.hpp` writes.</li></ul> |
| [`main.cpp`](main.cpp) | C++ | A standalone example program that uses the engine and problems with no Python. |

## Build artifacts

Nothing in `src/` needs compiling except the extension. `python scripts/build.py` produces:

| Target | Sources | Output |
|---|---|---|
| `--target extension` (default) | `pso/pso.cpp`, `pso/pso_diagnostics.cpp`, `pso/pso_bindings.cpp` | `src/gfo/_pso<EXT_SUFFIX>` (e.g. `_pso.cp312-win_amd64.pyd`), next to the Python files |
| `--target example` | `main.cpp`, `pso/pso.cpp`, `pso/pso_diagnostics.cpp` | `build/gfo_example(.exe)` |

The build flags are C++23, `-O3`, OpenMP and `-ffp-contract=off` (for bit-exact results). On Windows the runtime is linked statically. `import gfo` fails with a clear message if the extension is missing or was built for another Python.

## Every example problem exists three times

| | Where | Example |
|---|---|---|
| C++ function and struct | `exampleProblems/<name>.hpp` | `problems::rastrigin(x, d, shift, amplitude)`, `problems::Rastrigin{.shift = 1.0}` |
| C++ struct, bound to Python | `pso/pso_bindings.cpp` → `gfo.cpp_problems` | `gfo.cpp_problems.Rastrigin(shift=1.0)` |
| Python dataclass (numpy) | `gfo/problems/<name>.py` | `gfo.problems.Rastrigin(shift=1.0)` |

All three take the same parameters with the same defaults. From Python they share one interface: `evaluate(points)` maps `(n, d)` to `(n,)`, plus `lo`, `hi`, `calc_x_opt(d)`, `f_opt` and `name`. The C++ and Python versions agree to rounding (about 1e-16 relative). `tests/test_problems.py` checks this, and it also checks both against hand-computed values.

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
  - the library prints nothing, and printing belongs in `scripts/`.
- **C++** documents every public item with Doxygen-style `/** @brief ... */` comments, which a future C++ API reference (Doxygen + Breathe) can use. Internals live in `namespace pso_detail`.
