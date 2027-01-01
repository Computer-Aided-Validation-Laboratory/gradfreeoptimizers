# `scripts/`: tools

Command-line scripts that *use* gfo. None of them is part of the installed package. Run them from the repository root with the project environment active.

To **learn** gfo, start with the tutorials in [`examples/`](../examples/README.md) instead. The scripts here are tools.

| Group | Script | What it does |
|---|---|---|
| Build | `build.py` | Compiles the C++ extension and/or the C++ example program. |
| Example | `example_python.py` | A tour of the Python API from start to finish. |
| Post-processing | `plot_optimizer.py` | Turns a saved run folder into figures and animations. |
| Comparison | `compare_inertia.py` | Compares all inertia methods: solved problems, errors and time. |

The benchmark against pymoo and pygmo is in [`benchmarks/`](#benchmark-benchmarks).

---

## Build: `build.py`

```bash
python scripts/build.py                           # extension -> src/gfo/_pso<suffix>, then an import check
python scripts/build.py --target example          # C++ example -> build/gfo_example(.exe)
python scripts/build.py --target all --native     # both, tuned for this CPU
```

| Option | Effect |
|---|---|
| `--target extension\|example\|all` | What to build (default `extension`). |
| `--cxx PATH` | The compiler. Default: `$CXX`, then MSYS2 `C:/msys64/ucrt64/bin/g++.exe` on Windows, then `g++`. |
| `--native` | `-march=native`. Results stay bit-identical (no FMA contraction), but the binary may not run on other CPUs. |
| `--no-openmp` | Build without OpenMP. Everything then runs on one thread, whatever `threads` is. Worker processes still work. |
| `--debug` | `-O0 -g`. |

It runs CMake with the sources and flags from `CMakeLists.txt`, and only compiles what changed. It needs `pybind11`, `cmake` and `ninja` (`pip install -e ".[build]"`) and a C++23 compiler. On Windows, the GCC runtime, OpenMP and winpthread are linked statically, so the module needs no MSYS2 DLLs at run time.

## Example: `example_python.py`

> Note for the rewrite: this overlaps with `examples/01` to `03`. Consider moving it to `examples/` or deleting it.

```bash
python scripts/example_python.py             # everything except the animations
python scripts/example_python.py --animate   # also render the GIFs (slow)
```

1. Rastrigin in 10D as a **Python** objective: the swarm update runs in C++, and Python evaluates the whole swarm once per iteration.
2. The same problem as a **C++** problem: the whole run stays in C++. The script prints both timings.
3. **Your own objective**, first vectorized, then one point at a time (`vectorized=False`).
4. A verbose 2D Ackley run with diagnostics, **saved to disk** in `python_example_run/` and turned into figures in `python_example_run_post/` by `gfo.post`.

## Post-processing: `plot_optimizer.py`

```bash
python scripts/plot_optimizer.py -r run1
python scripts/plot_optimizer.py -r run1 --labels "Size (px)" "Ratio" --no-animations
python scripts/plot_optimizer.py -r run1 --max-frames 60 --fps 20     # shorter, faster animations
python scripts/plot_optimizer.py -r cpp_example_run --format mp4
```

It reads `<run>/optimizer/`, as written by `gfo.pso(..., run_dir="run1", save_loss=True, save_history=True)` or by the C++ engine, and saves to `<run>_post/optimizer/` (change it with `-o`). Which figures a run gets depends on its dimension.

| d | Files |
|---|---|
| any | `loss_curve.png` (needs only `loss.csv`) |
| 1 | `landscape.png`, `space_time.png`, `swarm.gif` |
| 2 | `particle_paths.png`, `contour_final.png`, `contour_explored.png`, `space_time.png`, `swarm.gif`, `landscape_3d.gif` |
| 3 | `space_time.png`, `pair_projections.png`, `swarm_3d.gif` |
| 4 to 12 | `space_time.png`, plus `pair_projections.png` up to d = 6 |

Animations are GIF by default, or `.mp4` with `--format mp4` (which needs ffmpeg). They're the slow part: the 2D landscape and the 3D swarm take up to a minute each at the default 120 frames.

| Option | Effect |
|---|---|
| `--labels A B ...` | One axis label per parameter (default: x, y, z for d ≤ 3, else x0, x1, …). |
| `--max-frames N`, `--fps F` | Animation length and speed (default 120 frames at 12 fps). Render time grows with the frame count. |
| `--cloud-opacity WORST BEST` | 3D runs: opacity of the explored-point cloud for the worst and best point (default 0.02 0.5; try 0.15 0.9 for full colour). |
| `--no-static`, `--no-animations` | Skip either group. |
| `--optimizer-dir NAME` | If the run used another `optimizer_dir`. |

The script is a thin wrapper around `gfo.post.save_optimizer_figures`.

> Made by examples [03](../examples/03_watch_the_swarm.py) and [08](../examples/08_one_and_three_dimensions.py), which show the same steps in Python.

## Comparison: `compare_inertia.py`

```bash
python scripts/compare_inertia.py
python scripts/compare_inertia.py --seeds 10 --iterations 1000
```

Runs all 14 inertia methods with their default parameters on the C++ example problems (30 seeds and 500 iterations by default). It prints three Markdown tables: how often each method solved a problem, the median errors in 10 dimensions, and the time of one iteration. The results are discussed in [src/pso/inertia/README.md](../src/pso/inertia/README.md#5-quick-comparison).

## Benchmark: `benchmarks/`

The benchmark has its own folder at the repository root. It compares gfo with the PSOs of pymoo and pygmo.

```bash
pip install -e ".[benchmark]"                                                          # pymoo

python benchmarks/run_benchmark.py --group point --quick --output results/smoke        # short test
python benchmarks/run_benchmark.py --group vectorized --output results/vectorized      # full run
python benchmarks/run_benchmark.py --group cpp --dims 10 30 --output results/cpp

python benchmarks/analyze_results.py results/cpp results/vectorized --output summary
```

pygmo only runs on Linux (WSL on Windows) and isn't part of the extra. It needs NumPy < 2. Without it, choose the other setups with `--setups`, such as `--setups pymoo gfo-py gfo-py-workers`.

**Groups** (`--group`), by how the objective is called:

| Group | Objective | Libraries |
|---|---|---|
| `cpp` | in C++ | pygmo, gfo |
| `vectorized` | Python, many points per call | pymoo, pygmo, gfo |
| `point` | Python, one point per call | pymoo, pygmo, gfo |

Each group runs every library on one core and on several. `benchmarks/harness/registry.py` lists all setups.

**What is kept equal:**
- **Budget:** `n = max(20, 10 d)` particles × `iterations`. Evaluation counts are checked after every run, from the library and from the points the objective saw.
- **Coefficients:** inertia, both accelerations and the velocity clamp.
- **The objective:** the same Python object, or the same formula and bounds in C++, checked on random points beforehand.
- **Timing:** every setup gets a warm-up, the setups take turns in rotating order, and garbage is collected before each timed run.

**Differences that remain by design:**
- initial velocities;
- gfo moves the swarm once before its first evaluation (see `src/pso/README.md`, section 1.4);
- boundary handling: gfo clamps to the wall and reflects the velocity, while pymoo resamples and repairs.

Results are saved after every problem and dimension, so the same command continues an interrupted benchmark. `analyze_results.py` writes `summary.csv` (times, speedups, successes, errors and p-values) and one `speedup_<group>.png` per group. It reports results only, not interpretation.

Other options of `run_benchmark.py`: `--problems`, `--dims` (default 2, 10, 30, 50), `--iterations` (default 1000), `--runs` (default 10), `--heavy-runs`, `--cores`, `-q`.
