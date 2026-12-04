# `scripts/`: tools and examples

Command-line scripts that *use* gfo. None of them is part of the installed package, and they are the only place in the project that prints. Run them from the repository root with the project environment active.

To **learn** gfo, start with the tutorials in [`examples/`](../examples/README.md) instead. The scripts here are tools.

| Group | Script | What it does |
|---|---|---|
| Build | `build.py` | Compiles the C++ extension and/or the C++ example program. |
| Example | `example_python.py` | A tour of the Python API from start to finish. |
| Post-processing | `plot_optimizer.py` | Turns a saved run folder into figures and animations. |
| Benchmark | `benchmark_pymoo.py` | gfo against pymoo's PSO: same problems, budget and coefficients. |
| Benchmark | `analyze_benchmark.py` | Turns benchmark result folders into figures, LaTeX tables and statistics. |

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
| `--no-openmp` | Build without OpenMP. `CPU_PARALLEL` then runs on one thread. |
| `--debug` | `-O0 -g`. |

It needs `pybind11` (`pip install -e ".[build]"`) and a C++23 compiler. On Windows, the GCC runtime, OpenMP and winpthread are linked statically, so the module needs no MSYS2 DLLs at run time.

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

It reads `<run>/optimizer/`, as written by `gfo.pso(..., run_dir="run1", save_loss=True, save_history=True)` or by the C++ engine, and saves to `<run>_post/optimizer/` (change it with `-o`). Which files you get depends on the run's dimension:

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

| | | |
|:-:|:-:|:-:|
| **[ GIF placeholder ]** 1D `swarm.gif` | **[ GIF placeholder ]** 2D `swarm.gif` | **[ GIF placeholder ]** 3D `swarm_3d.gif` |
| `figures/08_one_and_three_dimensions/1d/` | `figures/03_watch_the_swarm/` | `figures/08_one_and_three_dimensions/3d/` |

> Made by examples [03](../examples/03_watch_the_swarm.py) and [08](../examples/08_one_and_three_dimensions.py), which show the same steps in Python.

## Benchmark: `benchmark_pymoo.py` → `analyze_benchmark.py`

<!-- NOTE: these two scripts are still being changed; check the details below before publishing. -->

```bash
pip install -e ".[benchmark]"                                  # pymoo

python scripts/benchmark_pymoo.py --quick                      # smoke test, seconds
python scripts/benchmark_pymoo.py                              # 7 problems x d = 2, 10, 30 x 20 runs x 2000 iterations
python scripts/benchmark_pymoo.py --dims 10 --only Rastrigin Ackley --runs 5
python scripts/benchmark_pymoo.py --mode elementwise

python scripts/analyze_benchmark.py benchmark_results/<folder> [more folders] --output benchmark/study
```

**Backends** (choose with `--backends`; all run by default):

| Backend | What runs |
|---|---|
| `pymoo` | pymoo's PSO (pure Python) on the Python example problem. |
| `gfo-py` | gfo on the **same** Python problem object. |
| `gfo-cpp` | gfo on the problem's C++ twin. The whole run is in C++. |
| `gfo-py-par`, `gfo-cpp-par` | The same two with `EBackend.CPU_PARALLEL` on `--threads` threads. They give bit-identical results to their serial twins, and only the time differs. |

**What is kept equal:**
- **Budget:** `n = max(20, 10 d)` particles × `iterations`. Evaluation counts, and the points actually evaluated, are checked after every run, and a mismatch is flagged.
- **Coefficients:** inertia, both accelerations and the velocity clamp. pymoo runs with `adaptive=False` and `pertube_best=False`, and with uniform random initial positions (`--pymoo-lhs` restores its default LHS).
- **The objective:** `pymoo` and `gfo-py` call the same Python object through the same counting wrapper. `gfo-cpp`'s problem is checked against it beforehand.
- **Timing:** runs are interleaved with a rotating backend order, every backend gets a warm-up, and garbage is collected before each timed run.

`--mode vectorized` (the default) compares pymoo's `Problem` with gfo's batch objective. `--mode elementwise` compares `ElementwiseProblem` with `vectorized=False`.

**Differences that remain by design:**
- initial velocities;
- gfo moves the swarm once before its first evaluation (see `src/pso/README.md`, section 1.4);
- boundary handling: gfo clamps to the wall and reflects the velocity, while pymoo resamples and repairs.

**Output:**
- `benchmark_pymoo.py` writes `benchmark_results/<timestamp>_<mode>/` (or `--output`): `runs.csv`, `summary.csv`, `convergence.npz`, `config.json`, `speedup.png` and `accuracy.png`.
- `analyze_benchmark.py` merges any number of those folders and writes:
  - `figures/`: convergence, time and error per problem, speedup against pymoo, parallel against serial, time per evaluation, success rates;
  - `tables/`: booktabs LaTeX, ready for `\input`;
  - `stats.json`.

  It reports results only, not interpretation.

> **[ PNG placeholder ]** Speedup against pymoo: `<output>/figures/speedup_vs_dimension.png` from `analyze_benchmark.py`.
> **[ PNG placeholder ]** Parallel against serial: `<output>/figures/parallel_vs_serial.png`.

Other benchmark options: `--iterations`, `--runs`, `--tol` (success threshold, default 1e-4), `--seed-base`, `--no-objective-timing`, `--no-save`, `--no-plots`, `--show`, `-q`.
