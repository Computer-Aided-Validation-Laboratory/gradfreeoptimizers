# `tests/`: the test suite

The suite (about 1,470 tests, pytest) answers two separate questions:

- **Verification:** does the engine compute exactly the algorithm it claims to?
- **Validation:** is that algorithm a good optimizer, i.e. does it solve problems as well as expected?

The two are kept in separate files on purpose. A verification failure means a bug. A validation failure means a loss of performance.

## Running

```bash
pip install -e ".[build,dev]"          # builds gfo, and installs pytest and the build tools
python scripts/build.py --target all   # the extension, and the C++ example for test_cpp_example.py

pytest                                 # everything, several minutes (test_pso_vs_pymoo.py is skipped without pymoo)
pytest -m "not slow"                   # quick local loop
pytest -m validation                   # only the validation tests
pytest tests/test_pso_rng.py -v        # one file
```

- Set `OPENBLAS_NUM_THREADS=1` for the full suite. Otherwise every worker process reserves about 0.5 GB for numpy's threads.
- Warnings count as errors (`filterwarnings = ["error"]` in `pyproject.toml`).
- `conftest.py` selects matplotlib's `Agg` backend, so no windows open.

**Markers** (declared in `pyproject.toml`):

| Marker | Meaning |
|---|---|
| `slow` | Takes more than a few seconds: the pymoo comparison and the C++ example program. |
| `validation` | Checks how well the optimizer solves problems, not how it computes. |

**CI** (`.github/workflows/tests.yml`) runs on every push and pull request, on Linux, Windows and macOS with Python 3.10 and 3.15. It installs gfo with pip, builds the example and runs everything except `test_pso_vs_pymoo.py`, which takes minutes. Run that file locally after `pip install -e ".[benchmark]"`.

## What each file checks

### Verification

| File | Tests | What it checks |
|---|---|---|
| `test_pso_algorithm.py` | ~33 | **The update rule itself, independent of the RNG.** Each run is replayed from the points the objective saw (`pso_testing.py`). Every step must satisfy the velocity, clamp and reflect equations for *some* $r_1, r_2 \in [0, 1)$. Negative controls check that the replay *fails* when given coefficients the run didn't use. |
| `test_pso_rng.py` | ~32 | **Random numbers and full determinism.** The stream layout gives every number its own slot. The engine's stream is exactly wyrand, and its doubles are uniform. A whole run is recreated **bit for bit** from the seed by `reference_engine.py`. A particle's numbers don't depend on swarm size, earlier runs or thread count. |
| `test_pso_modes.py` | ~43 | **Runs that must agree bit for bit:** C++ problem against vectorized against elementwise Python, serial against parallel, any thread count, with or without file and console output, and different run lengths. Also **invariance (metamorphic) properties**: rescaling the objective or domain by powers of two, or applying any strictly increasing transform to the objective, must not change which points are visited. |
| `test_pso_api.py` | ~89 | **The `gfo.pso` interface:** Python defaults equal the C++ defaults, bounds and `d` handling, the default numbers of workers and threads, every invalid input raises the right error, result shapes, the evaluation budget, the files written, and console output. |
| `test_pso_inertia.py` | ~241 | **The inertia methods:** every method gives the weights of an independent Python version, and the same run on any number of threads and workers. Also edge cases (one particle, no iterations, NaN values), and wrong settings. A new method in the C++ table is tested automatically, and fails until it has a reference. |
| `test_pso_learning.py` | ~366 | **The learning methods:** CLPSO, ECLPSO and DLS are recreated **bit for bit** by a Python version written from the papers, and combined with every inertia method. The same run on any number of threads and workers, edge cases, and wrong settings. |
| `test_pso_multi_swarm.py` | ~181 | **Several swarms:** CPSO-S_K and CPSO-H_K are recreated **bit for bit** by a Python version written from the paper, also combined with inertia and learning methods. The same run on any number of threads and workers, edge cases, and wrong settings. |
| `test_pso_workers.py` | ~153 | **Worker processes:** the same run as on one core, for different numbers of workers, threads and groups. Errors in the objective reach the main program, and a worker that died is reported and replaced. |
| `test_problems.py` | ~190 | **The example problems:** values computed by hand, independent textbook loop versions, Python against C++ agreement, and the known minima. |
| `test_pso_gold.py` | ~6 | **Regression gold:** SHA-256 hashes of every evaluated point, plus loss histories, for runs that between them use every setting. They catch *any* accidental change of results. |
| `test_post.py` | ~52 | **Post-processing:** history files of any dimension are read back correctly (cross-checked against a replay of the run). Every figure and animation builds for the dimensions it supports, and refuses the others. Animation settings are validated, and malformed files raise. |
| `test_cpp_example.py` | ~3 | **The standalone C++ program** (`examples/cpp_example.cpp`) gives the same run as the Python binding, and its files work with `gfo.post`. Marked `slow`, and skipped if `build/gfo_example` isn't built. |

### Validation

| File | Tests | What it checks |
|---|---|---|
| `test_pso_validation.py` | ~62 | It reliably solves the problems PSO is known to solve, converges at the expected (linear) rate, and beats random search with the same budget by a wide margin. It also solves textbook problems written independently of `gfo.problems`, scales the right way with swarm size, contracts onto the optimum, and handles optima on the boundary, badly scaled dimensions, noise and plateaus. CLPSO, ECLPSO, DLS and CPSO are checked on the kind of problem they are meant for. |
| `test_pso_vs_pymoo.py` | ~18 | Compared statistically with an independent implementation (pymoo's PSO) over many seeds, with the same budget and coefficients. On solvable problems gfo's success rate must not be significantly lower (one-sided Fisher exact test). On hard problems its median error must be within a factor of pymoo's. Marked `slow`, and needs pymoo. |

## Helper modules

| File | Role |
|---|---|
| `pso_testing.py` | `SwarmRecorder`, an objective wrapper that records every batch. `replay_bests`, `calc_swarm_steps` and `find_velocity_violations` rebuild the swarm from the recorded points. Replayed runs use the unit box as bounds, so physical points equal the engine's internal positions. |
| `reference_engine.py` | **The test oracle:** a pure-Python PSO engine written from the algorithm description, not translated from the C++. It includes wyrand (run sequentially, which also proves the engine's random-access formula), the stream layout, and the full update. It is slow, so it's only used for small runs. |
| `reference_inertia.py`, `reference_learning.py`, `reference_multi_swarm.py` | The same for the inertia, learning and multi-swarm methods, written from the formulas and papers. |
| `tolerances.py` | Every numerical tolerance, grouped by *why* two numbers may differ: floating-point rounding, derived rounding, file precision. Rule: use the group that matches the reason, never a looser one "to be safe". |
| `validation_targets.py` | The expected performance of each algorithm variant (success rates, error limits, convergence rates). Each value is measured over more seeds than the tests use and then given a margin. The measured value sits next to every target. |
| `conftest.py` | Sets the matplotlib backend. |

## Gold files (`gold/`)

| File | What it is | Regenerate? |
|---|---|---|
| `pso_regression_gold.json` | Trajectory hashes and loss histories from the current engine. | Only after a **deliberate** change of results (a new RNG or update rule), with `python tests/gold/generate_regression_gold.py`. Say so in the commit. |
| `archive/pso_gold_v0.1_mt19937.json` | Results of the original specklemimic optimizer, which v0.1 reproduced bit for bit. Retired when the engine switched to wyrand (2026-12-04). See `archive/README.txt`. | Never. Kept as a record. |

The regression cases use only objectives built from `+ - * /` (Sphere, Ellipsoid, Rosenbrock), so the gold is identical on every platform and numpy version. Transcendental functions differ in the last bit between math libraries.

## Known findings pinned by tests

- Schwefel's minimum sits in a corner, far from the next best basin, and that traps PSO. In 2D, random search beats gfo's PSO and pymoo's PSO alike (median error: PSO 118, random search 2.5). In 10D, PSO wins only slightly (ratio 0.83). So Schwefel is exempt from the general "beats random search" check, and `test_schwefel_beats_random_search_in_ten_dimensions` covers it instead. This is a property of the problem, not a bug.
- An all-NaN objective returns `best_val = inf` at `lo`.
- `gfo.post`'s `calc_best_path` uses `<=` on ties, while the engine uses `<`. A strict `xfail` documents the difference.

## Adding tests

- Decide first whether the test is verification (exact, or with a tolerance from `tolerances.py`) or validation (a target in `validation_targets.py`, measured with a margin). Then put it in the matching file.
- Prefer `pytest.mark.parametrize` and fixtures over loops and copied code.
- For anything that depends on random numbers, prefer a replay (RNG-agnostic) or the reference engine over hard-coded values.
- Mark anything slower than a few seconds as `slow`.
