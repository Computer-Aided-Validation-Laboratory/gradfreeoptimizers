# `src/pso`: the particle swarm optimizer

This folder holds the C++ engine behind `gfo.pso`. This page covers:
- the algorithm, as it is implemented;
- how random numbers are laid out so that every run is reproducible;
- the two evaluation modes and the two backends.

| File | What it holds |
|---|---|
| `pso.hpp` | Everything public: `GBSwarmTopology`, `PSOSettings`, `PSOResult`, `run_pso`, `run_pso_batch`, and the engine itself (`pso_detail::run_engine`, a template shared by both modes, with the particle update and wall reflection). |
| `pso.cpp` | The `GBSwarmTopology` constructor, which also initializes the swarm. |
| `pso_diagnostics.hpp`, `pso_diagnostics.cpp` | Everything a run reports: `PSODiagnostics` (timings), the console output and the output files (`history.csv`, `domain.csv`, `loss.csv`). Kept out of `run_engine` so the loop reads as the algorithm. |
| `wyrand.hpp` | The random number stream (wyrand). Any number in it can be computed directly from its position. |
| `pso_bindings.cpp` | The pybind11 module `gfo._pso`: settings, results, the C++ example problems and the two entry points used by `gfo.pso`. |

The Python wrapper (argument checks, choosing the mode) is in [`src/gfo/optimizer.py`](../gfo/optimizer.py).

> **[ GIF placeholder ]** The default swarm on Rastrigin (2D): it explores, then settles on the global minimum at (2, 2).
> Made by [`examples/04_tuning_the_swarm.py`](../../examples/04_tuning_the_swarm.py) → `figures/04_tuning_the_swarm/default/swarm.gif`

---

## 1. The algorithm

gfo implements the standard **global-best PSO** (gbest topology) with a velocity clamp and reflecting walls. It minimizes.

### 1.1 Search space

The swarm always moves in the unit hypercube $u \in [0, 1]^d$. The objective is evaluated at the matching physical point

$$
x_k = \mathrm{lo}_k + u_k \, (\mathrm{hi}_k - \mathrm{lo}_k), \qquad k = 1, \dots, d.
$$

This has three effects:
- Every dimension gets the same relative resolution, whatever its units. A parameter in pixels and one in [0, 1] are treated alike.
- The velocity settings (`max_velocity_rate`, `initial_velocity_rate`) are fractions of the domain width, so they don't depend on the problem.
- `result.best_pos` is mapped back to physical coordinates.

### 1.2 Initialization

For every particle $i = 1, \dots, n$ and dimension $k$:

$$
u_{ik}^{(0)} \sim \mathcal{U}[0, 1), \qquad v_{ik}^{(0)} \sim \mathcal{U}[-v_0, v_0), \qquad v_0 = \texttt{initial\_velocity\_rate}.
$$

Personal bests start at $+\infty$. The global best starts at $+\infty$.

### 1.3 One iteration

Iterations run for $t = 0, 1, \dots, T - 1$. Each particle $i$ and each dimension $k$ go through these steps:

1. **Velocity update** (skipped when $t = 0$, see 1.4):

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(p_{ik} - u_{ik}\right) + c_2 r_2 \left(g_k - u_{ik}\right), \qquad r_1, r_2 \sim \mathcal{U}[0, 1)
$$

   - $w$ is `inertia`.
   - $c_1$ is `acceleration1`, the cognitive pull towards the particle's own best $p_i$.
   - $c_2$ is `acceleration2`, the social pull towards the swarm's best $g$.
   - $r_1$ and $r_2$ are drawn fresh for every particle, dimension and iteration.

2. **Clamp:** $v_{ik} \leftarrow \mathrm{clip}(v_{ik}, -v_{\max}, v_{\max})$, where $v_{\max}$ is `max_velocity_rate`.
3. **Move:** $u_{ik} \leftarrow u_{ik} + v_{ik}$.
4. **Reflect at the walls:** if $u_{ik} < 0$, set $u_{ik} = 0$ and $v_{ik} \leftarrow -v_{ik}$. If $u_{ik} > 1$, set $u_{ik} = 1$ and $v_{ik} \leftarrow -v_{ik}$.
5. **Evaluate** $f_i = f(x(u_i))$.
6. **Personal best:** if $f_i < f(p_i)$, then $p_i \leftarrow u_i$. The comparison is strict.

Once every particle has done steps 1 to 6, the global best is updated. The particles are scanned in index order, and $g$ moves to $p_i$ only if $f(p_i) < f(g)$. Ties therefore go to the lowest index. The new global best value is appended to `loss_history`.

A run evaluates exactly $n \cdot T$ points (`result.evaluations`).

### 1.4 Details that matter

- **Burn-in at $t = 0$.** No velocity update happens in the first iteration, so every particle first moves once with its initial velocity, and only then is it evaluated. The random initial positions are never evaluated themselves. pymoo, for example, evaluates them.
- **The initial velocities are clamped too**, when the swarm is created, so a large `initial_velocity_rate` is cut to `max_velocity_rate`.
- **Order of updates.** Personal bests are updated as each particle is evaluated. The global best is updated once per iteration, after all particles. Within an iteration every particle sees the same $g$ (synchronous gbest), and that is why the particle loop can run in parallel.
- **Walls.** A particle that leaves the box is put on the wall, and its velocity in that dimension flips. It is not re-sampled, and it doesn't wrap around.
- **NaN.** `NaN < anything` is false, so a NaN value never becomes a personal or global best. If every value is NaN, the result is `best_val = inf`, and `best_pos = lo` because the global best is never set.
- **Stopping.** The only stopping rule is the iteration count. There is no tolerance-based stop.

### 1.5 Default coefficients

The defaults $w = 0.729$ and $c_1 = c_2 = 1.49445$ are the standard *constriction* values (Clerc and Kennedy 2002; Eberhart and Shi 2000). With $\varphi = c_1 + c_2 = 4.1$, the constriction factor is

$$
\chi = \frac{2}{\left|\,2 - \varphi - \sqrt{\varphi^2 - 4\varphi}\,\right|} \approx 0.7298,
$$

and the equivalent inertia form is $w = \chi$ and $c_{1,2} = \chi \cdot 2.05 \approx 1.494$. These values make the swarm converge without the velocity exploding, even without a clamp. The clamp (default 0.15 of the domain width) is a second safety net.

**What the two pulls do.** Both panels start from the same swarm (same seed). Only one coefficient differs.

| Cognitive only ($c_2 = 0$) | Social only ($c_1 = 0$) |
|:-:|:-:|
| **[ PNG placeholder ]** Every particle is a lone hill climber, and most get stuck in the nearest local minimum (best f = 2). | **[ PNG placeholder ]** No memory: the swarm herds onto the best point found so far. |
| `figures/04_tuning_the_swarm/cognitive_only/particle_paths.png` | `figures/04_tuning_the_swarm/social_only/particle_paths.png` |

**Exploration against exploitation.** The same comparison for the inertia $w$:

| Low inertia ($w = 0.3$) | High inertia ($w = 0.95$) |
|:-:|:-:|
| **[ GIF placeholder ]** Collapses within a few iterations. | **[ GIF placeholder ]** Still flying around when the budget runs out. |
| `figures/04_tuning_the_swarm/low_inertia/swarm.gif` | `figures/04_tuning_the_swarm/high_inertia/swarm.gif` |

> All made by [`examples/04_tuning_the_swarm.py`](../../examples/04_tuning_the_swarm.py), which has three more variants (slow swarm, at rest, defaults).

> **[ Diagram placeholder, hand-made ]** One iteration on a 2D sketch: the arrows $w\,v$, $c_1 r_1 (p - u)$ and $c_2 r_2 (g - u)$ adding up to the new velocity, then the clamp and a wall bounce. gfo can't produce this one; draw it, e.g. in draw.io or TikZ.

---

## 2. Random numbers and reproducibility

Every random number in a run comes from **one wyrand stream** started from the seed, and each number has a **fixed position** in that stream. No generator objects are built and no state is stored. Any thread can compute any particle's numbers directly.

### 2.1 The stream (`wyrand.hpp`)

wyrand (from wyhash, by Wang Yi, public domain) is a Weyl sequence followed by a mixing step:

$$
s_0 = \mathrm{splitmix64}(\text{seed}), \qquad
\text{state}_k = s_0 + (k + 1)\cdot \texttt{STEP} \pmod{2^{64}}, \qquad
b_k = \mathrm{mix}(\text{state}_k,\ \text{state}_k \oplus \texttt{MIX}).
$$

- `mix` is a 64 × 64 → 128-bit multiply, with the two halves XORed together.
- Number $k$ needs only $k$ itself. No earlier number has to be generated, so the stream has **random access**.
- The doubles are $\lfloor b_k / 2^{11} \rfloor \cdot 2^{-53} \in [0, 1)$: the full 53-bit precision, and never exactly 1.
- The seed goes through splitmix64's finalizer first. Without it, nearby seeds (`s` and `s + 1`) would start at nearby states and give correlated streams. The finalizer is a bijection, so different seeds still give different streams.
- The arithmetic is integer only, so every compiler and platform produces the same numbers.

### 2.2 Layout: where each number sits

The stream is split into cells of $2d$ numbers, one cell per (block, particle) pair:

- block $b = 0$ is initialization;
- block $b = t + 1$ is iteration $t$.

Cells are numbered with the **Cantor pairing** of $(b, i)$:

$$
\mathrm{cell}(b, i) = \frac{(b + i)(b + i + 1)}{2} + i, \qquad \text{first draw} = 2d \cdot \mathrm{cell}(b, i).
$$

Within a cell, dimension $k$ uses positions $2k$ and $2k + 1$:
- in block 0: the position, then the velocity;
- in an iteration block: $r_1$, then $r_2$.

The velocity is drawn even when `initial_velocity_rate = 0`, so the positions never depend on it.

> **[ Diagram placeholder, hand-made ]** A grid with blocks (iterations) on one axis and particles on the other. Each cell is numbered along the anti-diagonals in Cantor order, and each cell expands into its $2d$ numbers $(r_1, r_2)$ per dimension.

The Cantor pairing is one-to-one and doesn't need $n$ or $T$. So:

- **Results don't depend on the thread count or the backend.** Every particle's numbers are fixed before the run starts.
- **A particle's numbers don't depend on the swarm size or the run length.** Particle 3 in iteration 10 gets the same $r_1, r_2$ whether the swarm has 10 particles or 1000.
- **A run can be recreated from its seed alone.** `tests/reference_engine.py` does this in pure Python, bit for bit.

There is one limit. The last number used must sit below $2^{63}$, which caps $2d \cdot \mathrm{cell}(T, n - 1)$. A run that is too large raises `std::invalid_argument` before it starts. That limit is far beyond any practical run.

### 2.3 Bit-for-bit identical builds

`scripts/build.py` compiles with `-ffp-contract=off`, so the compiler never fuses `a * b + c` into an FMA. As a result:
- `--native` builds give the same bits as portable builds;
- the Python reference engine (element-wise numpy in the same order) matches the C++ exactly.

---

## 3. Evaluation modes

Both modes share the swarm update above. For the same objective, seed and settings they visit **exactly the same points**.

| Mode | C++ entry point | Objective signature | Used from Python by |
|---|---|---|---|
| C++ objective | `run_pso` | `double f(const double* x, size_t d)` | `gfo.pso(gfo.cpp_problems.X(), ...)`. The whole run stays in C++, with the GIL released. |
| Batch objective | `run_pso_batch` | `double f(const double* X, size_t n, size_t d, double* out)`, which returns the seconds spent inside the objective, or a negative number if it didn't measure it | `gfo.pso(python_callable, ...)`. The callable gets a fresh `(n, d)` numpy array once per iteration and returns `n` values. With `vectorized=False`, gfo calls it once per row instead. |

In C++ mode, moving a particle and evaluating it are fused into one loop body. In batch mode, the engine moves every particle, then makes **one** call for the whole swarm from the calling thread, outside any parallel region. That means the objective doesn't need to be thread safe.

## 4. Backends

`PSOSettings::backend` (Python: `backend=gfo.EBackend...`) picks how the particle loop runs:

- `Serial` (default): one thread, and no OpenMP team is started. The particle update is cheap, so this is usually fastest.
- `CpuParallel`: an OpenMP loop over particles, with `schedule(static, 1)`, on `threads` threads (all cores when not set). It pays off when one iteration's work in C++ is well above the OpenMP start-up cost of tens of microseconds, i.e. for expensive C++ objectives. In C++ mode the objective is called from several threads at once, so it **must be thread safe**.

Because of section 2, both backends give identical results for any thread count. Setting `threads` with `Serial` is an error. [`examples/07_speed_and_reproducibility.py`](../../examples/07_speed_and_reproducibility.py) runs one problem five ways (C++ serial and parallel, Python vectorized and per point) and checks that the results are identical.

<!-- TODO: add measured serial-vs-parallel numbers from scripts/analyze_benchmark.py once the benchmark settles. -->

## 5. Output

Everything is optional and off by default.

- **Files** go to `<run_dir>/<optimizer_dir>/`, by default `./optimizer/`:
  - `loss.csv` (`iteration,f`) when `save_loss`;
  - for any d, when `save_history`:
    - `history.csv` (`iteration,particle,x0,…,x{d-1},f`): one row per particle per iteration, holding exactly the physical points that were evaluated and their values;
    - `domain.csv` (`dim,lo,hi`): one row per dimension.

    The history has `n × T` rows of `d + 3` numbers written as text. For example, 500 particles in d = 50 over 1000 iterations is about 330 MB, and writing it takes longer than the optimization. So it is opt-in, and should stay off for benchmarks.

  These are the files `gfo.post` reads.
- **Console:**
  - `verbose` prints a start banner with every setting, a line every `verbose_interval` iterations, and an end summary.
  - `diagnostics` adds timing lines every `diagnostics_interval` iterations, and a final table: setup, particle update, objective calls (split into time inside the objective and data transfer), bookkeeping and output, plus parallel efficiency in C++ mode.

  From Python, the C++ output goes to `sys.stdout`, so it also shows up in notebooks.
- **Timings** are always measured (a few clock reads per iteration) and returned in `result.diagnostics`. Per-thread times need `diagnostics=True`.

## 6. Using the engine from C++

```cpp
#include "pso/pso.hpp"
#include "exampleProblems/exampleProblems.hpp"

problems::Rastrigin problem;                         // any double(const double*, size_t)
const size_t d {10};
std::vector<double> lo(d, problem.lo), hi(d, problem.hi);

PSOSettings settings;                                // every field has a default
settings.iterations = 500;
settings.backend = PSOBackend::CpuParallel;          // optional
settings.verbose = true;

PSOResult result {run_pso(problem, d, lo, hi, settings)};
```

- `run_pso_batch` takes a batch objective instead (section 3).
- Both entry points take an optional `PSOIterationHook`, `void(int iteration)`, which is called after every iteration. Throwing from it stops the run. The Python binding uses it to check for Ctrl+C.
- `default_bounds = true` ignores `lo` and `hi` and searches $[0, 1]^d$ directly.
- `spsoptimzer(...)` is the original v0.1 call signature. It is kept so old code compiles, and it always uses `CpuParallel`.
- [`src/main.cpp`](../main.cpp) is a commented example program. Build it with `python scripts/build.py --target example`.

## 7. Scope and limitations (v0.1)

- Only the global-best topology. Ring and von Neumann topologies, adaptive inertia and constraint handling are not implemented.
- Minimization only. Negate the objective to maximize.
- Box bounds only, and they must be finite with `lo < hi` in every dimension.
- A fixed budget: `iterations × n_particles` evaluations.

## References

- J. Kennedy and R. Eberhart, "Particle swarm optimization", *Proc. ICNN*, 1995.
- R. Eberhart and Y. Shi, "Comparing inertia weights and constriction factors in particle swarm optimization", *Proc. CEC*, 2000.
- M. Clerc and J. Kennedy, "The particle swarm: explosion, stability, and convergence in a multidimensional complex space", *IEEE Trans. Evol. Comput.* 6(1), 2002.
- Wang Yi, wyhash / wyrand, <https://github.com/wangyi-fudan/wyhash>.
