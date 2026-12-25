# `src/pso/learning`: what a particle learns from

A particle is pulled towards points that worked well before. This folder decides which points those are. The velocity update has two targets, one for the cognitive and one for the social influence, and a learning method decides what they are:

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(\textbf{learn from} - u_{ik}\right) + c_2 r_2 \left(\textbf{social pull} - u_{ik}\right)
$$

| Method | learn from | social pull |
|---|---|---|
| `standard` (default) | its own best | the global best |
| `comprehensive` (CLPSO) | a mix of personal bests, one particle per dimension | none |

```python
learning_settings = gfo.LearningSettings("comprehensive")
result = gfo.pso(objective, lo, hi, d=10, learning=learning_settings)
```

- Every parameter is optional. A parameter the method doesn't use is an error.
- Without `learning=`, or with `gfo.LearningSettings()`, you get the standard PSO.
- **Settings never change each other.** Every learning method works with every inertia method in `../inertia`, and choosing CLPSO leaves the inertia weight at 0.729. To get the paper's setup, combine two settings:

```python
gfo.pso(
    objective, lo, hi, d=10,
    learning=gfo.LearningSettings("comprehensive"),
    inertia=gfo.InertiaSettings("linear"),    # 0.9 to 0.4
)
```

**We recommend that combination.** With the constant weight, CLPSO was less precise on almost every problem we tried (section 3).

| File | What it holds |
|---|---|
| `learning.hpp` | `LearningSettings` (what the user asks for) and `LearningState` (what a method remembers during a run). |
| `learning.cpp` | The table of methods with their parameters and defaults, and the rules of CLPSO. |

---

## 1. Which one to use

| Your problem | Use | Why |
|---|---|---|
| One minimum, or a few wide ones | `standard` | The whole swarm runs to the best point, so it gets precise quickly. |
| Many local minima | `comprehensive` | Nobody is pulled to the global best, so one good but wrong point can't gather the swarm. |
| A small budget | `standard` | CLPSO needs time. It pays off when the swarm would otherwise get stuck. |

Median error of 40 runs with the linear inertia weight, 10 dimensions, 40 particles and 1500 iterations:

| | `standard` | `comprehensive` |
|---|---|---|
| Schwefel (many minima, the best one far from the second best) | 800 | **1.3e-8** |
| Rastrigin (about $11^{10}$ minima on a grid) | 4.0 | **1.6e-7** |
| Griewank | 0.058 | **5.2e-4** |
| Ackley | **4.4e-16** | 2.7e-6 |
| Sphere (one minimum) | **0** | 1.8e-14 |

## 2. CLPSO

From Liang, Qin, Suganthan and Baskar [1]. The formulas and rules below were checked against the paper.

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(p_{e_i(k),\,k} - u_{ik}\right)
$$

$e_i(k)$ is the **exemplar** of particle $i$ in dimension $k$: the particle whose personal best it follows there. An example with 4 dimensions:

```
particle 2 follows particle      2  5  2  0
its target                       (p2[0], p5[1], p2[2], p0[3])
```

The target is usually a point nobody has visited. It combines what different particles found in different dimensions.

`acceleration1` is the paper's $c$, and the default 1.49445 is the paper's value. `acceleration2` has nothing to act on, so setting it is an error.

### Choosing the exemplars

For every dimension:

1. Draw a random number. If it is not below the particle's learning probability $Pc_i$, follow the own best.
2. Otherwise pick two different other particles. The one with the better personal best wins (the second one on a tie).

If no dimension ended up with another particle, one random dimension follows one random other particle. So everybody always learns something from somebody else. The tournament needs two others, so CLPSO needs at least **3 particles**.

**Worked out by hand.** 5 particles, 4 dimensions, seed 1, iteration 1. The personal best values are 5, 1, 4, 2 and 3 (lower is better). Particle 4 is the last one, so its $Pc$ is 0.5:

| dimension | check | below 0.5? | first candidate | second candidate | exemplar |
|---|---|---|---|---|---|
| 0 | 0.156 | yes | $0.579 \cdot 4 = 2.3$, so 2 | $0.103 \cdot 3 = 0.3$, so 0 | 2, because 4 < 5 |
| 1 | 0.930 | no | | | 4 (itself) |
| 2 | 0.982 | no | | | 4 (itself) |
| 3 | 0.464 | yes | $0.109 \cdot 4 = 0.4$, so 0 | $0.743 \cdot 3 = 2.2$, so 2, which becomes 3 | 3, because 2 < 5 |

- Its exemplars are `2 4 4 3`.
- A candidate is a place in the list of the particles that are still allowed. In dimension 3, particles 0 and 4 are out, so the list is 1, 2, 3, and place 2 is particle 3. That way no number is ever drawn twice.

Particle 0 has a $Pc$ of 0.05, and its four checks (0.786, 0.705, 0.169, 0.802) all fail. So the last rule applies: the dimension is $0.542 \cdot 4 = 2.2$, so 2, and the particle is place $0.741 \cdot 4 = 2.96$, so 2, in the list 1, 2, 3, 4. That is particle 3, and the exemplars are `0 0 3 0`.

### The learning probability

$$
Pc_i = pc_{min} + (pc_{max} - pc_{min})\,\frac{e^{10\,i/(n-1)} - 1}{e^{10} - 1}, \qquad i = 0, \dots, n-1
$$

`pc_min` = 0.05, `pc_max` = 0.5. It rises slowly: of 30 particles, 23 have a $Pc$ below 0.1. Those mostly search on their own. The last few learn a lot from others.

### When to choose again

`refreshing_gap` = 7. A particle keeps its exemplars as long as they help. After 7 iterations in a row without improving its personal best, it chooses new ones. The count starts again at 0 after every improvement and every new choice. With `refreshing_gap=0` it chooses in every iteration.

An exemplar is a particle, not a copied point. If that particle finds something better, everybody following it aims for the new point.

## 3. Compared with the paper

The setup of the paper's Tables III and IV: 30 runs, linear inertia weight from 0.9 to 0.4. In 10 dimensions 10 particles and 30 000 evaluations, in 30 dimensions 40 particles and 200 000. Mean errors:

| | 10-D paper | 10-D gfo | 30-D paper | 30-D gfo |
|---|---|---|---|---|
| Sphere | 5.2e-29 | 1.2e-24 | 4.5e-14 | 9.1e-13 |
| Rosenbrock | 2.5 | 2.0 | 21 | 21 |
| Ackley | 4.3e-14 | 4.6e-13 | 0 | 3.6e-7 |
| Griewank | 4.6e-3 | 3.8e-3 | 3.1e-10 | 6.4e-9 |
| Rastrigin | 0 | 0.033 (29 of 30 solved) | 4.9e-10 | 1.2e-4 |
| Schwefel | 0 | 110 (12 of 30 solved) | 1.3e-12 | 1.7e-7 |

The picture is the same, and gfo is a little slower to converge. For comparison, the standard PSO with gfo's defaults has mean errors of 1.8e3 and 5.6e3 on Schwefel, and 15 and 51 on Rastrigin. With the constant weight 0.729 instead of the linear one, CLPSO has 200 and 12 on Schwefel, and 0.27 and 6.7 on Rastrigin.

**What gfo does differently:**

| | Paper | gfo |
|---|---|---|
| Leaving the box | Particles may fly out, and are not evaluated there | They stop at the wall and turn around, as with every method |
| Velocity limit | Not given | `max_velocity_rate` = 0.15 of the width |
| Personal bests | Updated one particle at a time | All at the end of the iteration. The paper expects little difference. |
| Tournament | The text leaves the particle itself out, the flowchart doesn't | Leaves it out |
| $Pc$ of the first particle | 0.05 in the formula, 0 in Figure 5 | 0.05 |
| Starting swarm | Off centre for some problems | Uniform in the box |

**The one real gap is Schwefel with only 10 particles.** We tried the rules one at a time in a separate program, 300 runs each. With gfo's rules it solves 44 %. No single change does much (40 to 50 %). Letting particles fly out, updating bests one at a time and a velocity limit of 0.5 *together* solve 87 %. Schwefel's minimum is close to a corner, where walls and short steps cost the most.

So for a problem like that, take more particles or a larger velocity limit. In gfo, `max_velocity_rate=0.5` solves 20 of 30 instead of 12, and with 40 particles and twice the evaluations (section 1) all 40 runs were solved.

## 4. Speed

One iteration on a cheap objective (shifted Sphere), in µs. Median of 5 rounds for C++ and 3 for Python, the two methods taking turns, on Linux:

| | n | d | `standard` | `comprehensive` | ratio |
|---|---|---|---|---|---|
| C++ objective, 1 thread | 50 | 10 | 5.7 | 4.7 | 0.81 |
| | 1000 | 50 | 383 | 308 | 0.88 |
| C++ objective, 8 threads | 50 | 10 | 4.0 | 4.6 | 1.10 |
| | 1000 | 10 | 29 | 39 | 1.31 |
| | 1000 | 50 | 111 | 135 | 1.21 |
| Python objective, 1 worker | 1000 | 10 | 110 | 96 | 0.86 |
| Python objective, 8 workers | 1000 | 10 | 85 | 95 | 1.15 |
| | 1000 | 50 | 176 | 200 | 1.14 |

- **On one core CLPSO is faster.** It has one random number per dimension instead of two, and that saves more than the exemplars cost.
- **On many cores it is slower**, because the personal bests are updated by one core at the end (section 5). That is at most 30 µs per iteration here. It matters only if your whole objective takes microseconds.

## 5. How it works

### The regulator

`pso_detail::update_particle` in `pso.hpp` looks at the method once per particle and chooses the two targets. `move_particle` does the rest, and is the same for every method. The compiler builds a separate version of it for each combination of targets, so a missing target costs nothing and there is no check per dimension.

### Finding an exemplar's coordinate

All personal bests sit in one long list, `pbest_pos`, one particle after the other. The coordinate of a particle in dimension $k$ is at `particle * ndims + k`. `MixedBests` uses the same formula, with the exemplar as the particle. For particle 2 with the exemplars `2 5 2 0` and 4 dimensions:

| dimension | exemplar | index | what it reads |
|---|---|---|---|
| 0 | 2 | $2 \cdot 4 + 0 = 8$ | its own best |
| 1 | 5 | $5 \cdot 4 + 1 = 21$ | the best of particle 5 |
| 2 | 2 | $2 \cdot 4 + 2 = 10$ | its own best |
| 3 | 0 | $0 \cdot 4 + 3 = 3$ | the best of particle 0 |

- The particle can change with every dimension, but `+ k` always keeps the same dimension. A coordinate never ends up in another dimension.
- An exemplar is at most $n - 1$, so the largest index is $(n - 1) \cdot d + (d - 1) = n \cdot d - 1$, the last number of the list.

### Two phases

In the standard PSO, nobody else looks at a particle's personal best during an iteration, so it is updated right after the evaluation. In CLPSO others read it. If it changed while they move, the result would depend on which thread was faster. So the iteration has two phases:

```
parallel   choose exemplars if stuck -> move -> evaluate      personal bests are only read
           ---- wait for everybody ----
serial     update the personal bests, then the global best    personal bests are only written
```

- Nothing has to be copied to make this work: the new positions are still there when phase two starts.
- With worker processes, the last one to arrive does phase two, and the values are in shared memory for it.
- Phase two could run on several threads as well. That was up to 13 % faster for 1000 particles and up to 33 % slower for 50, so it stays serial.
- The standard PSO doesn't wait, it still updates everything in one go.

### Random numbers

All of them come from the run's one stream, and every number has a fixed place:

| Positions from | Used for |
|---|---|
| 0 | starting swarm, $r_1$, $r_2$ |
| $2^{63}$ | inertia weight |
| $2^{63} + 2^{62}$ | exemplars |

Each pair of iteration and particle has its own cell of $3d + 2$ numbers there: three per dimension (the check against $Pc$, and the two candidates), and two for the case that no dimension follows another particle. Numbers that aren't needed are never calculated.

- For the same seed, CLPSO starts from the same swarm as the standard PSO.
- A run is bit for bit the same on any number of threads and workers.
- There is no limit on the size of a run. In extremely long ones (55 million iterations in 1000 dimensions), one part of the stream runs into the next and some numbers are used twice. After the last position the stream starts again at 0. The run stays reproducible.

### Memory

| | Size |
|---|---|
| exemplars | $n \cdot d$ whole numbers of 4 bytes |
| iterations without improvement | $n$ whole numbers of 4 bytes |
| $Pc$ | $n$ doubles |

About a sixth more than the swarm itself needs, and nothing for the standard PSO. Copying the exemplars' coordinates next to each other instead of storing particle numbers would need twice the memory and wouldn't follow an exemplar that improves. It was no faster for most sizes, and 13 % faster at best.

## 6. Adding something new

This is made to be extended. First fill in the facts, then write the `case`.

**Every new method:**

1. Add a value to `LearningMethod` (`learning.hpp`), and a row to `METHODS` (`learning.cpp`) at the same place in the order. The row says what the method needs: its parameters, the smallest swarm, whether it has a social pull, whether it uses exemplars, and whether particles read the personal bests of others. The two phases, the memory, the shared memory of the workers and the checks follow from that.
2. Add a `case` to `update_particle` (`pso.hpp`) that chooses the two targets.
3. Add the name to `LearningMethod` in `gfo/learning_settings.py` and to the table in its docstring.
4. Write the rule again, independently, in `tests/reference_learning.py`, test it like CLPSO in `tests/test_pso_learning.py`, and describe it here.

**A hybrid** (learn from a mix of bests *and* be pulled to the global best) has all its parts already. It is a row like the one of `comprehensive` with `.has_social_pull = true`, and:

```cpp
case LearningMethod::Hybrid:
    learning_state.refresh_exemplars(
        particle_idx,
        iteration,
        swarm_state.pbest_val,
        wyrand::stream_start(settings.seed)
    );
    move(
        MixedBests{swarm_state.pbest_pos.data(), &learning_state.exemplars[row], swarm_state.ndims},
        GlobalBest{swarm_state.gbest_pos.data()}
    );
    break;
```

**A topology** (ring, von Neumann) replaces the global best with the best neighbour. It needs `.reads_other_bests = true` and a small struct like `GlobalBest`, whose `get_target(d)` returns the coordinate of that neighbour's best.

**A new parameter** needs a field in `LearningSettings` and `LearningParameters`, a row in `FIELDS`, a line in `pso_bindings.cpp` and a field in `gfo/learning_settings.py`.

## References

1. J. J. Liang, A. K. Qin, P. N. Suganthan, S. Baskar, "Comprehensive learning particle swarm optimizer for global optimization of multimodal functions", *IEEE Transactions on Evolutionary Computation* 10(3), 2006, pp. 281-295.
