# `src/pso/multi_swarm`: several swarms, one problem

A swarm has a hard time in many dimensions: a particle that improves in one dimension usually gets worse in others, and only the sum counts. The cooperative methods split the dimensions between several swarms, so that each one solves a smaller problem.

| Method | Swarms |
|---|---|
| `single` (default) | one swarm with all dimensions |
| `cooperative` (CPSO-S_K) | `n_swarms` part swarms, each with some of the dimensions |
| `cooperative_hybrid` (CPSO-H_K) | the same part swarms, and one full swarm with all dimensions. They exchange their best points. |

```python
multi_swarm_settings = gfo.MultiSwarmSettings("cooperative", n_swarms=6)
result = gfo.pso(objective, lo, hi, d=30, multiswarm=multi_swarm_settings)
```

- `n_swarms` is the number of part swarms (K in the paper), from 1 to `d`. By default every swarm gets about 5 dimensions, and there are at least 2 swarms.
- **`n_particles` counts per swarm.** With `n_swarms=6` and 20 particles, an iteration has 120 evaluations, or 140 with the hybrid. Compare runs with the same `result.evaluations`.
- `parallel_swarms=True` lets all swarms move at the same time (section 4). Faster, but a different algorithm. Off by default.
- The hybrid needs at least 4 particles per swarm.
- **Every multi-swarm method works with every inertia and learning method.** Each swarm applies them to itself. One combination is an error: DLS with `share_trials=False` (section 6).

Both methods are by van den Bergh and Engelbrecht [1].

| File | What it holds |
|---|---|
| `multi_swarm.hpp` | `MultiSwarmSettings` (what the user asks for), `SwarmPart` (the dimensions and particles of one swarm) and `SwarmContext` (what the swarms share). |
| `multi_swarm.cpp` | The table of methods, the default of `n_swarms`, and how the dimensions are split. |
| `../pso.hpp` | The loop over the swarms: `start_turn`, `run_turn` and `finish_turn`. |

---

## 1. Which one to use

| Your problem | Use |
|---|---|
| Few dimensions, or one minimum | `single` |
| Many dimensions that hardly influence each other | `cooperative` with many swarms, up to one per dimension |
| Many dimensions, and some belong together | `cooperative_hybrid` or `cooperative` with about 5 dimensions per swarm |
| Short runs matter: a cheap objective, or more cores than particles in a swarm | `cooperative_hybrid` with `parallel_swarms=True` |
| You don't know | try `single` and `cooperative_hybrid` with the same number of evaluations |

**Put parameters that belong together next to each other.** Neighbouring dimensions end up in the same swarm. If two dimensions depend on each other strongly and are in different swarms, neither swarm can improve alone.

Mean error of 20 runs in 30 dimensions with gfo's default settings: 20 particles per swarm, 200 000 evaluations, minimum not in the middle. S_K and H_K are the two methods with K part swarms. *Rotated* means that every dimension influences the others.

| | `single` | S_30 | S_6 | H_6 |
|---|---|---|---|---|
| Rosenbrock | 8.1e-3 | 0.20 | 2.7e-3 | **9.8e-4** |
| Rosenbrock, rotated | 0.58 | 0.65 | 0.10 | **0.094** |
| Quadric | 9.6e-16 | 0.012 | **8.7e-26** | 3.3e-20 |
| Quadric, rotated | **1.1e-13** | 29 | 0.021 | 3.9e-7 |
| Ackley | 2.6 | 5.1e-14 | 2.8e-14 | **2.0e-14** |
| Ackley, rotated | 3.1 | 18 | 4.0 | **1.5** |
| Rastrigin | 76 | **0.050** | 38 | 40 |
| Rastrigin, rotated | **79** | 206 | 106 | 108 |
| Griewank | 0.12 | 0.020 | 0.033 | **0.018** |
| Griewank, rotated | 0.020 | 0.030 | **0.016** | 0.018 |

- One dimension per swarm (S_30) is excellent on Rastrigin and Ackley, and bad on both once they are rotated.
- A few bad runs can decide a mean. On the rotated Quadric, the median of S_6 is 6.7e-16, so the mean comes from a few bad runs.
- With 20 runs, small differences mean nothing, such as those on Griewank between S_6 and H_6.

---

## 2. CPSO-S_K

The dimensions are split into K groups of neighbours. If that isn't possible equally, the first $d \bmod K$ groups get one more: 7 dimensions on 3 swarms are 3 + 2 + 2.

**The context.** The objective needs a value for every dimension, but a particle of a part swarm only has some. The others come from the context, a full point made of the global bests of all part swarms. With 5 dimensions and 2 swarms:

| | | | | | |
|---|---|---|---|---|---|
| context | $c_0$ | $c_1$ | $c_2$ | $c_3$ | $c_4$ |
| a particle $x$ of swarm 0 is evaluated at | $x_0$ | $x_1$ | $x_2$ | $c_3$ | $c_4$ |
| a particle $x$ of swarm 1 is evaluated at | $c_0$ | $c_1$ | $c_2$ | $x_0$ | $x_1$ |

**One iteration.** The swarms take turns:

1. All particles of the swarm move, with the same update rule as always, and are evaluated in the current context.
2. The personal bests are updated. If one of them beats the context, its coordinates go into the context.
3. The next swarm starts, and already uses the new context.

So the context is always a point that was really evaluated, and it never gets worse. It is the result of the run.

The first context consists of the initial positions of the first particle of every swarm.

---

## 3. CPSO-H_K

Part swarms can get stuck at points that aren't even a local minimum of the whole problem: no swarm can improve alone, but two together could. A swarm with all dimensions doesn't have this problem. So the hybrid adds one. It takes its turn after all the part swarms.

**The exchange.** In every turn, one particle of the swarm is overwritten, after its move and before its evaluation:

| Swarm | its particle is placed on |
|---|---|
| full swarm | the context |
| part swarm | its dimensions of the full swarm's global best |

- The particle is random, from the first half of the swarm, but never the one whose personal best is the global best. So the exchange can't destroy the best point, and at most half of the swarm loses its diversity.
- It keeps its velocity and its personal best. If the new position is better, it becomes the personal best as usual.
- There is no exchange as long as the other side has no finite value. So the part swarms get none in the first iteration.

The result of the run is the better one of the context and the full swarm's global best.

---

## 4. Parallel swarms

Swarms that take turns can't be evaluated together, because each one needs the context of the one before. With 6 swarms of 20 particles, only 20 evaluations can run at the same time. With `parallel_swarms=True` it is all 120, in one call for a vectorized objective. **This is our own addition, it isn't in the paper.**

**One iteration:**

1. All particles of all swarms move and are evaluated in the same context, the one of the previous iteration.
2. Every swarm updates its personal bests and its global best.
3. The improved parts go into the context together. But nobody has evaluated them together: two swarms can each be right alone and wrong as a pair. So the combined point is evaluated, which costs one evaluation. If it isn't better than the best single improvement, only that one is used.

So the context is still a point that was really evaluated, and it still never gets worse. The exchange of the hybrid works as before, with the best points of the previous iteration.

`parallel_swarms` changes the results, unlike `parallel=gfo.ParallelSettings(...)`. The two can be combined, and the result still doesn't depend on the number of cores.

**What it gains.** Time of one iteration in µs: 30 dimensions, 6 part swarms with 20 particles each, on a laptop with 16 threads.

| `cooperative` | taking turns | parallel | faster by |
|---|---|---|---|
| numpy Rastrigin, 1 core | 99 | 39 | 2.6x |
| C++ Rastrigin, 1 core | 39 | 27 | 1.5x |
| C++ Rastrigin, 8 threads | 219 | 41 | 5.3x |
| numpy Rastrigin, 8 workers | 313 | 81 | 3.9x |
| 0.1 ms per point, 8 workers | 2151 | 1811 | 1.2x |
| 1 ms per point, 8 workers | 18591 | 17184 | 1.1x |

The hybrid gains about the same. For an expensive objective the gain is small here, because 20 particles already keep 8 workers busy. It should grow once there are more cores than particles in a swarm.

**What it costs.** The setup of section 1, mean error of 20 runs. The last column gives the parallel hybrid 2.5 times the evaluations, which takes about as long as taking turns with a numpy objective on one core.

| | S_6, turns | S_6, parallel | H_6, turns | H_6, parallel | H_6, parallel, 2.5x |
|---|---|---|---|---|---|
| Rosenbrock | 2.7e-3 | 0.011 | 9.8e-4 | 8.1e-3 | 5.0e-5 |
| Rosenbrock, rotated | 0.10 | 0.17 | 0.094 | 0.12 | 0.045 |
| Quadric | 8.7e-26 | **7.3** | 3.3e-20 | 3.0e-7 | 9.0e-24 |
| Quadric, rotated | 0.021 | **180** | 3.9e-7 | 0.081 | 1.8e-6 |
| Ackley | 2.8e-14 | 2.6e-14 | 2.0e-14 | 2.1e-14 | 1.8e-14 |
| Ackley, rotated | 4.0 | 4.1 | 1.5 | 1.5 | 1.5 |
| Rastrigin | 38 | 36 | 40 | 41 | 41 |
| Rastrigin, rotated | 106 | 120 | 108 | 116 | 116 |
| Griewank | 0.033 | 0.026 | 0.018 | 0.031 | 0.031 |
| Griewank, rotated | 0.016 | 0.0075 | 0.018 | 0.014 | 0.014 |

- **Use it with the hybrid.** Per evaluation it converges more slowly when the swarms depend on each other, but in about the same time it was clearly better on Rosenbrock and Quadric, a little worse on the rotated Quadric, and about equal on the rest.
- **`cooperative` can get stuck.** On Quadric the swarms depend on each other strongly, and even 5 times the evaluations didn't help. Use it only if the dimensions hardly influence each other.

---

## 5. Compared with the paper

The setup of the paper: 30 dimensions, 10 particles per swarm, 200 000 evaluations, $c_1 = c_2 = 1.49$, velocity limit of half the range. The inertia weight is 0.72 for the standard PSO and falls linearly for the others. Mean errors, 50 runs in the paper and 25 in gfo. The rotated functions use a new rotation for every run, a chain of plane rotations by up to 45° like in Salomon [2].

| | | PSO | S_30 | H_30 | S_6 | H_6 |
|---|---|---|---|---|---|---|
| Rosenbrock | paper | 0.13 | 0.76 | 0.29 | 1.4 | 0.19 |
| | gfo | 1.2 | 0.32 | 0.20 | 0.059 | 0.020 |
| Rosenbrock, rotated | paper | 0.33 | 3.2 | 0.43 | 2.7 | 0.18 |
| | gfo | 8.4 | 1.6 | 0.91 | 1.1 | 0.74 |
| Quadric | paper | 1.1 | **2.6e-128** | **5.4e-95** | 4.6e-7 | **2.6e-66** |
| | gfo | 150 | 1.5e-3 | 6.0e-5 | 2.7e-5 | 1.5e-6 |
| Quadric, rotated | paper | 6.0e3 | 1.5e3 | 220 | 2.9e3 | 240 |
| | gfo | 190 | 3.7 | 1.2 | 0.34 | 3.3e-4 |
| Ackley | paper | 7.3 | 2.9e-14 | 2.8e-14 | 1.1e-6 | 9.4e-11 |
| | gfo | 8.1 | 1.2e-15 | 2.2e-15 | 1.2e-12 | 3.8e-14 |
| Ackley, rotated | paper | 7.5 | 17 | 14 | 0.80 | 0.82 |
| | gfo | 7.9 | 19 | 9.9 | 2.4 | 2.6 |
| Rastrigin | paper | 83 | 0 | 0 | 0.14 | 1.5 |
| | gfo | 67 | 0 | 0 | 3.7 | 7.1 |
| Rastrigin, rotated | paper | 98 | **76** | **79** | 54 | 62 |
| | gfo | 91 | 200 | 200 | 99 | 110 |
| Griewank | paper | 0.97 | 0.028 | 0.025 | 0.073 | 0.068 |
| | gfo | 1.4 | 0.047 | 0.048 | 0.053 | 0.057 |
| Griewank, rotated | paper | 0.35 | 0.051 | 0.052 | 0.064 | 0.047 |
| | gfo | 1.1 | 0.038 | 0.025 | 0.035 | 0.042 |

The main statements of the paper hold: splitting solves Ackley and Rastrigin, rotating them ruins the full split, and about 5 dimensions per swarm is a good compromise.

**The bold numbers could not be reproduced.** The Quadric function has many dependent dimensions, and the paper reaches 1e-128 with one dimension per swarm. To rule out a mistake in gfo, we wrote a second version in Python that follows the paper's pseudocode literally, without walls. On Quadric and Rastrigin, with and without rotation, it agrees with gfo and not with the paper. The paper doesn't say what range the inertia weight covers. We used 0.9 to 0.4. With 1 to 0 the results on Quadric are worse.

**Where gfo differs from the paper:**

| | Paper | gfo |
|---|---|---|
| Values of the personal bests | The pseudocode evaluates them again in the current context. | They keep the value of their own evaluation. |
| Order | evaluate, then move | move, then evaluate, as in all of gfo |
| Walls | not mentioned | reflecting, as in all of gfo |
| First context, velocity of an overwritten particle | not mentioned | see sections 2 and 3 |

Evaluating the personal bests again costs as many evaluations as the moves. With the same total number of evaluations it was not better: on these 10 functions with H_6 (8 runs each), keeping the values had at most half the mean error 3 times (Rosenbrock, rotated or not, and the rotated Quadric), and the others were close.

Because the values are kept, a personal best can have a worse value than its position would have in the current context. That is harmless: the context's value never gets worse, so an old value can never beat it by mistake.

---

## 6. How it works

**One loop for everything.** A run has a list of swarms, and a single swarm is a list of one. Each has its own particles, inertia state and learning state (`SubSwarm`), and doesn't know about the others. The velocity update, the inertia methods and the learning methods therefore contain no code for several swarms.

A **turn** is the set of swarms that move at the same time (`Turn`): one swarm, or all of them with `parallel_swarms`. Both use the same loop. What the swarms share is in two functions that run on one thread:

- `start_turn`: the global bests of the part swarms get the current value of the context, and the particles to be overwritten are chosen.
- `finish_turn`: the context gets the new global bests (`update_context`), and the inertia weights of the next turn are calculated.

**Parallel runs.** All particles of a turn move in parallel. If the swarms take turns, that is only `n_particles` evaluations to share between the cores. Use more particles per swarm or `parallel_swarms` if you have many cores, and threads or workers only if the objective is expensive enough.

**Inertia and learning methods** see only their own swarm. Ranks, success rates and exemplars never mix particles of different swarms. The weights are calculated from the state at the end of the swarm's own turn.

**DLS** evaluates its trials in the current context. With `share_trials=False`, a good trial only counts for the result of the run. But a trial of a part swarm is not a full point, and the context it was evaluated in changes later. So that combination is an error.

### Random numbers

The particles are numbered over all swarms: particle $i$ of swarm $s$ is number $s \cdot$ `n_particles` $+ i$. Each one has numbers for all $d$ dimensions, and a part swarm uses only the first ones of them. That leaves gaps, but the formula for the position stays the same as for a single swarm, and no two particles can share a number.

The exchange draws one number per iteration and swarm, at position $2^{63} + 2^{61} + \text{iteration} \cdot \text{swarms} + s$ of the stream. All other positions are listed in the [learning README](../learning/README.md#random-numbers).

### Speed

Runs with one swarm are as fast as before the multi-swarm methods were added.

Time per evaluation of a C++ Rastrigin with 1000 particles per swarm, including the objective, in ns:

| | `single` | `cooperative` | `cooperative_hybrid` |
|---|---|---|---|
| 10 dimensions, 1 core | 215 | 161 | 184 |
| 30 dimensions, 1 core | 599 | 295 | 366 |
| 100 dimensions, 1 core | 1983 | 740 | 798 |
| 100 dimensions, 4 threads | 688 | 303 | 322 |

An evaluation costs less with part swarms, because a particle moves in only some of the dimensions. For an expensive objective this makes no difference.

---

## 7. Adding a method

**Another way to split or combine swarms:**

1. Add a value to `MultiSwarmMethod`, and a row to `METHODS` in `multi_swarm.cpp`, in the same order.
2. `split_dimensions` returns the swarms of a run. Change it if the swarms should have other dimensions.
3. What happens between the turns belongs in `start_turn` and `finish_turn` in `pso.hpp`. Both are also used by the worker processes. Whatever they remember must be in `SwarmContext`, because that is the memory the processes share.
4. Random numbers need their own range of positions, written down in the overview in `learning.cpp`.
5. Add the name and parameters in `src/gfo/multi_swarm_settings.py`, and the rule in `tests/reference_multi_swarm.py`, written from the paper.

**A topology** (ring, von Neumann) doesn't belong here. It decides who a particle of a swarm learns from, so it is part of the update of one swarm ([learning README](../learning/README.md#8-adding-something-new)) and nothing in it has to know about several swarms. A ring topology with `cooperative` comes close to CCPSO2, which also shuffles the dimensions between the swarms.

---

## References

1. F. van den Bergh, A. P. Engelbrecht, "A Cooperative Approach to Particle Swarm Optimization", *IEEE Transactions on Evolutionary Computation* 8(3), pp. 225-239, 2004. [doi:10.1109/TEVC.2004.826069](https://doi.org/10.1109/TEVC.2004.826069)
2. R. Salomon, "Re-evaluating Genetic Algorithm Performance under Coordinate Rotation of Benchmark Functions", *BioSystems* 39(3), pp. 263-278, 1996.
