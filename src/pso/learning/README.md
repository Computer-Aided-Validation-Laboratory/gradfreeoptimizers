# `src/pso/learning`: what a particle learns from

A particle is pulled towards points that worked well before. This folder decides which points those are. The velocity update has two targets, one for the cognitive and one for the social influence, and a learning method decides what they are:

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(\textbf{learn from} - u_{ik}\right) + c_2 r_2 \left(\textbf{social pull} - u_{ik}\right)
$$

| Method | learn from | social pull |
|---|---|---|
| `standard` (default) | its own best | the global best |
| `comprehensive` (CLPSO) | a mix of personal bests, one particle per dimension | none |
| `enhanced_comprehensive` (ECLPSO) | the same mix, perturbed once the swarm agrees on a dimension | none |
| `dimensional` (DLS) | its own best, improved with coordinates of the global best | the global best |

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

**We recommend that combination.** With the constant weight, CLPSO was less precise on almost every problem we tried (section 5).

| File | What it holds |
|---|---|
| `learning.hpp` | `LearningSettings` (what the user asks for) and `LearningState` (what a method remembers during a run). |
| `learning.cpp` | The table of methods with their parameters and defaults, and the rules of CLPSO and ECLPSO. |
| `best_intervals.hpp` | The interval that all personal bests cover in every dimension, for ECLPSO. |
| `dimensional.hpp` | The learn step of DLS. |
| `../distributions.hpp` | Normally distributed random numbers, for ECLPSO. |
| `../method_settings.hpp` | What learning and inertia methods share: finding a method by name, checking its parameters, filling in the defaults. |

---

## 1. Which one to use

| Your problem | Use | Why |
|---|---|---|
| One minimum, or a few wide ones | `standard` | The whole swarm runs to the best point, so it gets precise quickly. |
| Many local minima | `comprehensive` | Nobody is pulled to the global best, so one good but wrong point can't gather the swarm. |
| Many local minima, and a precise result matters | `enhanced_comprehensive` | CLPSO that searches closely once the swarm agrees (section 3). |
| Many local minima, and the dimensions hardly influence each other | `dimensional` | It improves one dimension at a time (section 4). |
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

## 3. ECLPSO

From Yu and Zhang [2]. It is CLPSO with two additions that make the end of the search more precise. The formulas and rules were checked against the paper.

```python
gfo.pso(
    objective, lo, hi, d=10,
    learning=gfo.LearningSettings("enhanced_comprehensive"),
    inertia=gfo.InertiaSettings("linear"),    # 0.9 to 0.4, as in the paper
)
```

### When a dimension is exploited

$P^k_{min}$ and $P^k_{max}$ are the lowest and highest coordinate of all personal bests in dimension $k$. While they are close together, the swarm agrees on this dimension, and it is **exploited**:

$$
P^k_{max} - P^k_{min} \le \alpha\,(hi_k - lo_k) \qquad \text{and} \qquad P^k_{max} - P^k_{min} \le \beta
$$

`exploit_ratio` = 0.002 is $\alpha$. The paper uses 0.01. `exploit_bound` = off is $\beta$, in the units of your problem. The paper uses $\beta = 2$. It is off in gfo, because the run would otherwise depend on whether you use metres or millimetres.

- Every dimension is decided on its own, for all particles at once, after every iteration.
- As long as one particle has no personal best (only NaN so far), no dimension is exploited.

**Why not the paper's 0.01?** One percent of a wide range can still contain several minima. On Griewank with a range of 1200 it is 12 wide, and the minima are about 6 apart. The paper avoids this with $\beta$, which depends on the units, so gfo uses a smaller $\alpha$ instead. If ECLPSO still gets stuck on your problem, lower it further.

Runs with an error below 1e-6, of 24, in 30 dimensions:

| | $\alpha$ = 0.01 | 0.005 | 0.002 (default) | 0.001 | 0.01 with $\beta$ = 2 |
|---|---|---|---|---|---|
| Griewank | 2 | 12 | **24** | **24** | **24** |
| Sphere, Schwefel, Rastrigin, Ackley | 24 each | 24 each | 24 each | 24 each | 24 each |

### Part 1: the perturbation

In an exploited dimension, the target is moved randomly around the middle of the interval, and the inertia weight is fixed:

$$
v_{ik} \leftarrow w_{pbe}\, v_{ik} + c_1 r_1 \left(T - u_{ik}\right), \qquad T = p + \eta \left(\frac{P^k_{min} + P^k_{max}}{2} - p\right)
$$

$p$ is the coordinate that CLPSO would aim for. $\eta$ is a normal random number with mean 1 and standard deviation `perturbation_std` = 0.65, limited to 10 standard deviations on both sides. With $\eta = 1$ the target is exactly the middle, with $\eta = 0$ it is CLPSO's target. $w_{pbe}$ is `perturbation_inertia` = 0.5, whatever inertia method you chose.

Change these two with care: in the paper, 0.6 instead of 0.65, or 0.45 instead of 0.5, ruined the result on Sphere.

`perturbation` = True switches this part on or off.

### Part 2: ranked probabilities

In CLPSO the learning probability depends on the particle's index, so it is random who learns a lot. Here it depends on the rank $K_i$ of its personal best, from 1 for the best particle to $n$ for the worst. Good particles have less to learn.

$$
Pc_i = pc_{min} + (L - pc_{min})\,\frac{e^{10\,(K_i - 1)/(n-1)} - 1}{e^{10} - 1}, \qquad L = L_{start} + (L_{end} - L_{start}) \log_{d+1}(M + 1)
$$

$M$ is the number of dimensions that have ever been exploited. So $L$ rises from `pc_max_start` = 0.3 to `pc_max_end` = 0.75 as the search closes in. With these values it is the paper's $0.05 + 0.25 + 0.45 \log_{d+1}(M + 1)$. `pc_min` = 0.05 and `refreshing_gap` = 7 are the same as in CLPSO.

`ranked_probabilities` = True switches this part on or off. When it is off, the probabilities are those of CLPSO, with `pc_max` = 0.5.

With both parts off, the run is a CLPSO run, and `gfo.pso` warns you about it.

### Compared with the paper

The setup of the paper: 30 dimensions, 40 particles, 200 000 evaluations, linear inertia weight, 25 runs. Mean errors. *Exploited* is the mean number of dimensions that were ever exploited, for CLPSO and ECLPSO (gfo: 3 runs, $\alpha$ = 0.01 and $\beta$ = 2, as in the paper).

| | CLPSO paper | CLPSO gfo | ECLPSO paper | ECLPSO gfo, default | $\alpha$ = 0.01, $\beta$ = 2 | $\alpha$ = 0.01 | exploited, paper | exploited, gfo |
|---|---|---|---|---|---|---|---|---|
| Sphere | 2.6e-14 | 1.3e-12 | 1.0e-96 | 2.6e-28 | 5.7e-28 | 5.7e-28 | 28, 30 | 30, 30 |
| Rosenbrock | 39 | 19 | 27 | 24 | 26 | 26 | 0, 0 | 1, 1 |
| Schwefel | 3.8e-4 | 3.8e-5 | 3.8e-4 | 0 | 0 | 0 | 20, 30 | 29, 30 |
| Rastrigin | 1.9e-6 | 5.8e-5 | 0 | 1.3e-13 | 0 | 0 | 17, 30 | 29, 30 |
| Ackley | 3.2e-8 | 3.5e-7 | 3.6e-15 | 1.9e-15 | 1.6e-15 | 1.6e-15 | 29, 30 | 30, 30 |
| Griewank | 1.3e-9 | 1.0e-8 | 0 | 0 | 0 | **0.029** | 17, 30 | 14, 30 |

- With gfo's defaults and with the paper's limits, the results agree. Only $\alpha$ = 0.01 without $\beta$ gets stuck, on Griewank.
- Sphere stops at about 1e-28, because gfo stores positions as fractions of the search range. A double can't get closer to the middle of a range of 200 than about 1e-14. Most runs still hit the minimum exactly.
- The paper's 3.8e-4 on Schwefel is a rounded constant in its formula, so it means solved.
- What gfo does differently from the paper is the same as for CLPSO (section 5).

## 4. DLS

The dimensional learning strategy of Xu et al. [3], there called DLPSO. A particle doesn't aim for its personal best, but for an improved version of it, its **exemplar**.

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(x^{dl}_{ik} - u_{ik}\right) + c_2 r_2 \left(g_k - u_{ik}\right)
$$

### The learn step

Whenever a particle has improved its personal best, it builds a new exemplar $x^{dl}_i$ before its next move:

1. Start with the personal best.
2. For every dimension, put in the coordinate of the global best and evaluate the point. Keep the coordinate if the value got better.

The example of the paper, for $f(x) = \sum x_k^2$, with the global best (2, 2, 2, 4, 0):

| dimension | trial | value | kept? |
|---|---|---|---|
| | personal best (1, 0, 3, 2, 4) | 30 | |
| 0 | (**2**, 0, 3, 2, 4) | 33 | no |
| 1 | (1, **2**, 3, 2, 4) | 34 | no |
| 2 | (1, 0, **2**, 2, 4) | 25 | yes |
| 3 | (1, 0, 2, **4**, 4) | 37 | no |
| 4 | (1, 0, 2, 2, **0**) | 9 | yes |

The exemplar (1, 0, 2, 2, 0) has the value 9, better than the personal best (30) and the global best (28).

### What it costs

**Every trial is an evaluation.** A particle that learns needs up to $d$ of them, so an iteration can cost up to $d + 1$ times as much as with the other methods. Dimensions that already equal the global best are skipped. `iterations` doesn't change with this. `result.evaluations` counts everything, and the trials are not in `history.csv`.

### What happens to a good trial

A trial can be better than the global best, as in the example.

- `share_trials` = True: at the end of the iteration it becomes the global best, and attracts the whole swarm. **This is on by default.**
- `share_trials=False`: only the particle that found it uses it, through its exemplar. The others are still pulled to the old global best.

This only changes how the swarm moves. The best trial counts for `best_val`, `best_pos` and `loss_history` in both cases, so you never lose a point you paid for.

Sharing makes the swarm converge faster, so it can also settle too early. Switch it off if that happens, as on Rosenbrock below.

**The paper doesn't say which one it uses, but its results on Rastrigin and Ackley only appear with sharing.** The setup of the paper's Table 2: 30 dimensions, 20 particles, about 300 000 evaluations, 31 runs. Mean errors:

| | DLPSO, paper | `share_trials=True` (default) | `share_trials=False` | `standard` |
|---|---|---|---|---|
| Sphere | 2.6e-191 | **0** | 6.3e-28 | 1.9e-25 |
| Rosenbrock | 16 | 27 (428 000 evaluations) | **16** (555 000) | 24 |
| Schwefel | 7.6 | **1500** | 2500 | 2600 |
| Rastrigin | 0 | **1.5e-14** | 31 | 36 |
| Ackley | 1.4e-14 | **9.4e-15** | 0.037 | 4.9e-14 |
| Griewank | 0.016 | 0.021 | 0.017 | **0.016** |

- A separate small program, written directly from the paper's pseudocode, shows the same picture.
- Schwefel stays far from the paper, and we don't know why.
- The paper raises $c_2$ from 0.5 to 2.5 during the run. gfo keeps it constant. In that program it made no difference to the picture.
- The paper learns right after the evaluation. gfo learns before the next move, so it already sees the newest global best.

## 5. CLPSO compared with the paper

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

## 6. Speed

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
- **On many cores it is slower**, because the personal bests are updated by one core at the end (section 7). That is at most 30 µs per iteration here. It matters only if your whole objective takes microseconds.

**ECLPSO and DLS**, C++ objective on Linux, in µs per iteration. Median of 7 rounds. The machine was busier than for the table above, so only compare within this one:

| | n | d | `standard` | `comprehensive` | `enhanced_comprehensive` | `dimensional` | evaluations per particle, DLS |
|---|---|---|---|---|---|---|---|
| 1 thread | 50 | 10 | 6.6 | 6.1 | 7.7 | 13 | 3.4 |
| | 1000 | 10 | 95 | 89 | 158 | 185 | 3.5 |
| | 1000 | 50 | 354 | 321 | 448 | 1222 | 13.9 |
| 8 threads | 50 | 10 | 4.7 | 4.1 | 5.3 | 13 | 3.4 |
| | 1000 | 10 | 29 | 34 | 61 | 100 | 3.5 |
| | 1000 | 50 | 137 | 149 | 219 | 488 | 13.9 |

- **DLS with a cheap vectorized Python objective is slow on many workers.** Every group needs up to $d$ calls, and each has only a few points. `groups_per_worker=1` makes the calls larger. It pays off once the objective itself takes longer than a call.

## 7. How it works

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
- The standard PSO and DLS don't wait, they still update everything in one go.

### ECLPSO: who calculates what

| Step | Where |
|---|---|
| Lowest and highest personal best per dimension | In parallel. Every thread or worker includes its own particles right after their evaluation, while they are in the cache (`BestIntervals`). |
| Merging these, finding the exploited dimensions, $L$ | In phase two. Only (threads or workers) $\cdot\, d$ comparisons. |
| The rank | In parallel, only for particles that choose new exemplars, by counting the better personal bests. One count takes 0.3 µs with 1000 particles. From 2000 particles on, phase two sorts the swarm instead. |
| $\eta$ | In `move_particle`, from the second random number of the dimension, which CLPSO doesn't use. `../distributions.hpp` turns one uniform number into one normal number (Wichura's algorithm AS 241), so every number keeps its fixed place in the stream. |

The perturbation is a template parameter of `move_particle`, like the targets, so the other methods don't pay for it.

### DLS: the learn step

```
C++ objective         every thread takes the next particle -> learn       then all particles move as usual
vectorized Python     the whole swarm learns together                     then all particles move as usual
workers               take a group -> learn -> move -> evaluate -> update personal bests
```

- **The particles of a group learn together** (`learn_dimensions`). All their first trials are one call of the objective, then all second trials, and so on. Particles that are done drop out, so no call has wasted points.
- Workers have no additional waiting point. A group with many learners takes longer, and the other workers take the remaining groups.
- The final exemplar is always the best trial of its particle, so phase two only has to compare the exemplars to find the best trial.

**The rule for any new method:** in the parallel phase, read only what stays unchanged (the global best, and the personal bests of others if `reads_other_bests` is set), and write only the particle's own data. Then the result can't depend on threads or workers.

### Random numbers

All of them come from the run's one stream, and every number has a fixed place:

| Positions from | Used for |
|---|---|
| 0 | starting swarm, $r_1$, $r_2$ |
| $2^{63}$ | inertia weight |
| $2^{63} + 2^{61}$ | exchange between swarms ([multi_swarm](../multi_swarm/README.md)) |
| $2^{63} + 2^{62}$ | exemplars |

Each pair of iteration and particle has its own cell of $3d + 2$ numbers there: three per dimension (the check against $Pc$, and the two candidates), and two for the case that no dimension follows another particle. Numbers that aren't needed are never calculated. With several swarms, $d$ is the number of dimensions of the whole problem, and the particles are numbered over all swarms.

- For the same seed, CLPSO starts from the same swarm as the standard PSO.
- A run is bit for bit the same on any number of threads and workers.
- There is no limit on the size of a run. In extremely long ones (55 million iterations in 1000 dimensions), one part of the stream runs into the next and some numbers are used twice. After the last position the stream starts again at 0. The run stays reproducible.

### Memory

| | Size |
|---|---|
| exemplars | $n \cdot d$ whole numbers of 4 bytes |
| iterations without improvement | $n$ whole numbers of 4 bytes |
| $Pc$ | $n$ doubles |

For CLPSO, about a sixth more than the swarm itself needs, and nothing for the standard PSO. Copying the exemplars' coordinates next to each other instead of storing particle numbers would need twice the memory and wouldn't follow an exemplar that improves. It was no faster for most sizes, and 13 % faster at best.

ECLPSO needs the same, plus 3 numbers per dimension, and 2 per dimension for every thread or worker. DLS stores the exemplars as coordinates, $n \cdot d$ doubles, because no other particle has them.

## 8. Adding something new

This is made to be extended. First fill in the facts, then write the `case`.

**Every new method:**

1. Add a value to `LearningMethod` (`learning.hpp`), and a row to `METHODS` (`learning.cpp`) at the same place in the order. The row says what the method needs: its parameters, the smallest swarm, whether it has a social pull, whether it uses exemplars, whether particles read the personal bests of others, and whether it needs the intervals or a learn step with trials. The two phases, the memory, the shared memory of the workers and the checks follow from that.
2. Add a `case` to `update_particle` (`pso.hpp`) that chooses the two targets.
3. Add the name to `LearningMethod` in `gfo/learning_settings.py` and to the table in its docstring.
4. Write the rule again, independently, in `tests/reference_learning.py`, test it like CLPSO in `tests/test_pso_learning.py`, and describe it here.

**A hybrid** (learn from a mix of bests *and* be pulled to the global best) has all its parts already. It is a row like the one of `comprehensive` with `.has_social_pull = true`, and:

```cpp
case LearningMethod::Hybrid:
    move(
        choose_mixed_bests(),
        GlobalBest{swarm_state.gbest_pos.data()},
        NoPerturbation{}
    );
    break;
```

**A topology** (ring, von Neumann) replaces the global best with the best neighbour. It needs `.reads_other_bests = true` and a small struct like `GlobalBest`, whose `get_target(d)` returns the coordinate of that neighbour's best.

**A perturbation** of the target needs a struct like `IntervalPerturbation`, passed to `move` as the third argument. It uses the second random number, so it can't be combined with a social pull.

**A method that evaluates trial points** needs `.uses_trials = true` and a learn step like `learn_dimensions`, called at the same two places (`run_engine` and `run_worker`). A paper that does this *after* the move fits as well: after iteration $t$ is the same as before iteration $t + 1$.

**A new parameter** needs a field in `LearningSettings` and `LearningParameters`, a row in `FIELDS` and a field in `gfo/learning_settings.py`. If it only has an effect while a switch is on (or off), its row in `METHODS` names that switch, like `perturbation_std`. The checks, the text output and the Python binding use these tables (`../method_settings.hpp`).

## References

1. J. J. Liang, A. K. Qin, P. N. Suganthan, S. Baskar, "Comprehensive learning particle swarm optimizer for global optimization of multimodal functions", *IEEE Transactions on Evolutionary Computation* 10(3), 2006, pp. 281-295.
2. X. Yu, X. Zhang, "Enhanced comprehensive learning particle swarm optimization", *Applied Mathematics and Computation* 242, 2014, pp. 265-276.
3. G. Xu, Q. Cui, X. Shi, et al., "Particle swarm optimization based on dimensional learning strategy", *Swarm and Evolutionary Computation* 45, 2019, pp. 33-51.
