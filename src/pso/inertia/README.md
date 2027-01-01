# `src/pso/inertia`: the inertia weight

The inertia weight $w$ is the factor on a particle's previous velocity:

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(p_{ik} - u_{ik}\right) + c_2 r_2 \left(g_k - u_{ik}\right)
$$

A large $w$ keeps particles flying past the best points, so the swarm explores. A small $w$ lets them settle. By default gfo keeps it constant. This folder holds 13 other ways to set it. Nothing else in the optimizer changes with the method: for the same seed, every method starts from the same swarm and uses the same $r_1$ and $r_2$.

```python
inertia_settings = gfo.InertiaSettings("linear", w_start=0.9, w_end=0.4)
result = gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

result.inertia_history    # The inertia weight of every iteration.

from gfo import post

fig = post.plot_inertia_curve(result.inertia_history)    # The same as a graph.
```

- Every parameter is optional. A parameter the method doesn't use is an error.
- Without `inertia=`, or with `gfo.InertiaSettings()`, the weight is constant: 0.729.
- `inertia=0.7` is short for `gfo.InertiaSettings("constant", weight=0.7)`.
- `inertia_history[0]` is NaN, because iteration 0 has no velocity update. The history is `None` for `iteration_fitness` and `rank`, where every particle has its own weight.

| File | What it holds |
|---|---|
| `inertia.hpp` | `InertiaSettings` (what the user asks for) and `InertiaState` (the inertia weights of a run). |
| `inertia.cpp` | The table of methods with their parameters and defaults, and the formulas. |

---

## 1. Which one to use

**Start with the default.** A study of 18 inertia strategies on 60 problems found only the random weight on par with a constant one [1]. Our own quick comparison (section 5) points the same way: `exponential_regulated`, `linear`, `random`, `iteration_fitness` and `constant` are the best all-rounders, and no method wins everywhere. Try another one when you have a reason:

| Your problem | Worth trying | Why |
|---|---|---|
| You know the budget and want a precise final answer | `linear`, `logarithmic` | Explores first, then settles. |
| Many local minima | `exponential_regulated`, `linear`, `random` | Lowest median errors on Rastrigin in 10 dimensions. |
| The objective changes during the run | `random` | Never commits to settling. It was proposed for this case [2]. gfo doesn't re-evaluate old personal bests, so they can go stale. |
| You want an answer early in the run | `exponential_1`, `success_rate` | The weight drops quickly. The price is a higher risk of settling in the wrong place. |
| Smooth problem with one minimum | `success_rate`, `iteration_fitness` | Lowest median errors on Rosenbrock in 10 dimensions, and the most solved runs in 30. |

Methods that follow a curve stretch it over `iterations`. With twice the iterations, the weight falls half as fast.

## 2. The methods

$T$ is `iterations`, $t$ the current iteration, $n$ the number of particles. $U$ is a uniform random number on $[0, 1)$, new in every iteration.

"Formula" says where it comes from. *Checked* means it was compared with a published review ([3], [4] or [5]). The paper that introduced the method is named too.

### 2.1 Fixed curves

These are calculated before the run starts.

#### `constant`

$$w = \text{weight}$$

`weight` = 0.729, the Clerc-Kennedy constriction value. Together with the default accelerations it makes the swarm converge.

#### `linear` (LDIW)

$$w(t) = w_{start} - (w_{start} - w_{end})\,\frac{t}{T}$$

`w_start` = 0.9, `w_end` = 0.4. The classic: from exploring to settling at a steady pace. With `w_start` < `w_end` the weight increases, and this holds for every method with these two parameters. Formula: checked [3].

#### `exponential_1` (e1)

$$w(t) = w_{end} + (w_{start} - w_{end})\,\exp\left(-\frac{t}{T/10}\right)$$

`w_start` = 0.9, `w_end` = 0.4. Drops fast: after 10 % of the run, about two thirds of the way is done. Formula: checked [5], from Chen et al. [6].

#### `exponential_2` (e2)

$$w(t) = w_{end} + (w_{start} - w_{end})\,\exp\left(-\left(\frac{t}{T/4}\right)^2\right)$$

`w_start` = 0.9, `w_end` = 0.4. Holds the start weight for a moment, then drops. It is close to `w_end` from the middle of the run. Formula: checked [5], from Chen et al. [6].

#### `exponential_regulated`

$$w(t) = (w_{max} - w_{min} - d_1)\,\exp\left(\frac{1}{1 + d_2\, t / T}\right)$$

`w_max` = 0.9, `w_min` = 0.4, `d1` = 0.15, `d2` = 1. Falls from 0.951 to 0.577. A larger `d2` falls further and faster (0.397 for `d2` = 7), a larger `d1` lowers the whole curve. **`w_max` and `w_min` are not the limits of the weight here**, they only enter the formula. After changing a parameter, look at `inertia_history`. Formula: checked [5], from Li and Gao [7]. The review gives no values for `d1` and `d2`, so ours were chosen by trying 42 combinations on seven test problems.

#### `logarithmic`

$$w(t) = w_{start} + (w_{end} - w_{start})\,\log_{10}\left(1 + 9\,\frac{t}{T}\right)$$

`w_start` = 0.9, `w_end` = 0.4. Falls quickly at first, then ever more slowly. Formula: gfo's own version. The published one is $\log_{10}(a + 10\,t/T)$ with a parameter $a$ [5], from Gao et al. [8]. For $a = 1$ it ends slightly below `w_end`, at 0.379. With the factor 9 it ends exactly on it.

#### `oscillating` (OIW)

$$w(t) = \frac{w_{min} + w_{max}}{2} + \frac{w_{max} - w_{min}}{2}\cos\left(\frac{2\pi t}{P}\right), \qquad P = \frac{2 S_1}{3 + 2k}, \qquad S_1 = \text{oscillating fraction} \cdot T$$

`w_max` = 0.9, `w_min` = 0.4, `k` = 7, `oscillating_fraction` = 0.75. Waves of exploring and settling: $k + 1.5$ of them during the first $S_1$ iterations. The last wave ends at `w_min`, and the weight stays there. Every wave needs enough iterations to have a shape, so lower `k` for runs under about 100 iterations. Formula and `oscillating_fraction`: checked [5] and the author's notes, from Kentzoglanakis and Poole [9]. The review gives no value for `k`. In our tests between 0 and 25 it made little difference.

### 2.2 Random weights

These are also calculated before the run, from the run's seed.

#### `random` (RIW)

$$w(t) = \frac{1}{2} + \frac{U}{2}$$

No parameters. Uniform on $[0.5, 1)$ with mean 0.75, so it switches between exploring and settling all the time. Formula: checked [5], from Eberhart and Shi [2]. The random number is uniform, not normal: only that gives this range and mean.

#### `chaotic_linear` (CIW, CDIW)

$$w(t) = (w_{start} - w_{end})\,\frac{T - t}{T} + w_{end}\, z_t, \qquad z_t = 4 z_{t-1}(1 - z_{t-1})$$

`w_start` = 0.9, `w_end` = 0.4. The linear decrease plus a chaotic part. The weight goes from between 0.5 and 0.9 to between 0 and 0.4, so on average it ends lower than `linear`. Formula: checked [3].

$z$ is one chaotic sequence for the whole run (the logistic map), started from a random number. It would freeze on 0, 0.25, 0.5, 0.75 or 1, which rounding can cause in long runs. gfo then restarts it from a new random number.

#### `chaotic_random` (CRIW)

$$w(t) = \frac{U}{2} + \frac{z_t}{2}$$

No parameters. Anywhere between 0 and 1, with mean 0.5. Formula: checked [5], from Feng et al. [10].

### 2.3 Weights that react to the swarm

These are calculated at the end of every iteration, for the next one.

#### `success_rate` (AIWPSO)

$$w(t + 1) = w_{min} + (w_{max} - w_{min})\,\frac{\text{particles that improved their personal best}}{n}$$

`w_max` = 1, `w_min` = 0. If many particles still improve, the best region has not been found, so the swarm keeps moving. When few do, it settles. Quick and precise on smooth problems, but it tends to settle too early on ones with many minima [4]. Formula: checked [4], from Nickabadi et al.

**What counts as a success:** the particle improved its own *personal best* in this iteration, $f(p_i^{t}) < f(p_i^{t-1})$. This is the definition in the review [4]. It does **not** mean that the new position is better than the particle's previous position. A particle that climbs back towards its best but doesn't beat it moves to a better place, and still is no success. Counting those would give more successes, and so a larger inertia weight.

#### `rank`

$$w_i(t + 1) = w_{min} + (w_{max} - w_{min})\,\frac{\text{rank}_i}{n}$$

`w_max` = 0.9, `w_min` = 0.4. Every particle has its own weight. The one with the best personal best has rank 1 and searches nearby, the worst ones explore. Ties go to the lower particle index. It only uses the order of the values, so any objective works. Formula: checked [4].

#### `global_best`

$$w(t + 1) = \text{offset} - R\left(f(g),\ \overline{f(p)}\right)$$

`offset` = 1.1. $\overline{f(p)}$ is the mean of all personal best values, and $R$ is the bounded ratio of section 3. The weight falls as the personal bests approach the global best. **Read section 3 before using it.** Formula: checked [5], from Arumugam and Rao [11]. The review divides by each particle's own personal best, gfo by the mean over the swarm, so all particles share one weight.

#### `iteration_fitness` (DAPSO)

$$w_i(t + 1) = w_{initial} - \alpha\,(1 - h_i) + \beta s$$

$$h_i = R\left(f(p_i^{t}),\ f(p_i^{t-1})\right), \qquad s = R\left(\min_j f_j^t,\ \overline{f^t}\right)$$

`w_initial` = 0.65, `alpha` = 0.3, `beta` = 0.1. Every particle has its own weight. $h_i$ is small when a particle has just improved a lot, which lowers its weight. $s$ is close to 1 when all values of this iteration are similar, so the swarm has gathered, and raises it. **Read section 3 before using it.** Formula: checked [4].

**These are not the published values**, which are `w_initial=1, alpha=1, beta=0.1` [4]. With those the weight stays near 1 for most particles, so the swarm never settles. On seven test problems they solved 16 % of the runs, ours 49 %. With ours the weight stays between 0.35 and 0.75.

## 3. Negative objectives: the bounded ratio

`global_best` and `iteration_fitness` compare objective values by dividing them. As published, that only works for positive values. With a global best of −10 and a mean of −5, `global_best` would give $w = 1.1 - 2 = -0.9$, and at a minimum of 0 it can become 0/0.

gfo uses this ratio instead:

$$
R(a, b) = \frac{\min(|a|, |b|)}{\max(|a|, |b|)}, \qquad R = 0 \text{ for opposite signs}, \qquad R(a, a) = 1
$$

- For positive values it is exactly the published formula.
- It is always between 0 and 1. So `global_best` stays between `offset` − 1 and `offset`, and `iteration_fitness` between $w_{initial} - \alpha$ and $w_{initial} + \beta$, for any objective.
- inf and NaN values are left out of the means. If no value is finite, $R$ is 0. A particle's first personal best has nothing to be compared with, so $h_i = 1$.

**The result still depends on where zero is.** Adding a constant to the objective doesn't move its minimum, but it changes these two methods. On a 10D Sphere, `global_best` behaves like this:

| Objective | Weight late in the run | What happens |
|---|---|---|
| $\sum x^2$ (minimum 0) | about 0.95 | Never settles. |
| $\sum x^2 + 100$ | 0.10 | Stops moving too early. |

All other methods give the same run for both, except for rounding.

## 4. Stability

With accelerations $c_1$ and $c_2$, the swarm contracts only if [4]

$$
c_1 + c_2 < \frac{24\,(1 - w^2)}{7 - 5w}
$$

For the default $c_1 = c_2 = 1.49445$ that means $w$ below about **0.786**. Above it the particles spread out. That can be on purpose: a `linear` run from 0.9 to 0.4 expands during its first 23 %, then contracts. The velocity clamp and the walls keep the swarm in the box in any case.

If you raise the accelerations, this limit drops: for $c_1 = c_2 = 1.7$ it is about 0.72.

## 5. Quick comparison

Made with `python scripts/compare_inertia.py`, which also prints the median errors per problem: default parameters, 500 iterations, $20 + 2d$ particles, 30 seeds, 7 problems. *Solved* means an error below $10^{-8}$. *Mean place* ranks the 14 methods by their median error on every problem and dimension (1 is best).

| Method | solved, d = 2 | solved, d = 10 | solved, d = 30 | mean place |
|---|---|---|---|---|
| `constant` | 87 % | 43 % | 30 % | 6.0 |
| `linear` | 89 % | 43 % | 11 % | 5.4 |
| `exponential_1` | 84 % | 39 % | 0 % | 8.8 |
| `exponential_2` | 87 % | 41 % | 0 % | 7.8 |
| `exponential_regulated` | 90 % | 43 % | 27 % | 4.7 |
| `logarithmic` | 86 % | 43 % | 0 % | 6.4 |
| `oscillating` | 85 % | 40 % | 12 % | 7.7 |
| `random` | 86 % | 43 % | 16 % | 5.6 |
| `chaotic_linear` | 85 % | 41 % | 0 % | 7.9 |
| `chaotic_random` | 83 % | 36 % | 0 % | 10.2 |
| `success_rate` | 78 % | 41 % | 33 % | 7.4 |
| `global_best` | 0 % | 0 % | 0 % | 13.7 |
| `iteration_fitness` | 84 % | 43 % | 35 % | 5.6 |
| `rank` | 85 % | 41 % | 0 % | 7.8 |

This is one budget on a few test functions, so small differences mean nothing. The defaults of `exponential_regulated` and `iteration_fitness` were chosen on these same problems, which gives them an advantage here. All these problems have their minimum at 0, the worst case for `global_best` (section 3).

**Speed.** With 1000 particles in 10 dimensions and a cheap Python objective, an iteration takes 60 to 68 µs with any method but `rank`, which takes 73 µs. With 8 workers it is 78 to 83 µs, and 96 µs for `rank`. An objective this cheap is faster without workers.

## 6. How it works

- **Known before the run** (sections 2.1 and 2.2): `InertiaState::initialize` calculates the weight of every iteration, random numbers included. The loop only reads them.
- **Reacting to the swarm** (section 2.3): the work is split in two.
  - `record_value`, in parallel: whoever evaluated a particle records what the method needs from it. For `success_rate`, every thread or worker counts its own successes, so only one number each is left to add up.
  - `finish_iteration`, serial: the last worker to finish calculates the next weights. `rank` keeps last iteration's order and only sorts the particles that improved, usually 1 to 25 %.
- **Only what is needed.** Each step has a `switch` on the method. Memory for values, rankings and weights per particle exists only for the methods that use it.
- **The same run on any number of cores.** Sums of doubles depend on their order in the last bits, so means are always added up serially, in the order of the particles.
- **Random numbers** come from the run's own stream. The optimizer uses the positions below $2^{63}$. Iteration $t$ of the inertia weight uses $2^{63} + 2t$ for $U$ and $2^{63} + 2t + 1$ to start or restart $z$.

### Two parts for the per-particle methods

With `iteration_fitness` and `rank`, a particle's inertia weight is the sum of a part all particles have in common and a part of its own:

$$w_i = \text{common inertia} + \text{particle inertia}_i$$

An example for `iteration_fitness` with the published values, `w_initial` = 1, `alpha` = 1 and `beta` = 0.1:

- $s = 0.5$, so the common part is $w_{initial} + \beta s = 1 + 0.1 \cdot 0.5 = 1.05$.
- Particle 3 improved its best from 10 to 8, so $h_3 = 0.8$ and its own part is $-\alpha(1 - h_3) = -0.2$. It gets $w = 0.85$.
- A particle that didn't improve has $h_i = 1$ and its own part is 0. It gets $w = 1.05$.

They are stored apart because they are known at different times. $h_i$ is known as soon as particle $i$ is evaluated, so the threads and workers write it in parallel. $s$ needs the whole swarm, and is then one number to set instead of a loop over all particles. For `rank`, the common part is always `w_min`.

### How `rank` keeps the order

Five particles, best first. Only D improved, and is now better than B:

```
last iteration:   A  B  C  D  E
take D out:       A  B  C  E         improved: D
merge D back:     A  D  B  C  E
```

Only the improved particles are sorted, then merged back in one pass. One iteration with 1000 particles on 8 threads, measured with a prototype of the loop:

| | 30 % improve | 5 % improve |
|---|---|---|
| no ranking | 4 µs | 3 µs |
| sort everybody | 62 µs | 61 µs |
| **sort only the improved ones** | **24 µs** | **10 µs** |

### Memory

| Methods | Doubles stored |
|---|---|
| all but the two below | 1 per iteration |
| `iteration_fitness` | 2 per particle, + 1 |
| `rank` | 5 per particle, + 1 |

- **Random sequences** are drawn once before the run, and only the finished weight is kept, not $U$ and $z$. That is 8 KB for 1000 iterations and 8 MB for a million, whatever the number of particles and dimensions. $r_1$ and $r_2$ are never stored, but calculated when they are needed.
- **Cache lines.** A core loads memory in blocks of 64 bytes (8 doubles). When one core writes to a block, every other core using it has to load it again, even if it needs a different number. All cores read the common inertia for every particle, so it gets a block of its own, away from the particles' own parts that are being written. This is only about speed and never changes a result.

### Adding a method

1. Add a value to `InertiaMethod` (`inertia.hpp`), and a row with its name, parameters and defaults to `METHODS` (`inertia.cpp`), at the same place in the order.
2. A new parameter also needs a field in `InertiaSettings` and `InertiaParameters`, a row in `FIELDS` and a field in `gfo/inertia_settings.py`. The checks, the text output and the Python binding use these tables (`../method_settings.hpp`).
3. Write the formula as a `case`: in `initialize` if it is known before the run, otherwise in `finish_iteration` (and in `record_value`, with `uses_values`, if it needs every particle's value).
4. Add the name to `InertiaMethod` in `gfo/inertia_settings.py` and to the table in its docstring.
5. Write the formula again, independently, in `tests/reference_inertia.py`, add the method to the tables in `tests/test_pso_inertia.py`, and describe it here.

The tests go through every method in `METHODS`, and fail until all of this is done. They check that the weights are right, not that the method finds a minimum.

## References

1. K. R. Harrison, A. P. Engelbrecht, B. M. Ombuki-Berman, "Inertia weight control strategies for particle swarm optimization", *Swarm Intelligence* 10(4), 2016, [doi 10.1007/s11721-016-0128-z](https://doi.org/10.1007/s11721-016-0128-z). Only summaries of the abstract were read.
2. R. Eberhart, Y. Shi, "Tracking and optimizing dynamic systems with particle swarms", *Proc. CEC*, 2001. Not checked again.
3. M. A. Arasomwan, A. O. Adewumi, "On the performance of linear decreasing inertia weight particle swarm optimization for global optimization", *The Scientific World Journal*, 2013.
4. K. R. Harrison, A. P. Engelbrecht, B. M. Ombuki-Berman, "Self-adaptive particle swarm optimization: a review and analysis of convergence", *Swarm Intelligence*, 2018. Describes AIWPSO (Nickabadi et al. 2011), rank-based inertia (Panigrahi et al. 2008) and DAPSO (Yang et al. 2007), and gives the stability condition (Poli 2009).
5. J. C. Bansal et al., "Inertia weight strategies in particle swarm optimization", *Proc. NaBIC*, 2011.
6. G. Chen et al., "Natural exponential inertia weight strategy in particle swarm optimization", *Proc. WCICA*, 2006.
7. H. R. Li, Y. L. Gao, "Particle swarm optimization algorithm with exponent decreasing inertia weight and stochastic mutation", *Proc. ICIC*, 2009.
8. Y. Gao, X. An, J. Liu, "A particle swarm optimization algorithm with logarithm decreasing inertia weight and chaos mutation", *Proc. CIS*, 2008.
9. K. Kentzoglanakis, M. Poole, "Particle swarm optimization with an oscillating inertia weight", *Proc. GECCO*, 2009.
10. Y. Feng et al., "Chaotic inertia weight in particle swarm optimization", *Proc. ICICIC*, 2007.
11. M. S. Arumugam, M. V. C. Rao, "On the performance of the particle swarm optimization algorithm with various inertia weight variants for computing optimal control of a class of hybrid systems", *Discrete Dynamics in Nature and Society*, 2006.

[2] and [6] to [11] are cited as in the review [5], they were not read.
