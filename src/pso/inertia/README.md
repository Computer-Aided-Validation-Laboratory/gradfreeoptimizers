# `src/pso/inertia`: the inertia weight

The inertia weight $w$ is the factor on a particle's previous velocity:

$$
v_{ik} \leftarrow w\, v_{ik} + c_1 r_1 \left(p_{ik} - u_{ik}\right) + c_2 r_2 \left(g_k - u_{ik}\right)
$$

A large $w$ keeps particles flying past the best points, so the swarm explores. A small $w$ lets them settle. By default gfo keeps it constant. This folder holds 13 other ways to set it. Nothing else in the optimizer changes with the method: for the same seed, every method starts from the same swarm and uses the same $r_1$ and $r_2$.

```python
inertia_settings = gfo.InertiaSettings("linear", w_start=0.9, w_end=0.4)
result = gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

result.inertia_history    # The weight of every iteration.
```

- Every parameter is optional. A parameter the method doesn't use is an error.
- `inertia=0.7` still works, and is short for `gfo.InertiaSettings("constant", weight=0.7)`.
- `inertia_history[0]` is NaN, because iteration 0 has no velocity update. The history is `None` for `iteration_fitness` and `rank`, where every particle has its own weight.

| File | What it holds |
|---|---|
| `inertia.hpp` | `InertiaSettings` (what the user asks for) and `InertiaState` (the weights of a run). |
| `inertia.cpp` | The table of methods with their parameters and defaults, and the formulas. |

---

## 1. Which one to use

**Start with the default.** A study of 18 inertia strategies on 60 problems found only the random weight on par with a constant one [1]. Our own quick comparison (section 5) points the same way: `linear`, `random` and `constant` are the best all-rounders, and no method wins everywhere. Try another one when you have a reason:

| Your problem | Worth trying | Why |
|---|---|---|
| You know the budget and want a precise final answer | `linear`, `logarithmic` | Explores first, then settles. |
| Many local minima | `linear`, `random`, `rank` | Lowest median errors on Rastrigin in 10 dimensions. |
| The objective changes during the run | `random` | Never commits to settling. It was proposed for this case [2]. gfo doesn't re-evaluate old personal bests, so they can go stale. |
| You want an answer early in the run | `exponential_1`, `success_rate` | The weight drops quickly. The price is a higher risk of settling in the wrong place. |
| Smooth problem with one minimum | `success_rate` | Lowest median error on Rosenbrock in 10 dimensions, and the most solved runs in 30. |

Methods that follow a curve stretch it over `iterations`. With twice the iterations, the weight falls half as fast.

## 2. The methods

$T$ is `iterations`, $t$ the current iteration, $n$ the number of particles. $U$ is a uniform random number on $[0, 1)$, new in every iteration.

"Formula" says where it comes from. *Checked* means it was compared with a published source. *Notes* means it follows the author's reading notes, and the original paper has not been checked again.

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

`w_start` = 0.9, `w_end` = 0.4. Drops fast: after 10 % of the run, about two thirds of the way is done. Formula: notes.

#### `exponential_2` (e2)

$$w(t) = w_{end} + (w_{start} - w_{end})\,\exp\left(-\left(\frac{t}{T/4}\right)^2\right)$$

`w_start` = 0.9, `w_end` = 0.4. Holds the start weight for a moment, then drops. It is close to `w_end` from the middle of the run. Formula: notes.

#### `exponential_regulated`

$$w(t) = (w_{max} - w_{min} - d_1)\,\exp\left(\frac{1}{1 + d_2\, t / T}\right)$$

`w_max` = 0.95, `w_min` = 0.4, `d1` = 0.2, `d2` = 7. Falls from 0.951 to 0.397. **`w_max` and `w_min` are not the limits of the weight here**, they only enter the formula. With 0.9 and 0.4, for example, it starts at 0.815. After changing a parameter, look at `inertia_history`. Formula: notes. The defaults are from memory, chosen because they give this range.

#### `logarithmic`

$$w(t) = w_{start} + (w_{end} - w_{start})\,\log_{10}\left(1 + 9\,\frac{t}{T}\right)$$

`w_start` = 0.9, `w_end` = 0.4. Falls quickly at first, then ever more slowly. Formula: gfo's own version. The factor 9 makes it end exactly on `w_end`. The published one uses 10, as far as we remember, and ends slightly below.

#### `oscillating` (OIW)

$$w(t) = \frac{w_{min} + w_{max}}{2} + \frac{w_{max} - w_{min}}{2}\cos\left(\frac{2\pi t}{P}\right), \qquad P = \frac{2 S_1}{3 + 2k}, \qquad S_1 = \text{oscillating fraction} \cdot T$$

`w_max` = 0.9, `w_min` = 0.4, `k` = 7, `oscillating_fraction` = 0.75. Waves of exploring and settling: $k + 1.5$ of them during the first $S_1$ iterations. The last wave ends at `w_min`, and the weight stays there. Every wave needs enough iterations to have a shape, so lower `k` for runs under about 100 iterations. Formula: notes. The default `k` is from memory.

### 2.2 Random weights

These are also calculated before the run, from the run's seed.

#### `random` (RIW)

$$w(t) = \frac{1}{2} + \frac{U}{2}$$

No parameters. Uniform on $[0.5, 1)$ with mean 0.75, so it switches between exploring and settling all the time. Formula: uniform version, chosen because only a uniform number gives this range and mean.

#### `chaotic_linear` (CIW, CDIW)

$$w(t) = (w_{start} - w_{end})\,\frac{T - t}{T} + w_{end}\, z_t, \qquad z_t = 4 z_{t-1}(1 - z_{t-1})$$

`w_start` = 0.9, `w_end` = 0.4. The linear decrease plus a chaotic part. The weight goes from between 0.5 and 0.9 to between 0 and 0.4, so on average it ends lower than `linear`. Formula: checked [3].

$z$ is one chaotic sequence for the whole run (the logistic map), started from a random number. It would freeze on 0, 0.25, 0.5, 0.75 or 1, which rounding can cause in long runs. gfo then restarts it from a new random number.

#### `chaotic_random` (CRIW)

$$w(t) = \frac{U}{2} + \frac{z_t}{2}$$

No parameters. Anywhere between 0 and 1, with mean 0.5. Formula: notes.

### 2.3 Weights that react to the swarm

These are calculated at the end of every iteration, for the next one.

#### `success_rate` (AIWPSO)

$$w(t + 1) = w_{min} + (w_{max} - w_{min})\,\frac{\text{particles that improved their personal best}}{n}$$

`w_max` = 1, `w_min` = 0. If many particles still improve, the best region has not been found, so the swarm keeps moving. When few do, it settles. Quick and precise on smooth problems, but it tends to settle too early on ones with many minima [4]. Formula: checked [4].

#### `rank`

$$w_i(t + 1) = w_{min} + (w_{max} - w_{min})\,\frac{\text{rank}_i}{n}$$

`w_max` = 0.9, `w_min` = 0.4. Every particle has its own weight. The one with the best personal best has rank 1 and searches nearby, the worst ones explore. Ties go to the lower particle index. It only uses the order of the values, so any objective works. Formula: checked [4].

#### `global_best`

$$w(t + 1) = \text{offset} - R\left(f(g),\ \overline{f(p)}\right)$$

`offset` = 1.1. $\overline{f(p)}$ is the mean of all personal best values, and $R$ is the bounded ratio of section 3. The weight falls as the personal bests approach the global best. **Read section 3 before using it.** Formula: notes.

#### `iteration_fitness` (DAPSO)

$$w_i(t + 1) = w_{initial} - \alpha\,(1 - h_i) + \beta s$$

$$h_i = R\left(f(p_i^{t}),\ f(p_i^{t-1})\right), \qquad s = R\left(\min_j f_j^t,\ \overline{f^t}\right)$$

`w_initial` = 1, `alpha` = 1, `beta` = 0.1. Every particle has its own weight. $h_i$ is small when a particle has just improved a lot, which lowers its weight. $s$ is close to 1 when all values of this iteration are similar, so the swarm has gathered, and raises it. **Read section 3 before using it.** Formula: checked [4].

With these published defaults the weight stays near 1 for most particles, so the swarm never settles [4]. Lower values work much better: `w_initial=0.7, alpha=0.3` solved a 10D Sphere to machine precision in our check, where the defaults stopped at an error of 0.02.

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
| `constant` | 87 % | 43 % | 30 % | 5.2 |
| `linear` | 89 % | 43 % | 11 % | 4.5 |
| `exponential_1` | 84 % | 39 % | 0 % | 8.1 |
| `exponential_2` | 87 % | 41 % | 0 % | 6.9 |
| `exponential_regulated` | 87 % | 42 % | 0 % | 7.5 |
| `logarithmic` | 86 % | 43 % | 0 % | 5.5 |
| `oscillating` | 85 % | 40 % | 12 % | 6.9 |
| `random` | 86 % | 43 % | 16 % | 4.7 |
| `chaotic_linear` | 85 % | 41 % | 0 % | 6.8 |
| `chaotic_random` | 83 % | 36 % | 0 % | 9.5 |
| `success_rate` | 78 % | 41 % | 33 % | 6.7 |
| `global_best` | 0 % | 0 % | 0 % | 13.2 |
| `iteration_fitness` | 49 % | 0 % | 0 % | 12.7 |
| `rank` | 85 % | 41 % | 0 % | 6.9 |

This is one budget on a few test functions, so small differences mean nothing. All these problems have their minimum at 0, the worst case for `global_best` (section 3).

**Speed.** With 1000 particles in 10 dimensions and a cheap Python objective, an iteration takes about 64 µs with any method but `rank`, which takes 72 µs. With 8 workers it is 76 to 83 µs, and about 96 µs for `rank`. An objective this cheap is faster without workers.

## 6. How it works

- **Known before the run** (sections 2.1 and 2.2): `InertiaState::initialize` calculates the weight of every iteration, random numbers included. The loop only reads them.
- **Reacting to the swarm** (section 2.3): the work is split in two.
  - `record_value`, in parallel: whoever evaluated a particle records what the method needs from it. For `success_rate`, every thread or worker counts its own successes, so only one number each is left to add up.
  - `finish_iteration`, serial: the last worker to finish calculates the next weights. `rank` keeps last iteration's order and only sorts the particles that improved, usually 1 to 25 %.
- **Only what is needed.** Each step has a `switch` on the method. Memory for values, rankings and weights per particle exists only for the methods that use it.
- **The same run on any number of cores.** Sums of doubles depend on their order in the last bits, so means are always added up serially, in the order of the particles.
- **Random numbers** come from the run's own stream. The optimizer uses the positions below $2^{63}$. Iteration $t$ of the inertia weight uses $2^{63} + 2t$ for $U$ and $2^{63} + 2t + 1$ to start or restart $z$.

### Adding a method

1. Add a value to `InertiaMethod` (`inertia.hpp`), and a row with its name, parameters and defaults to `METHODS` (`inertia.cpp`), at the same place in the order.
2. A new parameter also needs a field in `InertiaSettings` and `InertiaParameters`, a row in `FIELDS`, a line in `pso_bindings.cpp` and a field in `gfo/inertia_settings.py`.
3. Write the formula as a `case`: in `initialize` if it is known before the run, otherwise in `finish_iteration` (and in `record_value`, with `uses_values`, if it needs every particle's value).
4. Add the name to `InertiaMethod` in `gfo/inertia_settings.py` and to the table in its docstring.
5. Write the formula again, independently, in `tests/reference_inertia.py`, add the method to the tables in `tests/test_pso_inertia.py`, and describe it here.

The tests go through every method in `METHODS`, and fail until all of this is done. They check that the weights are right, not that the method finds a minimum.

## References

1. K. R. Harrison, A. P. Engelbrecht, B. M. Ombuki-Berman, "Inertia weight control strategies for particle swarm optimization", *Swarm Intelligence* 10(4), 2016, [doi 10.1007/s11721-016-0128-z](https://doi.org/10.1007/s11721-016-0128-z). Only summaries of the abstract were read.
2. R. Eberhart, Y. Shi, "Tracking and optimizing dynamic systems with particle swarms", *Proc. CEC*, 2001. Not checked again.
3. M. A. Arasomwan, A. O. Adewumi, "On the performance of linear decreasing inertia weight particle swarm optimization for global optimization", *The Scientific World Journal*, 2013.
4. K. R. Harrison, A. P. Engelbrecht, B. M. Ombuki-Berman, "Self-adaptive particle swarm optimization: a review and analysis of convergence", *Swarm Intelligence*, 2018. Describes AIWPSO (Nickabadi et al. 2011), rank-based inertia (Panigrahi et al. 2008) and DAPSO (Yang et al. 2007), and gives the stability condition (Poli 2009).
