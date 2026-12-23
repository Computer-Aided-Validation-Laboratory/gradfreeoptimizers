# Parallelization improvement: plan

Goal: make parallel Python objectives as fast as possible, aiming for 10x over pygmo where the objective is cheap enough to allow it. Nothing here is tracked by git, and the real source isn't touched.

All results: [report/report.pdf](report/report.pdf). Rebuild it with `python report/make_report.py`.

## Versions

One full copy of the source each, in `versions/`. All give the same results as A, bit for bit.

| Version | What it is |
|---|---|
| `A_baseline` | Exact clone of the source at the start |
| `B_shared_workers` | Worker processes on one swarm in shared memory, one point per call |
| `C_groups` | Like B, but each call gets a group of points, for vectorized functions. 4 groups per worker by default |
| `C_traced` | C with logging, only for measuring how parallel it is |

## Done (16 December 2026)

| Step | Result |
|---|---|
| Starting point | pygmo, A and the hardware limit measured |
| Version B | 2.3 to 7.0x over pygmo's fastest setting up to 79 µs per evaluation, 1.0 to 1.2x from 0.8 ms. Over pygmo's own pool: up to 92x |
| Version C, light function | 2.8 to 12.9x over pygmo's fastest setting |
| Version C, heavier function | 1.4 to 3.5x over pygmo's fastest setting, which includes a pool built by hand |
| PSO time only | C is 14 to 27x faster than pygmo |
| How parallel | C keeps 6.5 to 7 of 8 cores busy, B 7.7 to 7.9 |
| Report | Built |

All with 8 workers, on a warm laptop. Known weak spot: with 100 particles and a light function, A without workers is faster than C.

## For later

1. **Final benchmark** on a cool machine, with a GPU library such as EvoX or evosax as an extra opponent.
2. **Dynamic group sizes.** The best size depends on the function: large groups for light ones, small groups for heavier ones with many particles (up to 2x faster than the default there). Give the hand-built pool the same group sizes in that comparison.
3. **Windows.** Run B and C there, and find its way of keeping memory.
4. **Copy C into the real source**, piece by piece, with review.
5. **API.** Lambdas, notebooks, and saving and console output with workers.
6. **New variants and topologies** on this engine, after the literature review.
7. **Shelved:** waiting for the last evaluation, and SIMD.
