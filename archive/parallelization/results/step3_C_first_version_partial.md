# Version C (groups of particles) against A, B and pygmo: live results

**Status:** pass 3 of 3, 01:16:26. 374 timings.

Vectorized numpy objectives, WSL, 8 cores. **Milliseconds per iteration**, median (fastest - slowest).

- **A**: today's source, one call for the whole swarm on one thread. **B**: workers, one point per call. **C**: workers, one call per group of particles (one group per worker unless it says otherwise).
- **limit**: only the calls for one group per worker, over and over. No PSO, and nobody waits for anybody.

## Speedups of C with 8 workers

Above 1 means C is faster.

| function | particles | over A | over pygmo, whole swarm | over pygmo's pool | over B | limit / C |
|---|---|---|---|---|---|---|
| light | 100 | 1.05x | 5.05x | 131.07x | 5.43x | 0.56x |
| light | 1000 | 3.05x | 11.43x | 306.07x | 19.51x | 0.45x |
| light | 5000 | 4.20x | 10.50x | 388.64x | 23.95x | 0.54x |
| curve | 100 | 3.22x | 3.85x | 10.12x | 1.30x | 0.64x |
| curve | 1000 | 6.39x | 6.47x | 4.91x | 0.89x | 0.76x |
| curve | 5000 | 1.90x | 2.03x | 1.34x | 0.25x | 0.96x |

## How C scales

Speedup over A (one call for the whole swarm, one thread).

| function | particles | 1 worker | 2 | 4 | 8 | 8, 2 groups each | 8, 4 groups each |
|---|---|---|---|---|---|---|---|
| light | 100 | 1.03x | 1.34x | 1.47x | 1.05x | 0.77x | 0.52x |
| light | 1000 | 1.01x | 1.81x | 2.64x | 3.05x | 2.53x | 2.19x |
| light | 5000 | 0.99x | 1.60x | 3.18x | 4.20x | 4.11x | 4.62x |
| curve | 100 | 0.93x | 1.46x | 3.63x | 3.22x | 3.11x | 3.17x |
| curve | 1000 | 1.10x | 3.51x | 6.02x | 6.39x | 11.66x | 14.01x |
| curve | 5000 | 0.96x | 1.54x | 1.88x | 1.90x | 3.21x | 7.02x |

## Times

**Light function (Rastrigin, d = 10)**

| | 100 particles | 1000 particles | 5000 particles |
|---|---|---|---|
| limit, 8 workers | 0.010 (0.008 - 0.014) | 0.021 (0.020 - 0.033) | 0.106 (0.100 - 0.156) |
| A: whole swarm in one call | 0.018 (0.018 - 0.035) | 0.143 (0.124 - 0.149) | 0.825 (0.733 - 1.23) |
| pygmo: whole swarm in one call | 0.088 (0.083 - 0.112) | 0.538 (0.525 - 0.563) | 2.06 (2.00 - 2.65) |
| pygmo pool, 8 workers | 2.29 (2.26 - 2.36) | 14.4 (13.4 - 15.7) | 76.3 (70.2 - 80.8) |
| B: one point per call, 8 workers | 0.095 (0.076 - 0.122) | 0.919 (0.809 - 0.985) | 4.70 (4.03 - 6.28) |
| C: 1 worker | 0.018 (0.017 - 0.019) | 0.142 (0.128 - 0.160) | 0.832 (0.720 - 1.24) |
| C: 2 workers | 0.014 (0.012 - 0.019) | 0.079 (0.077 - 0.090) | 0.516 (0.426 - 0.568) |
| C: 4 workers | 0.013 (0.010 - 0.018) | 0.054 (0.044 - 0.065) | 0.259 (0.234 - 0.313) |
| C: 8 workers | 0.017 (0.017 - 0.024) | 0.047 (0.043 - 0.050) | 0.196 (0.162 - 0.203) |
| C: 8 workers, 2 groups each | 0.024 (0.022 - 0.026) | 0.057 (0.045 - 0.061) | 0.201 (0.197 - 0.210) |
| C: 8 workers, 4 groups each | 0.035 (0.030 - 0.040) | 0.066 (0.061 - 0.075) | 0.179 (0.158 - 0.191) |

**Heavier function (fit 5 exponentials to 1000 data points, d = 10)**

| | 100 particles | 1000 particles | 5000 particles |
|---|---|---|---|
| limit, 8 workers | 0.225 (0.218 - 0.314) | 3.89 (2.78 - 8.22) | 109 (105 - 114) |
| A: whole swarm in one call | 1.14 (1.02 - 3.85) | 32.7 (30.8 - 39.4) | 215 (187 - 252) |
| pygmo: whole swarm in one call | 1.36 (1.15 - 1.45) | 33.1 (29.6 - 39.8) | 231 (192 - 292) |
| pygmo pool, 8 workers | 3.57 (3.41 - 4.99) | 25.1 (23.4 - 27.6) | 152 (119 - 252) |
| B: one point per call, 8 workers | 0.460 (0.432 - 0.499) | 4.58 (3.99 - 5.24) | 28.8 (19.6 - 45.5) |
| C: 1 worker | 1.22 (1.05 - 3.90) | 29.7 (27.2 - 35.5) | 224 (189 - 260) |
| C: 2 workers | 0.781 (0.570 - 2.69) | 9.30 (7.59 - 30.0) | 140 (125 - 155) |
| C: 4 workers | 0.314 (0.269 - 0.527) | 5.43 (4.08 - 27.0) | 114 (108 - 134) |
| C: 8 workers | 0.353 (0.342 - 0.365) | 5.12 (3.66 - 19.5) | 113 (111 - 137) |
| C: 8 workers, 2 groups each | 0.366 (0.324 - 0.403) | 2.80 (2.20 - 7.90) | 67.0 (65.3 - 75.2) |
| C: 8 workers, 4 groups each | 0.359 (0.325 - 0.385) | 2.33 (2.22 - 2.76) | 30.6 (29.2 - 32.1) |

Same best value in A and every C setup, bit for bit: yes.
