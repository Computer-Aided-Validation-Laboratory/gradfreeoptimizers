# Version C (groups of particles) against A, B and pygmo: live results

**Status:** finished. 66 timings.

Vectorized numpy objectives, WSL, 8 cores. **Milliseconds per iteration**, median (fastest - slowest).

- **A**: today's source, one call for the whole swarm on one thread. **B**: workers, one point per call. **C**: workers, one call per group of particles (one group per worker unless it says otherwise).
- **limit**: only the calls for one group per worker, over and over. No PSO, and nobody waits for anybody.

## Speedups of C with 8 workers

Above 1 means C is faster.

| function | particles | over A | over pygmo, whole swarm | over pygmo's pool | over B | limit / C |
|---|---|---|---|---|---|---|
| light | 100 | 1.02x | 5.53x | 138.83x | 6.58x | 0.84x |
| light | 1000 | 4.25x | 12.83x | 322.59x | 24.27x | 0.73x |
| light | 5000 | 5.90x | 12.11x | 365.47x | 26.12x | 0.50x |
| curve | 100 | 10.56x | 3.41x | 10.41x | 1.35x | 0.64x |
| curve | 1000 | 3.22x | 3.70x | 2.67x | 0.51x | 0.92x |
| curve | 5000 | 1.71x | 1.73x | 1.08x | 0.24x | 0.93x |

## How C scales

Speedup over A (one call for the whole swarm, one thread).

| function | particles | 1 worker | 2 | 4 | 8 | 8, 2 groups each | 8, 4 groups each |
|---|---|---|---|---|---|---|---|
| light | 100 | 0.85x | 1.56x | 1.67x | 1.02x | 0.84x | 0.62x |
| light | 1000 | 1.35x | 2.37x | 3.86x | 4.25x | 3.24x | 2.75x |
| light | 5000 | 1.02x | 2.17x | 3.58x | 5.90x | 5.86x | 6.65x |
| curve | 100 | 1.03x | 1.42x | 7.47x | 10.56x | 8.79x | 8.93x |
| curve | 1000 | 0.94x | 1.12x | 2.18x | 3.22x | 9.33x | 11.19x |
| curve | 5000 | 1.02x | 1.54x | 1.72x | 1.71x | 2.85x | 7.71x |

## Times

**Light function (Rastrigin, d = 10)**

| | 100 particles | 1000 particles | 5000 particles |
|---|---|---|---|
| limit, 8 workers | 0.017 (0.017 - 0.017) | 0.035 (0.035 - 0.035) | 0.107 (0.107 - 0.107) |
| A: whole swarm in one call | 0.020 (0.020 - 0.020) | 0.206 (0.206 - 0.206) | 1.28 (1.28 - 1.28) |
| pygmo: whole swarm in one call | 0.109 (0.109 - 0.109) | 0.623 (0.623 - 0.623) | 2.62 (2.62 - 2.62) |
| pygmo pool, 8 workers | 2.74 (2.74 - 2.74) | 15.7 (15.7 - 15.7) | 79.1 (79.1 - 79.1) |
| B: one point per call, 8 workers | 0.130 (0.130 - 0.130) | 1.18 (1.18 - 1.18) | 5.65 (5.65 - 5.65) |
| C: 1 worker | 0.024 (0.024 - 0.024) | 0.153 (0.153 - 0.153) | 1.25 (1.25 - 1.25) |
| C: 2 workers | 0.013 (0.013 - 0.013) | 0.087 (0.087 - 0.087) | 0.589 (0.589 - 0.589) |
| C: 4 workers | 0.012 (0.012 - 0.012) | 0.053 (0.053 - 0.053) | 0.356 (0.356 - 0.356) |
| C: 8 workers | 0.020 (0.020 - 0.020) | 0.049 (0.049 - 0.049) | 0.216 (0.216 - 0.216) |
| C: 8 workers, 2 groups each | 0.024 (0.024 - 0.024) | 0.064 (0.064 - 0.064) | 0.218 (0.218 - 0.218) |
| C: 8 workers, 4 groups each | 0.033 (0.033 - 0.033) | 0.075 (0.075 - 0.075) | 0.192 (0.192 - 0.192) |

**Heavier function (fit 5 exponentials to 1000 data points, d = 10)**

| | 100 particles | 1000 particles | 5000 particles |
|---|---|---|---|
| limit, 8 workers | 0.233 (0.233 - 0.233) | 8.86 (8.86 - 8.86) | 109 (109 - 109) |
| A: whole swarm in one call | 3.85 (3.85 - 3.85) | 30.9 (30.9 - 30.9) | 200 (200 - 200) |
| pygmo: whole swarm in one call | 1.24 (1.24 - 1.24) | 35.6 (35.6 - 35.6) | 202 (202 - 202) |
| pygmo pool, 8 workers | 3.80 (3.80 - 3.80) | 25.7 (25.7 - 25.7) | 127 (127 - 127) |
| B: one point per call, 8 workers | 0.492 (0.492 - 0.492) | 4.92 (4.92 - 4.92) | 28.4 (28.4 - 28.4) |
| C: 1 worker | 3.76 (3.76 - 3.76) | 32.9 (32.9 - 32.9) | 196 (196 - 196) |
| C: 2 workers | 2.72 (2.72 - 2.72) | 27.7 (27.7 - 27.7) | 130 (130 - 130) |
| C: 4 workers | 0.516 (0.516 - 0.516) | 14.2 (14.2 - 14.2) | 116 (116 - 116) |
| C: 8 workers | 0.365 (0.365 - 0.365) | 9.61 (9.61 - 9.61) | 117 (117 - 117) |
| C: 8 workers, 2 groups each | 0.439 (0.439 - 0.439) | 3.32 (3.32 - 3.32) | 70.1 (70.1 - 70.1) |
| C: 8 workers, 4 groups each | 0.432 (0.432 - 0.432) | 2.76 (2.76 - 2.76) | 25.9 (25.9 - 25.9) |

Same best value in A and every C setup, bit for bit: yes.
