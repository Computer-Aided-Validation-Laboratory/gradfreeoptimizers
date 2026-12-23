# Version C (groups of particles) against A, B and pygmo: live results

**Status:** finished, 01:24:36. 468 timings.

Vectorized numpy objectives, WSL, 8 cores. **Milliseconds per iteration**, median (fastest - slowest).

- **A**: today's source, one call for the whole swarm on one thread. **B**: workers, one point per call. **C**: workers that keep their memory, one call per group of particles (4 groups per worker unless it says otherwise).
- **limit**: the same calls as C makes by default, in processes that keep their memory too. No PSO, and nobody waits for anybody.

## Speedups of C with 8 workers

Above 1 means C is faster.

| function | particles | over A | over pygmo, whole swarm | over pygmo's pool | over B | limit / C |
|---|---|---|---|---|---|---|
| light | 100 | 0.58x | 3.50x | 90.31x | 2.41x | 1.08x |
| light | 1000 | 2.25x | 10.04x | 278.66x | 13.96x | 1.12x |
| light | 5000 | 5.29x | 12.49x | 435.84x | 26.48x | 0.62x |
| curve | 100 | 4.44x | 3.99x | 12.47x | 1.87x | 1.07x |
| curve | 1000 | 13.34x | 15.24x | 12.23x | 2.21x | 0.81x |
| curve | 5000 | 8.82x | 8.54x | 5.56x | 1.09x | 0.93x |

## How C scales

Speedup over A (one call for the whole swarm, one thread).

| function | particles | 1 worker | 2 workers | 4 workers | 8 workers |
|---|---|---|---|---|---|
| light | 100 | 0.61x | 0.64x | 0.63x | 0.58x |
| light | 1000 | 1.02x | 1.45x | 2.35x | 2.25x |
| light | 5000 | 1.37x | 2.35x | 4.32x | 5.29x |
| curve | 100 | 1.22x | 1.88x | 3.27x | 4.44x |
| curve | 1000 | 2.44x | 4.01x | 8.57x | 13.34x |
| curve | 5000 | 2.42x | 3.90x | 6.66x | 8.82x |

## Groups per worker

Speedup over A with 8 workers. In brackets: particles per call.

| function | particles | 1 | 2 | **4 (default)** | 8 | 16 |
|---|---|---|---|---|---|---|
| light | 100 | 1.11x (13) | 0.74x (7) | 0.58x (4) | 0.30x (2) | 0.13x (1) |
| light | 1000 | 3.70x (125) | 2.66x (63) | 2.25x (32) | 1.14x (16) | 0.83x (8) |
| light | 5000 | 5.90x (625) | 5.65x (313) | 5.29x (157) | 5.35x (79) | 3.80x (40) |
| curve | 100 | 4.91x (13) | 4.80x (7) | 4.44x (4) | 2.97x (2) | 2.03x (1) |
| curve | 1000 | 8.05x (125) | 13.19x (63) | 13.34x (32) | 15.13x (16) | 14.27x (8) |
| curve | 5000 | 2.69x (625) | 3.80x (313) | 8.82x (157) | 16.30x (79) | 17.74x (40) |

## Times

**Light function (Rastrigin, d = 10)**

| | 100 particles | 1000 particles | 5000 particles |
|---|---|---|---|
| limit, 8 workers | 0.051 (0.031 - 0.071) | 0.104 (0.073 - 0.162) | 0.160 (0.098 - 0.400) |
| A: whole swarm in one call | 0.027 (0.021 - 0.037) | 0.209 (0.156 - 0.305) | 1.37 (0.809 - 1.80) |
| pygmo: whole swarm in one call | 0.167 (0.122 - 0.207) | 0.931 (0.755 - 1.09) | 3.23 (2.06 - 3.89) |
| pygmo pool, 8 workers | 4.30 (3.18 - 7.03) | 25.8 (20.8 - 31.9) | 113 (74.2 - 154) |
| B: one point per call, 8 workers | 0.115 (0.097 - 0.438) | 1.29 (1.17 - 1.87) | 6.84 (4.85 - 10.4) |
| C: 1 worker | 0.045 (0.037 - 0.081) | 0.205 (0.177 - 0.306) | 0.999 (0.772 - 2.24) |
| C: 2 workers | 0.043 (0.035 - 0.091) | 0.144 (0.098 - 0.195) | 0.582 (0.409 - 1.20) |
| C: 4 workers | 0.044 (0.027 - 0.065) | 0.089 (0.075 - 0.201) | 0.317 (0.233 - 0.756) |
| C: 8 workers | 0.048 (0.033 - 0.077) | 0.093 (0.080 - 0.230) | 0.258 (0.178 - 0.392) |
| C: 8 workers, 1 group each | 0.025 (0.013 - 0.034) | 0.056 (0.043 - 0.119) | 0.232 (0.200 - 0.419) |
| C: 8 workers, 2 groups each | 0.037 (0.026 - 0.042) | 0.078 (0.059 - 0.189) | 0.242 (0.215 - 1.11) |
| C: 8 workers, 8 groups each | 0.092 (0.069 - 0.116) | 0.182 (0.128 - 0.271) | 0.255 (0.221 - 0.873) |
| C: 8 workers, 16 groups each | 0.215 (0.189 - 0.319) | 0.251 (0.200 - 0.503) | 0.359 (0.288 - 0.874) |

**Heavier function (fit 5 exponentials to 1000 data points, d = 10)**

| | 100 particles | 1000 particles | 5000 particles |
|---|---|---|---|
| limit, 8 workers | 0.430 (0.312 - 0.581) | 2.44 (1.81 - 3.72) | 28.1 (23.9 - 29.5) |
| A: whole swarm in one call | 1.78 (1.19 - 5.15) | 40.0 (35.0 - 43.9) | 266 (222 - 300) |
| pygmo: whole swarm in one call | 1.60 (1.33 - 1.90) | 45.7 (43.0 - 48.0) | 257 (223 - 299) |
| pygmo pool, 8 workers | 5.00 (3.42 - 7.07) | 36.7 (26.1 - 42.2) | 168 (150 - 193) |
| B: one point per call, 8 workers | 0.749 (0.412 - 1.24) | 6.62 (4.03 - 9.04) | 32.8 (28.6 - 42.7) |
| C: 1 worker | 1.46 (1.02 - 1.86) | 16.4 (11.1 - 19.6) | 110 (97.3 - 147) |
| C: 2 workers | 0.945 (0.726 - 1.33) | 9.99 (6.54 - 12.5) | 68.1 (59.8 - 76.5) |
| C: 4 workers | 0.544 (0.449 - 0.696) | 4.67 (3.30 - 5.51) | 39.9 (38.9 - 46.2) |
| C: 8 workers | 0.401 (0.356 - 0.910) | 3.00 (2.53 - 3.43) | 30.2 (26.6 - 34.6) |
| C: 8 workers, 1 group each | 0.362 (0.316 - 0.646) | 4.97 (4.09 - 7.14) | 98.8 (95.1 - 110) |
| C: 8 workers, 2 groups each | 0.371 (0.283 - 0.667) | 3.03 (1.86 - 3.64) | 69.9 (65.1 - 76.5) |
| C: 8 workers, 8 groups each | 0.600 (0.507 - 1.01) | 2.65 (1.83 - 2.88) | 16.3 (13.4 - 25.0) |
| C: 8 workers, 16 groups each | 0.876 (0.537 - 0.973) | 2.80 (2.52 - 3.27) | 15.0 (11.6 - 20.8) |

Same best value in A and every C setup, bit for bit: yes.
