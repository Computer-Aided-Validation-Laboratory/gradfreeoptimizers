# Version B against version A and pygmo: live results

**Status:** finished, 00:37:11. 26 timings, 1 to 1 per cell.

100 particles, d = 10, WSL, 8 cores. Medians. Early numbers still move a lot.

- **A**: today's source. **B workers**: every worker moves, evaluates and remembers its own particles in shared memory.
- **pool**: the library's points are sent to a process pool. *Tuned*: one message per worker instead of several.
- **limit**: only the evaluations, split over the workers. No PSO, no communication. Measured, so it has noise too.

## Speedups of B workers

Above 1 means B is faster. "At its best" is the fastest of all worker counts and settings, serial included.

| per evaluation | over A serial | over A at its best | over pygmo at its best | over pygmo's pool at its best | limit / B (1x = at the limit) |
|---|---|---|---|---|---|
| 0.7 us | 5.04x | 5.04x | 7.12x | 85.40x | 1.14x |
| 69 us | 4.13x | 1.27x | 2.05x | 2.05x | 0.83x |

**B workers over pygmo's pool, same number of workers**

| per evaluation | 1 workers | 8 workers |
|---|---|---|
| 0.7 us | 34.87x | 85.40x |
| 69 us | 1.43x | 2.05x |

**B workers over A's pool, same number of workers**

| per evaluation | 1 workers | 8 workers |
|---|---|---|
| 0.7 us | 13.20x | 57.75x |
| 69 us | 1.03x | 1.27x |

**Speedup over the library's own serial run**

| per evaluation | 1w: limit / B / pygmo | 8w: limit / B / pygmo |
|---|---|---|
| 0.7 us | 1.00x / 1.17x / 0.05x | 3.43x / 5.04x / 0.08x |
| 69 us | 1.00x / 0.97x / 0.71x | 4.98x / 4.13x / 2.12x |

## Times

Median in ms (fastest - slowest).

**0.7 us per evaluation, 200 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 18.5 (18.5 - 18.5) | 24.0 (24.0 - 24.0) | 271 (271 - 271) | 16.3 (16.3 - 16.3) | 20.6 (20.6 - 20.6) | 33.9 (33.9 - 33.9) | 892 (892 - 892) | 717 (717 - 717) |
| 8 | 5.4 (5.4 - 5.4) | - | 275 (275 - 275) | - | 4.8 (4.8 - 4.8) | - | 609 (609 - 609) | 406 (406 - 406) |

**69 us per evaluation, 100 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 723 (723 - 723) | 725 (725 - 725) | 772 (772 - 772) | 737 (737 - 737) | 751 (751 - 751) | 764 (764 - 764) | 1077 (1077 - 1077) | 1101 (1101 - 1101) |
| 8 | 145 (145 - 145) | - | 224 (224 - 224) | - | 176 (176 - 176) | - | 385 (385 - 385) | 360 (360 - 360) |
