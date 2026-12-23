# Version B against version A and pygmo: live results

**Status:** finished, 01:02:39. 1288 timings, 8 to 8 per cell.

100 particles, d = 10, WSL, 8 cores. Medians. Early numbers still move a lot.

- **A**: today's source. **B workers**: every worker moves, evaluates and remembers its own particles in shared memory.
- **pool**: the library's points are sent to a process pool. *Tuned*: one message per worker instead of several.
- **limit**: only the evaluations, split over the workers. No PSO, no communication. Measured, so it has noise too.

## Speedups of B workers

Above 1 means B is faster. "At its best" is the fastest of all worker counts and settings, serial included.

| per evaluation | over A serial | over A at its best | over pygmo at its best | over pygmo's pool at its best | limit / B (1x = at the limit) |
|---|---|---|---|---|---|
| 0.8 us | 3.31x | 3.31x | 6.99x | 92.39x | 0.75x |
| 7.4 us | 4.97x | 4.97x | 5.52x | 20.35x | 1.00x |
| 19 us | 3.93x | 2.65x | 4.13x | 5.82x | 0.94x |
| 38 us | 4.02x | 2.06x | 3.98x | 3.98x | 1.11x |
| 79 us | 3.85x | 1.48x | 2.30x | 2.30x | 1.12x |
| 793 us | 5.12x | 1.14x | 1.19x | 1.19x | 1.19x |
| 7.6 ms | 3.86x | 1.12x | 1.04x | 1.04x | 1.03x |

**B workers over pygmo's pool, same number of workers**

| per evaluation | 1 workers | 2 workers | 4 workers | 8 workers |
|---|---|---|---|---|
| 0.8 us | 34.36x | 63.47x | 73.27x | 92.39x |
| 7.4 us | 5.90x | 6.65x | 11.45x | 21.52x |
| 19 us | 2.99x | 3.03x | 4.20x | 5.82x |
| 38 us | 1.78x | 2.41x | 2.58x | 3.98x |
| 79 us | 1.40x | 1.72x | 2.02x | 2.30x |
| 793 us | 1.13x | 1.11x | 1.13x | 1.19x |
| 7.6 ms | 0.99x | 0.99x | 1.08x | 1.04x |

**B workers over A's pool, same number of workers**

| per evaluation | 1 workers | 2 workers | 4 workers | 8 workers |
|---|---|---|---|---|
| 0.8 us | 18.07x | 26.25x | 29.43x | 57.20x |
| 7.4 us | 2.96x | 3.18x | 3.65x | 10.51x |
| 19 us | 1.52x | 1.76x | 1.77x | 2.71x |
| 38 us | 1.09x | 1.14x | 1.38x | 2.06x |
| 79 us | 1.06x | 0.94x | 1.32x | 1.48x |
| 793 us | 1.01x | 1.06x | 1.08x | 1.14x |
| 7.6 ms | 1.04x | 0.90x | 1.02x | 1.12x |

**Speedup over the library's own serial run**

| per evaluation | 1w: limit / B / pygmo | 2w: limit / B / pygmo | 4w: limit / B / pygmo | 8w: limit / B / pygmo |
|---|---|---|---|---|
| 0.8 us | 1.00x / 0.79x / 0.05x | 1.80x / 1.58x / 0.05x | 3.25x / 2.53x / 0.07x | 4.30x / 3.31x / 0.08x |
| 7.4 us | 1.00x / 0.95x / 0.18x | 1.75x / 1.36x / 0.23x | 3.16x / 2.79x / 0.27x | 5.03x / 4.97x / 0.26x |
| 19 us | 1.00x / 0.96x / 0.34x | 1.87x / 1.49x / 0.52x | 2.61x / 2.62x / 0.66x | 4.29x / 3.93x / 0.71x |
| 38 us | 1.00x / 0.92x / 0.57x | 1.76x / 1.49x / 0.69x | 2.57x / 2.37x / 1.02x | 3.69x / 4.02x / 1.13x |
| 79 us | 1.00x / 0.95x / 0.69x | 1.44x / 1.46x / 0.85x | 2.30x / 2.75x / 1.37x | 3.54x / 3.85x / 1.68x |
| 793 us | 1.00x / 1.00x / 0.88x | 1.79x / 1.86x / 1.67x | 2.93x / 3.23x / 2.86x | 4.37x / 5.12x / 4.30x |
| 7.6 ms | 1.00x / 1.02x / 0.99x | 1.52x / 1.45x / 1.41x | 2.29x / 2.30x / 2.04x | 3.58x / 3.86x / 3.57x |

## Times

Median in ms (fastest - slowest).

**0.8 us per evaluation, 200 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 15.8 (15.4 - 17.9) | 16.2 (15.9 - 16.9) | 372 (254 - 414) | 18.7 (18.2 - 19.9) | 20.6 (18.2 - 41.7) | 34.2 (32.2 - 40.0) | 966 (883 - 1646) | 708 (656 - 1101) |
| 2 | 8.8 (7.9 - 10.7) | - | 270 (223 - 304) | - | 10.3 (9.5 - 28.1) | - | 803 (769 - 1142) | 654 (583 - 888) |
| 4 | 4.9 (4.6 - 5.4) | - | 189 (176 - 236) | - | 6.4 (5.6 - 16.0) | - | 497 (456 - 1061) | 471 (429 - 799) |
| 8 | 3.7 (3.0 - 5.1) | - | 280 (274 - 384) | - | 4.9 (4.3 - 10.8) | - | 609 (578 - 1096) | 453 (418 - 704) |

**7.4 us per evaluation, 200 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 143 (139 - 148) | 142 (133 - 145) | 442 (380 - 515) | 153 (146 - 166) | 149 (141 - 162) | 158 (154 - 160) | 1062 (867 - 1345) | 879 (767 - 1083) |
| 2 | 81.7 (69.0 - 115) | - | 331 (303 - 449) | - | 104 (77.4 - 185) | - | 864 (825 - 1109) | 691 (605 - 903) |
| 4 | 45.3 (41.3 - 103) | - | 185 (170 - 347) | - | 50.7 (35.7 - 147) | - | 596 (495 - 1636) | 581 (471 - 1447) |
| 8 | 28.5 (23.4 - 48.5) | - | 300 (248 - 477) | - | 28.5 (23.6 - 120) | - | 747 (587 - 2012) | 614 (462 - 1166) |

**19 us per evaluation, 200 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 369 (348 - 385) | 361 (336 - 376) | 568 (477 - 713) | 366 (354 - 427) | 374 (340 - 487) | 380 (370 - 393) | 1231 (1152 - 1557) | 1120 (1018 - 1346) |
| 2 | 197 (183 - 209) | - | 426 (388 - 509) | - | 242 (196 - 309) | - | 937 (902 - 1085) | 733 (682 - 849) |
| 4 | 141 (108 - 228) | - | 243 (221 - 536) | - | 138 (113 - 205) | - | 619 (568 - 1894) | 578 (512 - 1303) |
| 8 | 86.0 (70.0 - 160) | - | 249 (238 - 653) | - | 91.9 (70.9 - 318) | - | 670 (611 - 1988) | 535 (487 - 1923) |

**38 us per evaluation, 150 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 559 (537 - 627) | 547 (531 - 762) | 652 (601 - 1004) | 572 (542 - 855) | 596 (533 - 894) | 610 (539 - 780) | 1415 (1067 - 2571) | 1063 (998 - 1902) |
| 2 | 318 (279 - 429) | - | 418 (384 - 570) | - | 368 (274 - 581) | - | 1029 (771 - 1415) | 886 (682 - 1377) |
| 4 | 217 (162 - 307) | - | 318 (247 - 497) | - | 231 (178 - 406) | - | 674 (520 - 1141) | 596 (466 - 1162) |
| 8 | 151 (125 - 191) | - | 280 (244 - 403) | - | 136 (114 - 271) | - | 596 (453 - 1054) | 542 (452 - 1294) |

**79 us per evaluation, 100 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 776 (743 - 1440) | 753 (716 - 1037) | 837 (809 - 1472) | 764 (730 - 795) | 788 (735 - 968) | 758 (740 - 792) | 1163 (1096 - 1428) | 1103 (1054 - 1869) |
| 2 | 540 (411 - 736) | - | 488 (462 - 730) | - | 517 (398 - 1329) | - | 908 (683 - 3937) | 890 (673 - 2575) |
| 4 | 338 (234 - 464) | - | 363 (284 - 461) | - | 274 (246 - 517) | - | 560 (451 - 968) | 552 (439 - 901) |
| 8 | 219 (186 - 286) | - | 290 (218 - 477) | - | 195 (159 - 524) | - | 489 (396 - 997) | 450 (357 - 883) |

**793 us per evaluation, 20 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 1732 (1498 - 3110) | 1714 (1501 - 2731) | 1743 (1570 - 2390) | 1602 (1566 - 2422) | 1722 (1523 - 2171) | 1709 (1488 - 2680) | 1939 (1609 - 2487) | 1991 (1641 - 3415) |
| 2 | 969 (870 - 4165) | - | 972 (809 - 4845) | - | 920 (816 - 3481) | - | 1025 (901 - 7446) | 1078 (877 - 8157) |
| 4 | 591 (572 - 1011) | - | 575 (517 - 1433) | - | 531 (503 - 1056) | - | 598 (541 - 1466) | 630 (545 - 1200) |
| 8 | 397 (373 - 689) | - | 383 (344 - 914) | - | 335 (295 - 763) | - | 397 (360 - 956) | 410 (365 - 892) |

**7.6 ms per evaluation, 2 iterations**

| workers | limit | A serial | A pool | B, no workers | **B workers** | pygmo serial | pygmo pool | pygmo pool, tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 1638 (1599 - 2196) | 1712 (1599 - 2307) | 1749 (1634 - 2453) | 1663 (1553 - 2320) | 1674 (1554 - 2190) | 1642 (1588 - 1748) | 1651 (1571 - 2325) | 1692 (1583 - 2274) |
| 2 | 1075 (895 - 1298) | - | 1063 (902 - 1412) | - | 1180 (933 - 1688) | - | 1181 (935 - 1544) | 1166 (969 - 1547) |
| 4 | 717 (532 - 965) | - | 764 (628 - 1099) | - | 745 (531 - 1160) | - | 827 (579 - 1495) | 804 (637 - 1048) |
| 8 | 457 (376 - 970) | - | 496 (361 - 969) | - | 444 (347 - 1156) | - | 460 (368 - 1167) | 471 (397 - 1392) |
