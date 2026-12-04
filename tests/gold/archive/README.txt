pso_gold_v0.1_mt19937.json: results of the original specklemimic PSO, which the
v0.1 engine (per-particle seed_seq + mt19937_64 random numbers, last in commit
4fa7f36) reproduced bit for bit across 7 problems, d = 2 and 10.

Retired when the engine switched to one wyrand stream per run (2026-12-04):
every random number changed, so these results can no longer match. Kept as a
record. Its role, an independent bit-for-bit check of the engine, is now taken
by tests/reference_engine.py and tests/test_pso_rng.py.
