"""Shared numerical tolerances of the test suite, one place to read and set them.

Every tolerance answers one question: how far apart may two numbers be that
should agree? The answer depends on why they might differ, so there is one
group per reason. Use the group that matches the reason, never a bigger
value "to be safe": a loose tolerance in an exact check hides real bugs.

Groups, tightest first:

1. Floating-point rounding. Two computations of the same quantity that only
   differ by rounding (a velocity rebuilt from positions, a sum done in
   another order, the same formula in Python and C++).
2. Derived rounding. Group 1 amplified by a known factor (a division by a
   small number, many simulated steps). Written as formulas, so the factor
   is visible and they follow if group 1 changes.
3. File precision. Values read back from the CSV files the optimizer
   writes, which are limited by the digits written, not by rounding.

Not here, on purpose:

- Validation targets ("Rastrigin 2D solved to 1e-8 in 8 of 10 runs",
  "median error below 6.0"). They describe how well one algorithm
  performs, differ between variants, and live in validation_targets.py,
  one measured entry per algorithm.
- Problem specific constants, e.g. test_problems.OPTIMUM_ATOL (Schwefel's
  constant is only exact to about 1e-11 per dimension).
- Filters and inputs that are not tolerances (noise levels, bounds, which
  steps a statistical test uses), except RATIO_MIN_DENOMINATOR, which a
  derived tolerance depends on.
"""

#### 1. FLOATING-POINT ROUNDING ####

# A few ulp of a number of order 1 (one ulp of 1.0 is 2.2e-16). For results
# of one or two operations on values in [0, 1], e.g. a clamp that must land
# exactly on max_velocity_rate, or the same values from another array layout.
ULP_TOL = 1e-15

# Quantities rebuilt from the evaluated points on the unit box: velocities
# from consecutive positions, a run mapped back from physical bounds. Each
# is a handful of operations on values in [0, 1], so the error is well below
# this.
ROUNDING_ATOL = 1e-12

# The same formula evaluated by two implementations or in another order:
# Python against C++ (another libm), a batch against a single row, a sum over
# permuted coordinates. Relative, because problem values span many orders of
# magnitude.
IMPLEMENTATION_RTOL = 1e-12

# A velocity this close (relative) to max_velocity_rate counts as clamped in
# the replay. Looser than ROUNDING_ATOL on purpose: a step that is merely very
# close to the clamp is then checked as clamped, which is the weaker check.
CLAMP_RTOL = 1e-9

#### 2. DERIVED ROUNDING ####

# Smallest denominator allowed when a random number is recovered as a ratio,
# r = (v - w v_prev) / (c (best - x)). Steps with a smaller pull are skipped.
RATIO_MIN_DENOMINATOR = 1e-3

# The rounding of the numerator, amplified by at most 1 / denominator.
RATIO_ATOL = ROUNDING_ATOL / RATIO_MIN_DENOMINATOR

# Positions simulated step by step in Python (e.g. a billiard ball bouncing
# in the unit box) collect one rounding error per step. Covers about 100
# steps.
SIMULATION_ATOL = 100 * ROUNDING_ATOL

# The textbook definitions in test_problems.py are plain loops: other
# summation order and math instead of numpy, over terms up to about 1e5
# (Griewank's domain is +-600), so the rounding is larger than
# IMPLEMENTATION_RTOL.
TEXTBOOK_RTOL = 100 * IMPLEMENTATION_RTOL

#### 3. FILE PRECISION ####

# loss.csv and history.csv are written with 12 significant digits
# (std::setprecision(12) in pso.hpp), so read back values agree to about one
# unit in the 12th digit.
CSV_RTOL = 1e-11
