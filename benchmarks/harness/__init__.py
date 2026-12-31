"""The benchmark harness: gfo's PSO against pymoo's and pygmo's.

Read in this order to review it:

1. ``constants.py`` and ``settings.py``: every number the benchmark uses.
2. ``problems.py``: the problems, their versions (Python, gfo's C++, pygmo's
   C++), and the checks that the versions agree.
3. ``registry.py``: the three comparison groups (C++, vectorized and one point
   per call), their setups and problems.
4. ``setups_gfo.py``, ``setups_pymoo.py``, ``setups_pygmo.py``: exactly how
   each library is called in each setup.
5. ``counting.py``, ``pools.py``: the objective wrapper every library goes
   through, and the process pools a user would build by hand.
6. ``execution.py``: warm-up, taking turns, timing and the budget checks, the
   same code for every library.
7. ``results.py``, ``environment.py``: what is saved, and what it ran on.

What is kept equal in every comparison:

- The algorithm: global best PSO with gfo's update rule, the same inertia,
  accelerations and velocity clamp (a fraction of the domain width).
- The budget: n = max(20, 10 d) particles and n * iterations evaluations,
  checked after every run, from the library's own count and from the points
  the objective saw.
- The problem: the same Python object (vectorized and one-point groups) or
  the same formula and bounds in C++ (C++ group), checked on random points.
- The measurement: warm-up first, pools started before the clock, setups
  taking turns in rotating order, garbage collected before every run, the
  same seeds for every setup, only the library's work timed.

What differs between libraries is listed in each setups module.
"""
