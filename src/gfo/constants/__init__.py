"""Constants of the gfo package, one file per purpose.

- ``pso_defaults``: default settings of ``gfo.pso``. Users can change all of
  them through the arguments of ``gfo.pso``.
- ``parallel_defaults``: default settings of ``gfo.ParallelSettings``. Users
  can change all of them.
- ``worker_constants``: constants of the worker processes. Users cannot
  change them.
- ``post_constants``: file names, column names and figure settings of the
  post-processing package, ``gfo.post``.

The constants of the C++ part of the worker processes are in
``src/pso/pso_workers_constants.hpp``.
"""
