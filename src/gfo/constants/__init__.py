"""Constants of the gfo package, one file per purpose.

- ``pso_defaults``: default settings of ``gfo.pso``. Users can change all of
  them through the arguments of ``gfo.pso``.
- ``parallel_defaults``: default settings of ``gfo.ParallelSettings``. Users
  can change all of them.
- ``worker_constants``: fixed values the worker processes rely on. Users
  cannot change them.
- ``post_constants``: file names, column names and figure settings of the
  post-processing package, ``gfo.post``.

The C++ engine keeps the constants of its worker processes in
``src/pso/pso_workers_constants.hpp``.
"""
