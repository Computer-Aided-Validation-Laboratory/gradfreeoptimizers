"""Default settings of ``gfo.ParallelSettings``.

The default number of workers is not a constant: it depends on the number of
physical cores, see ``gfo.parallel_settings.count_physical_cores``.
"""

# Number of groups per worker that the swarm is split into, for vectorized Python
# objectives. A worker evaluates one group per call. More groups balance the work
# better if some calls take longer, and keep temporary arrays small enough for the
# cache. Fewer groups reduce the number of calls, each of which has a fixed cost.
DEFAULT_GROUPS_PER_WORKER = 4

# Number of C++ threads per worker. One process per core is usually the fastest. More
# threads with fewer processes need less memory.
DEFAULT_THREADS_PER_WORKER = 1
