"""Default settings of ``gfo.ParallelSettings``.

The number of cores has no constant: by default it is the number of physical
cores of the machine, see ``gfo.parallel_settings.count_physical_cores``.
"""

# Vectorized Python objective: the swarm is split into workers * this many
# groups, and a worker evaluates one group per call. More groups even out
# workers that are slowed down (uneven objective cost, other programs), and
# keep numpy's temporary arrays small enough for a core's cache. Fewer groups
# mean fewer calls, and every call has a fixed cost.
DEFAULT_GROUPS_PER_WORKER = 4

# Python objective: C++ threads per worker process. 1 gives every core its own
# process, the fastest choice in every case measured so far. More threads per
# worker mean fewer processes, and so less memory.
DEFAULT_THREADS_PER_WORKER = 1
