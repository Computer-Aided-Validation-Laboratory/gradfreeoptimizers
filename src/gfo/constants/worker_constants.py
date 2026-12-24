"""Fixed values the worker processes rely on (gfo/workers.py).

Users cannot change these. They are not tuning knobs: they only decide how
long the main program waits for processes that misbehave.
"""

# An objective that takes one point (vectorized=False) gets one point per call,
# so a worker takes one particle at a time.
POINTS_PER_CALL_NOT_VECTORIZED = 1

# After an error, the main program tells every worker to stop and waits for
# their answers. A worker only notices the stop between two objective calls,
# so a worker inside a long call may not answer at all. The main program waits
# this long for the next answer, then gives up on the rest and raises the
# error.
ABORT_ANSWER_TIMEOUT_S = 2.0

# When the worker processes are closed, each is terminated and then waited for
# this long to exit. A process that takes longer is left to the system.
PROCESS_EXIT_TIMEOUT_S = 2.0
