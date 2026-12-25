"""Constants of the worker processes (gfo/workers.py). Not adjustable by users."""

# Points per call of an objective that is not vectorized.
POINTS_PER_CALL_NOT_VECTORIZED = 1

# After an error, the main program tells all workers to stop and waits this long for
# each further answer, then gives up on the remaining ones. Workers can only stop
# between two calls of the objective, so one in a long call may not answer in time.
ABORT_ANSWER_TIMEOUT_S = 2.0

# How long to wait for a terminated worker process to end.
PROCESS_EXIT_TIMEOUT_S = 2.0
