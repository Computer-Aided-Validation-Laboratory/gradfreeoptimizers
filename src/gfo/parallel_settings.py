"""How a run uses several cores: ``gfo.ParallelSettings``.

A run is serial unless ``gfo.pso`` gets ``parallel=``. Configure the parallel
part first, then hand it to the optimizer::

    parallel_settings = gfo.ParallelSettings(workers=8)
    result = gfo.pso(objective, lo, hi, d=10, parallel=parallel_settings)

A worker is a process with its own Python interpreter, because one interpreter
runs Python on only one core at a time (see gfo/workers.py). Inside a worker,
C++ threads can share the work of moving its particles.

Every setting gives exactly the same run as a serial one with the same seed,
as long as a point's value does not depend on the other points in the call.
"""

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from gfo.constants.parallel_defaults import (
    DEFAULT_GROUPS_PER_WORKER,
    DEFAULT_THREADS_PER_WORKER,
)

# Windows: GetLogicalProcessorInformationEx, relation "processor core".
WINDOWS_RELATION_PROCESSOR_CORE = 0
WINDOWS_ERROR_INSUFFICIENT_BUFFER = 122
# Both fields at the start of every Windows record: relationship, record size.
WINDOWS_RECORD_HEADER_BYTES = 8


@dataclass(slots=True)
class ParallelSettings:
    """How many cores a run uses, and how they share the work.

    Cores used = ``workers`` * ``threads_per_worker``. On a machine with 8
    physical cores:

    ===============================================  =================
    ``gfo.ParallelSettings(...)``                    workers x threads
    ===============================================  =================
    ``()``                                           8 x 1 (default)
    ``(workers=4)``                                  4 x 1
    ``(workers=4, threads_per_worker=2)``            4 x 2 (nested)
    ``(workers=1, threads_per_worker=8)``            1 x 8 (threads only)
    ===============================================  =================

    Workers pay off for many particles or an expensive objective. For a small
    swarm and a cheap objective, a serial run is faster.

    With one worker, the run stays in the calling process: the threads move the
    particles, and the objective is called on one core.

    The built-in C++ problems (``gfo.cpp_problems``) always run in one process.
    Only ``threads_per_worker`` applies to them, by default one thread per
    physical core.

    Attributes
    ----------
    workers : int, optional
        Processes that share the swarm. Default: the physical cores (see
        ``count_physical_cores``) divided by ``threads_per_worker``, at least 1.
    threads_per_worker : int, optional
        C++ threads that move the particles inside each worker. Default 1.
        Several workers with several threads each need a vectorized objective.
    groups_per_worker : int, optional
        Vectorized objectives with more than one worker only. The swarm is
        split into ``workers * groups_per_worker`` groups, and each group is one
        objective call. Default 4. More groups balance uneven workers better,
        fewer groups mean fewer calls.
    """

    workers: int | None = None
    threads_per_worker: int | None = None
    groups_per_worker: int | None = None


@dataclass(slots=True)
class ParallelLayout:
    """What a ``ParallelSettings`` means for one run, all values resolved.

    Attributes
    ----------
    workers : int
        Worker processes. 1 means the run stays in the calling process.
    threads_per_worker : int
        C++ threads in every worker process.
    groups_per_worker : int
        Groups per worker process the swarm is split into. 0 when the swarm is
        not split (one process, or an objective that takes one point).
    """

    workers: int
    threads_per_worker: int
    groups_per_worker: int


def count_physical_cores() -> int:
    """Count the physical cores this process may use.

    A core with two hardware threads (Hyper-Threading, SMT) counts once: two
    worker processes on one core share its arithmetic units, and on a laptop
    with 8 such cores, 16 workers were slower than 8. The standard library
    only knows logical cores, so this reads the operating system's topology:
    Linux /sys, Windows ``GetLogicalProcessorInformationEx``, macOS
    ``hw.physicalcpu``. If that fails, it falls back to the logical cores.

    Returns
    -------
    int
        The number of physical cores, at least 1.
    """
    logical_cores: int = os.cpu_count() or 1
    try:
        if sys.platform.startswith("linux"):
            # A core is a (package, core id) pair, and only cores this
            # process is allowed to run on count.
            cores: set[tuple[str, str]] = set()
            for cpu in os.sched_getaffinity(0):
                topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
                package_id = (topology / "physical_package_id").read_text()
                core_id = (topology / "core_id").read_text()
                cores.add((package_id.strip(), core_id.strip()))
            return max(len(cores), 1)

        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            length = ctypes.c_ulong(0)
            kernel32.GetLogicalProcessorInformationEx(
                WINDOWS_RELATION_PROCESSOR_CORE, None, ctypes.byref(length)
            )
            if ctypes.get_last_error() != WINDOWS_ERROR_INSUFFICIENT_BUFFER:
                return logical_cores
            buffer = ctypes.create_string_buffer(length.value)
            is_ok: bool = kernel32.GetLogicalProcessorInformationEx(
                WINDOWS_RELATION_PROCESSOR_CORE, buffer, ctypes.byref(length)
            )
            if not is_ok:
                return logical_cores
            # One record per physical core. A record's size is its 2nd field.
            count: int = 0
            offset: int = 0
            while offset + WINDOWS_RECORD_HEADER_BYTES <= length.value:
                record_size = ctypes.c_ulong.from_buffer(buffer, offset + 4).value
                if record_size == 0:
                    break
                count += 1
                offset += record_size
            return max(count, 1)

        if sys.platform == "darwin":
            libc = ctypes.CDLL(None)
            value = ctypes.c_int(0)
            size = ctypes.c_size_t(ctypes.sizeof(value))
            failed: int = libc.sysctlbyname(
                b"hw.physicalcpu", ctypes.byref(value), ctypes.byref(size), None, 0
            )
            if failed or value.value < 1:
                return logical_cores
            return value.value
    except (OSError, AttributeError, ValueError):
        return logical_cores
    return logical_cores


def calc_parallel_layout(
    settings: ParallelSettings,
    *,
    is_cpp_problem: bool,
    vectorized: bool,
) -> ParallelLayout:
    """Check ``settings`` and resolve its defaults for one run.

    Inputs
    ------
    settings : ParallelSettings
        What the user asked for.
    is_cpp_problem : bool
        Whether the objective is a built-in C++ problem (one process only).
    vectorized : bool
        Whether a Python objective takes many points per call.

    Returns
    -------
    ParallelLayout
        Worker processes, threads per worker and groups per worker.

    Raises
    ------
    TypeError
        If ``settings`` is not a ``gfo.ParallelSettings``.
    ValueError
        If a value is not a positive integer, or a setting does not apply to
        this objective.
    """
    if not isinstance(settings, ParallelSettings):
        raise TypeError(
            "parallel must be a gfo.ParallelSettings, for example "
            f"parallel=gfo.ParallelSettings(), got {settings!r}"
        )
    for label in ("workers", "threads_per_worker", "groups_per_worker"):
        value = getattr(settings, label)
        is_positive_integer: bool = (
            value is None
            or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)
        )
        if not is_positive_integer:
            raise ValueError(f"{label} must be an integer >= 1, got {value!r}")

    if is_cpp_problem:
        has_several_workers: bool = settings.workers not in (None, 1)
        if has_several_workers or settings.groups_per_worker is not None:
            raise ValueError(
                "workers and groups_per_worker only apply to Python objectives. "
                "A C++ problem runs in one process: set threads_per_worker."
            )
        return ParallelLayout(
            workers=1,
            threads_per_worker=settings.threads_per_worker or count_physical_cores(),
            groups_per_worker=0,
        )

    threads: int = settings.threads_per_worker or DEFAULT_THREADS_PER_WORKER
    workers: int = settings.workers or max(count_physical_cores() // threads, 1)
    is_nested: bool = workers > 1 and threads > 1
    if is_nested and not vectorized:
        raise ValueError(
            "Several worker processes with several threads each need a "
            "vectorized objective: with one point per call a worker takes one "
            "particle at a time, so its threads have nothing to share."
        )
    uses_groups: bool = workers > 1 and vectorized
    if settings.groups_per_worker is not None and not uses_groups:
        raise ValueError(
            "groups_per_worker only applies to a vectorized objective with more "
            "than one worker process"
        )
    groups: int = settings.groups_per_worker or DEFAULT_GROUPS_PER_WORKER
    return ParallelLayout(
        workers=workers,
        threads_per_worker=threads,
        groups_per_worker=groups if uses_groups else 0,
    )
