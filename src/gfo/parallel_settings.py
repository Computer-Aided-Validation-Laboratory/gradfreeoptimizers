"""Settings for runs on several cores.

A run uses one core unless ``gfo.pso`` gets a ``ParallelSettings``::

    parallel_settings = gfo.ParallelSettings(workers=8)
    result = gfo.pso(objective, lo, hi, d=10, parallel=parallel_settings)

There are two levels of parallelism:

- Workers are separate processes, each with its own Python interpreter. They
  are needed to evaluate a Python objective on several cores, because one
  interpreter runs Python code on only one core at a time (see gfo/workers.py).
- Threads move the particles in C++. They do not speed up a Python objective.

The result is the same as on one core, as long as the value of a point does not
depend on the other points in the same call of the objective.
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

# Arguments and error code of the Windows function GetLogicalProcessorInformationEx.
# This relation asks for one record per physical core.
WINDOWS_RELATION_PROCESSOR_CORE = 0
WINDOWS_ERROR_INSUFFICIENT_BUFFER = 122
# Every record starts with two 4-byte fields: relation and size of the record.
WINDOWS_RECORD_HEADER_BYTES = 8


@dataclass(slots=True)
class ParallelSettings:
    """Number of processes and threads of a run.

    The number of cores used is ``workers * threads_per_worker``. Examples for a
    machine with 8 physical cores:

    ===============================================  =================
    ``gfo.ParallelSettings(...)``                    workers x threads
    ===============================================  =================
    ``()``                                           8 x 1 (default)
    ``(workers=4)``                                  4 x 1
    ``(workers=4, threads_per_worker=2)``            4 x 2
    ``(workers=1, threads_per_worker=8)``            1 x 8
    ===============================================  =================

    Coordinating several workers takes time in every iteration. For small swarms
    with a cheap objective, a run on one core is faster.

    With ``workers=1`` no extra process is started: the threads move the
    particles, and the objective is evaluated on one core.

    Problems from ``gfo.cpp_problems`` do not need workers, because their
    evaluation runs on threads as well. Only ``threads_per_worker`` applies to
    them, and its default is the number of physical cores.

    Attributes
    ----------
    workers : int, optional
        Number of processes. Default: the number of physical cores divided by
        ``threads_per_worker``, at least 1.
    threads_per_worker : int, optional
        Number of C++ threads that move particles in each worker. Default 1.
        Using several workers with several threads requires a vectorized
        objective.
    groups_per_worker : int, optional
        Only for vectorized objectives with several workers. The swarm is split
        into ``workers * groups_per_worker`` groups, and each call of the
        objective evaluates one group. Default 4. More groups balance the work
        better if some calls take longer than others, fewer groups reduce the
        number of calls.
    """

    workers: int | None = None
    threads_per_worker: int | None = None
    groups_per_worker: int | None = None


@dataclass(slots=True)
class ParallelLayout:
    """Processes and threads of one run, with all defaults filled in.

    Attributes
    ----------
    workers : int
        Number of worker processes. With 1 the run stays in the calling process.
    threads_per_worker : int
        Number of C++ threads in each worker.
    groups_per_worker : int
        Number of groups per worker. 0 if groups are not used (one worker, or an
        objective that takes one point).
    """

    workers: int
    threads_per_worker: int
    groups_per_worker: int


def count_physical_cores() -> int:
    """Count the physical cores this process may use.

    Cores with two hardware threads (Hyper-Threading, SMT) count once, because
    two workers on the same core share its arithmetic units, so using more
    workers than physical cores is rarely faster. The standard library only
    counts hardware threads, so the number is read from the operating system:
    /sys on Linux, ``GetLogicalProcessorInformationEx`` on Windows and
    ``hw.physicalcpu`` on macOS. If that fails, all hardware threads are
    counted.

    Returns
    -------
    int
        The number of physical cores, at least 1.
    """
    logical_cores: int = os.cpu_count() or 1
    try:
        if sys.platform.startswith("linux"):
            # Core ids are only unique within a processor (package), so count pairs.
            # sched_getaffinity lists the CPUs this process is allowed to use.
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
            # The first call fails on purpose, to get the required buffer size.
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
            # Count the records. They can differ in size, so read each one's size field.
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
    """Check ``settings`` and fill in the defaults for one run.

    Inputs
    ------
    settings : ParallelSettings
        The settings given by the user.
    is_cpp_problem : bool
        Whether the objective is a problem from ``gfo.cpp_problems``.
    vectorized : bool
        Whether a Python objective takes many points per call.

    Returns
    -------
    ParallelLayout
        The number of workers, threads and groups to use.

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
