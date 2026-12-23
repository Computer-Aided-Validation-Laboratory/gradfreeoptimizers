"""How a run uses several cores: ``gfo.ParallelSettings``.

A run is serial unless ``gfo.pso`` gets ``parallel=``. Configure the parallel
part first, then hand it to the optimizer::

    parallel_settings = gfo.ParallelSettings(cores=8)
    result = gfo.pso(objective, lo, hi, d=10, parallel=parallel_settings)

What the cores do depends on the objective:

- A C++ problem (``gfo.cpp_problems``) runs on ``cores`` threads of one
  process. Each thread moves and evaluates its share of the particles.
- A Python objective runs one Python interpreter per worker process, because
  one interpreter runs Python on only one core at a time. The ``cores`` are
  split into ``cores / threads_per_worker`` worker processes:

  - ``threads_per_worker = 1`` (the default): every core is a worker process
    that moves, evaluates and remembers its own particles (see
    gfo/workers.py). The fastest choice for most objectives.
  - ``threads_per_worker = cores``: one process evaluates the whole swarm in
    one Python call per iteration while ``cores`` C++ threads move the
    particles.
  - In between (nested, vectorized objectives only): fewer worker processes,
    each moving its group of particles on several C++ threads and evaluating
    it in one Python call. The same two-level scheme as the Riley rasterizer
    (worker processes as its render groups). Every worker process holds its
    own Python interpreter and copy of the objective, so fewer processes use
    less memory. In the measurements so far (light objectives, up to 5000
    particles) one thread per worker was always faster.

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

    Attributes
    ----------
    cores : int, optional
        Cores to use. Default: every physical core of the machine (a core
        with two hardware threads counts once, see ``count_physical_cores``).
    threads_per_worker : int, optional
        Python objectives only. C++ threads per worker process; ``cores``
        must be a multiple of it. Default 1: every core runs its own worker
        process, the fastest choice for most objectives. ``cores`` gives one
        process whose threads move the whole swarm, which it evaluates in one
        Python call per iteration. Values in between nest both (vectorized
        objectives only): ``cores / threads_per_worker`` processes, each moving
        its groups on ``threads_per_worker`` threads.
    groups_per_worker : int, optional
        Vectorized Python objectives with more than one worker only. The swarm
        is split into ``workers * groups_per_worker`` groups, and a worker
        evaluates one group per call. Default 4. More groups balance uneven
        workers better and keep each call's arrays small, fewer groups mean
        fewer calls.
    """

    cores: int | None = None
    threads_per_worker: int | None = None
    groups_per_worker: int | None = None


@dataclass(slots=True)
class ParallelLayout:
    """What a ``ParallelSettings`` means for one run, all values resolved.

    Attributes
    ----------
    cores : int
        Cores used in total.
    workers : int
        Worker processes. 1 for a C++ problem and for threads only.
    threads_per_worker : int
        C++ threads in every worker process.
    groups_per_worker : int
        Groups per worker process the swarm is split into. 0 when the swarm is
        not split (one process, or an objective that takes one point).
    """

    cores: int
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
        Whether the objective is a C++ problem (one process, threads only).
    vectorized : bool
        Whether a Python objective takes many points per call.

    Returns
    -------
    ParallelLayout
        Cores, worker processes, threads per worker and groups per worker.

    Raises
    ------
    TypeError
        If ``settings`` is not a ``gfo.ParallelSettings``.
    ValueError
        If a value is not a positive integer, ``cores`` is not a multiple of
        ``threads_per_worker``, or a setting does not apply to this objective
        (nested parallelism needs a vectorized objective).
    """
    if not isinstance(settings, ParallelSettings):
        raise TypeError(
            "parallel must be a gfo.ParallelSettings, for example "
            f"parallel=gfo.ParallelSettings(), got {settings!r}"
        )
    for label in ("cores", "threads_per_worker", "groups_per_worker"):
        value = getattr(settings, label)
        is_positive_integer: bool = (
            value is None
            or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)
        )
        if not is_positive_integer:
            raise ValueError(f"{label} must be an integer >= 1, got {value!r}")

    cores: int = settings.cores or count_physical_cores()
    if is_cpp_problem:
        is_python_only_setting: bool = (
            settings.threads_per_worker is not None
            or settings.groups_per_worker is not None
        )
        if is_python_only_setting:
            raise ValueError(
                "threads_per_worker and groups_per_worker only apply to Python "
                "objectives. A C++ problem runs on `cores` threads."
            )
        return ParallelLayout(cores, 1, cores, 0)

    threads: int = settings.threads_per_worker or DEFAULT_THREADS_PER_WORKER
    if cores % threads:
        raise ValueError(
            f"cores ({cores}) must be a multiple of threads_per_worker ({threads})"
        )
    workers: int = cores // threads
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
    return ParallelLayout(cores, workers, threads, groups if uses_groups else 0)
