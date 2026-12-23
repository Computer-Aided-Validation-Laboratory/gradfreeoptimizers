"""What a benchmark ran on: software versions, the CPU, and the power state."""

import ctypes
import importlib
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import gfo
from gfo.parallel_settings import count_physical_cores

LINUX_POWER_SUPPLIES = Path("/sys/class/power_supply")


class WindowsPowerStatus(ctypes.Structure):
    """Windows' SYSTEM_POWER_STATUS, filled by GetSystemPowerStatus."""

    _fields_ = [
        ("ac_line", ctypes.c_ubyte),
        ("battery_flag", ctypes.c_ubyte),
        ("battery_percent", ctypes.c_ubyte),
        ("system_flag", ctypes.c_ubyte),
        ("battery_life_s", ctypes.c_ulong),
        ("battery_full_life_s", ctypes.c_ulong),
    ]


def read_power() -> dict[str, object]:
    """Read whether the machine is on mains power, and the battery charge.

    A laptop on battery runs slower, so every (problem, d) records this before
    and after it runs. Linux (also WSL) reads /sys/class/power_supply, Windows
    asks GetSystemPowerStatus.

    Returns
    -------
    dict
        ``on_mains`` (bool or None if unknown) and ``battery_percent`` (int or
        None if there is no battery or it is unknown).
    """
    on_mains: bool | None = None
    percent: int | None = None
    if sys.platform == "win32":
        status = WindowsPowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            on_mains = status.ac_line == 1
            percent = int(status.battery_percent)
    elif LINUX_POWER_SUPPLIES.exists():
        for supply in LINUX_POWER_SUPPLIES.iterdir():
            kind: str = (supply / "type").read_text().strip()
            if kind == "Mains":
                on_mains = (supply / "online").read_text().strip() == "1"
            if kind == "Battery" and (supply / "capacity").exists():
                percent = int((supply / "capacity").read_text().strip())
    return {"on_mains": on_mains, "battery_percent": percent}


def read_cpu_model() -> str:
    """Read the CPU's model name (platform.processor is empty on Linux)."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def describe_environment(libraries: tuple[str, ...]) -> dict[str, object]:
    """Describe the machine and the software of a benchmark.

    Inputs
    ------
    libraries : tuple of str
        The libraries that run, besides gfo (their versions are recorded).

    Returns
    -------
    dict
        Date, Python, platform, CPU, cores, versions and the power state.
    """
    environment: dict[str, object] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": read_cpu_model(),
        "logical_cores": os.cpu_count(),
        "physical_cores": count_physical_cores(),
        "numpy": np.__version__,
        "gfo": gfo.__version__,
        "gfo_openmp": gfo.OPENMP,
        "power": read_power(),
    }
    for library in libraries:
        if library != "gfo":
            environment[library] = importlib.import_module(library).__version__
    return environment
