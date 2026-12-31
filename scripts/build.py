"""Build the C++ extension (gfo._pso) and/or the C++ example program in place.

Usage (from anywhere, with the project's Python environment active):

    python scripts/build.py                    # extension -> src/gfo/_pso<suffix>
    python scripts/build.py --target example   # C++ example -> build/gfo_example
    python scripts/build.py --target all --cxx path/to/g++ --native

This is for work on the C++ code: only files that have changed are compiled
again. To just use gfo, ``pip install .`` is enough.

The script only calls CMake. The sources and compiler flags are in
CMakeLists.txt.

On Windows the default compiler is MSYS2 ucrt64 g++
(C:/msys64/ucrt64/bin/g++.exe), override it with --cxx or the CXX environment
variable.
"""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from enum import Enum
from pathlib import Path

try:
    import pybind11
except ImportError as exc:
    raise ImportError(
        'pybind11 is not installed. Run: pip install -e ".[build]"'
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
BUILD_DIR = ROOT / "build"

WINDOWS_DEFAULT_CXX = Path("C:/msys64/ucrt64/bin/g++.exe")
IS_WINDOWS = sys.platform == "win32"


class ETarget(Enum):
    """What to build."""

    EXTENSION = "extension"
    EXAMPLE = "example"
    ALL = "all"


def run_command(cmd: list[str], env: dict[str, str]) -> None:
    """Print and run a command, exit on failure."""
    print("Executing:\n  " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        sys.exit(f"\nBuild failed (exit code {result.returncode}).")


def find_compiler(requested: str | None) -> Path:
    """Find the C++ compiler: ``requested``, $CXX, the platform's default."""
    candidates: list[str | None] = [requested, os.environ.get("CXX")]
    if IS_WINDOWS:
        candidates.append(str(WINDOWS_DEFAULT_CXX))
    # c++ is Clang on macOS. There, g++ is only another name for it.
    candidates += ["g++", "c++"]
    for candidate in candidates:
        resolved: str | None = shutil.which(candidate) if candidate else None
        if resolved is not None:
            return Path(resolved)
    sys.exit("ERROR: no C++ compiler found. Pass --cxx or set CXX.")


def format_switch(is_on: bool) -> str:
    """Write a CMake option."""
    return "ON" if is_on else "OFF"


def main() -> None:
    """Parse the arguments and build."""
    parser = argparse.ArgumentParser(description="Build the C++ part of gfo in place.")
    parser.add_argument(
        "--target",
        choices=[target.value for target in ETarget],
        default=ETarget.EXTENSION.value,
        help="What to build (default: extension).",
    )
    parser.add_argument(
        "--cxx", help="C++ compiler (default: $CXX, MSYS2 g++ on Windows, g++)."
    )
    parser.add_argument(
        "--no-openmp", action="store_true", help="Build without OpenMP (serial)."
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Optimize for this CPU (-march=native). It may not run elsewhere.",
    )
    parser.add_argument("--debug", action="store_true", help="Debug build (-O0 -g).")
    args = parser.parse_args()
    target = ETarget(args.target)
    builds_extension: bool = target in (ETarget.EXTENSION, ETarget.ALL)
    builds_example: bool = target in (ETarget.EXAMPLE, ETarget.ALL)

    cxx: Path = find_compiler(args.cxx)
    print(f"Compiler: {cxx}")

    # The compiler's own folder goes first on the PATH: MinGW needs its DLLs, and MSYS2
    # also has cmake and ninja there. pip installs both next to this Python.
    env: dict[str, str] = dict(os.environ)
    folders: list[str] = [str(cxx.parent), sysconfig.get_path("scripts")]
    env["PATH"] = os.pathsep.join([*folders, env.get("PATH", "")])
    cmake: str | None = shutil.which("cmake", path=env["PATH"])
    ninja: str | None = shutil.which("ninja", path=env["PATH"])
    if cmake is None or ninja is None:
        sys.exit('ERROR: cmake or ninja not found. Run: pip install -e ".[build]"')

    # Every combination of platform, Python, compiler and build type has its own folder,
    # because CMake cannot change these in an existing one.
    build_type: str = "Debug" if args.debug else "Release"
    python_tag: str = f"{sysconfig.get_platform()}-{sys.implementation.cache_tag}"
    build_dir: Path = BUILD_DIR / f"{python_tag}-{cxx.stem}-{build_type}".lower()

    configure: list[str] = [cmake, "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja"]
    definitions: dict[str, str] = {
        "CMAKE_MAKE_PROGRAM": Path(ninja).as_posix(),
        "CMAKE_CXX_COMPILER": cxx.as_posix(),
        "CMAKE_BUILD_TYPE": build_type,
        "Python_EXECUTABLE": Path(sys.executable).as_posix(),
        "pybind11_DIR": Path(pybind11.get_cmake_dir()).as_posix(),
        "GFO_IN_PLACE": "ON",
        "GFO_BUILD_PYTHON": format_switch(builds_extension),
        "GFO_BUILD_EXAMPLE": format_switch(builds_example),
        "GFO_OPENMP": format_switch(not args.no_openmp),
        "GFO_NATIVE": format_switch(args.native),
    }
    configure += [f"-D{name}={value}" for name, value in definitions.items()]
    run_command(configure, env)
    run_command([cmake, "--build", str(build_dir)], env)

    if builds_extension:
        # Import the fresh module in a clean interpreter.
        check_code = (
            "import gfo._pso as m; "
            "print(f'Import check passed: openmp={m.openmp}, "
            "max_threads={m.max_threads}')\n"
            "print(f'Built: {m.__file__}')"
        )
        check_env: dict[str, str] = dict(os.environ)
        check_env["PYTHONPATH"] = (
            str(SRC_DIR) + os.pathsep + check_env.get("PYTHONPATH", "")
        )
        check = subprocess.run(
            [sys.executable, "-c", check_code], env=check_env, check=False
        )
        if check.returncode != 0:
            sys.exit("Import check FAILED: the module was built but cannot be loaded.")

    if builds_example:
        print(f"Built: {BUILD_DIR / ('gfo_example' + ('.exe' if IS_WINDOWS else ''))}")


if __name__ == "__main__":
    main()
