"""The comparison groups, and loading the setups of each library.

Setups are only compared with setups that call the objective the same way, so
every benchmark invocation runs one group:

- ``cpp``: a C++ objective, no Python in the loop. gfo with its C++ twins
  against pygmo with its built-in problems. pymoo has no C++ objectives. The
  problems are unshifted, with pygmo's bounds for both libraries.
- ``vectorized``: a vectorized Python objective (many points per call). All
  three libraries, on the same Python problems.
- ``point``: a Python objective that takes one point per call. All three
  libraries, on the same Python problems.

A library's setups are imported only when a setup of it runs, so a benchmark
without pygmo also runs where pygmo is not installed.
"""

import importlib
from dataclasses import dataclass

import gfo
from harness.constants import PYGMO_TWINS
from harness.problems import CURVE_FIT
from harness.setup_types import EObjectiveKind, SetupSpec

PYTHON_PROBLEMS: tuple[str, ...] = tuple(gfo.problems.EXAMPLE_PROBLEMS) + (CURVE_FIT,)
# Module of every library's setups, and the name of the tuple in it.
LIBRARY_SETUPS: dict[str, tuple[str, str]] = {
    "gfo": ("harness.setups_gfo", "GFO_SETUPS"),
    "pymoo": ("harness.setups_pymoo", "PYMOO_SETUPS"),
    "pygmo": ("harness.setups_pygmo", "PYGMO_SETUPS"),
}


@dataclass(slots=True)
class GroupSpec:
    """One comparison group.

    Attributes
    ----------
    kind : EObjectiveKind
        How every setup of the group calls the objective.
    setups : tuple of str
        Its setups, in the order of the results.
    problems : tuple of str
        Its problems.
    shifted : bool
        Whether the problems are shifted (their default) or unshifted.
    reference : str
        The setup speedups are calculated against.
    """

    kind: EObjectiveKind
    setups: tuple[str, ...]
    problems: tuple[str, ...]
    shifted: bool
    reference: str


GROUPS: dict[str, GroupSpec] = {
    "cpp": GroupSpec(
        kind=EObjectiveKind.CPP,
        setups=(
            "pygmo-pso", "pygmo-gen", "pygmo-gen-threads", "gfo-cpp", "gfo-cpp-threads"
        ),
        problems=tuple(PYGMO_TWINS),
        shifted=False,
        reference="pygmo-gen",
    ),
    "vectorized": GroupSpec(
        kind=EObjectiveKind.VECTORIZED,
        setups=(
            "pymoo",
            "pymoo-pool",
            "pygmo-gen-batch",
            "pygmo-gen-pool",
            "gfo-py",
            "gfo-py-threads",
            "gfo-py-workers",
            "gfo-py-workers-g1",
            "gfo-py-nested-t2",
            "gfo-py-nested-t4",
        ),
        problems=PYTHON_PROBLEMS,
        shifted=True,
        reference="pymoo",
    ),
    "point": GroupSpec(
        kind=EObjectiveKind.POINT,
        setups=(
            "pymoo-point",
            "pymoo-point-pool",
            "pygmo-point",
            "pygmo-point-pool",
            "gfo-point",
            "gfo-point-workers",
        ),
        problems=PYTHON_PROBLEMS,
        shifted=True,
        reference="pymoo-point",
    ),
}


def find_library(setup_name: str) -> str:
    """Find the library of a setup from its name (``"pygmo-gen"`` -> pygmo)."""
    library: str = setup_name.split("-")[0]
    if library not in LIBRARY_SETUPS:
        raise ValueError(f"Unknown setup {setup_name!r}")
    return library


def load_setups(names: tuple[str, ...]) -> tuple[SetupSpec, ...]:
    """Load the setups ``names``, importing only the libraries they need.

    Inputs
    ------
    names : tuple of str
        Setup names, e.g. from ``GROUPS[...].setups``.

    Returns
    -------
    tuple of SetupSpec
        The setups, in the order of ``names``.

    Raises
    ------
    ValueError
        If a name is not a setup of its library.
    """
    available: dict[str, SetupSpec] = {}
    for library in dict.fromkeys(find_library(name) for name in names):
        module_name, attribute = LIBRARY_SETUPS[library]
        module = importlib.import_module(module_name)
        for spec in getattr(module, attribute):
            available[spec.name] = spec
    unknown: list[str] = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"Unknown setups: {unknown}")
    return tuple(available[name] for name in names)


def choose_reference(group: str, setups_run: tuple[str, ...]) -> str:
    """Choose the setup speedups are calculated against.

    The group's reference if it ran, otherwise the first of the group's setups
    that ran (a benchmark of a subset, e.g. gfo's setups only).
    """
    spec: GroupSpec = GROUPS[group]
    if spec.reference in setups_run:
        return spec.reference
    return next(name for name in spec.setups if name in setups_run)
