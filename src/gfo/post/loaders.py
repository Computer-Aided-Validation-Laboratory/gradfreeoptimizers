"""Readers for the CSV files written by the C++ optimizer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gfo.constants.post_constants import (
    DOMAIN_COLUMNS,
    DOMAIN_FILENAME,
    HISTORY_FILENAME,
    HISTORY_ITERATION_COLUMN,
    HISTORY_LOSS_COLUMN,
    HISTORY_PARTICLE_COLUMN,
    HISTORY_POSITION_PREFIX,
    LOSS_COLUMNS,
    LOSS_FILENAME,
)


@dataclass(slots=True)
class OptimizerHistory:
    """Every particle position and loss of an optimizer run (any dimension).

    Attributes
    ----------
    iterations : np.ndarray
        Iteration numbers, shape (n_iter,).
    positions : np.ndarray
        Particle positions in physical coordinates, shape
        (n_iter, n_particles, d). Axis 0 is the iteration, axis 1 the
        particle, axis 2 the coordinate.
    f : np.ndarray
        Loss of every particle, shape (n_iter, n_particles).
    lo, hi : np.ndarray
        Search bounds, shape (d,) each.
    """

    iterations: np.ndarray
    positions: np.ndarray
    f: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def calc_dimension(self) -> int:
        """Calculate the number of optimized parameters, d."""
        return int(self.positions.shape[2])

    def calc_best_so_far(self) -> np.ndarray:
        """Calculate the global best loss after each iteration, shape (n_iter,)."""
        return np.minimum.accumulate(self.f.min(axis=1))

    def calc_best_path(self) -> np.ndarray:
        """Calculate the global best position after each iteration.

        Returns
        -------
        np.ndarray
            Position of the global best, shape (n_iter, d).
        """
        rows: np.ndarray = np.arange(self.f.shape[0])
        best_particle: np.ndarray = np.argmin(self.f, axis=1)
        iter_best: np.ndarray = self.f[rows, best_particle]

        # Hold the previous best position until an iteration improves on it.
        improved: np.ndarray = iter_best <= np.minimum.accumulate(iter_best)
        last_improved: np.ndarray = np.maximum.accumulate(np.where(improved, rows, 0))
        return self.positions[rows, best_particle][last_improved]


@dataclass(slots=True)
class OptimizerLoss:
    """Global best loss after every iteration (any dimension).

    Attributes
    ----------
    iterations : np.ndarray
        Iteration numbers, shape (n_iter,).
    best : np.ndarray
        Global best loss after each iteration, shape (n_iter,).
    """

    iterations: np.ndarray
    best: np.ndarray


def read_csv_columns(path: Path, columns: tuple[str, ...]) -> np.ndarray:
    """Read the named columns of a numeric CSV file with a header row.

    Inputs
    ------
    path : Path
        CSV file.
    columns : tuple of str
        Columns to read, in the order they are returned.

    Returns
    -------
    np.ndarray
        Shape (n_rows, len(columns)), dtype float64. Column j is
        ``columns[j]``.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If a column is missing, there are no data rows, or a value is not a
        number.
    """
    lines: list[str] = path.read_text().splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path} has no data rows")

    header: list[str] = [name.strip() for name in lines[0].split(",")]
    indices: list[int] = []
    for column in columns:
        if column not in header:
            raise ValueError(f"{path} has no column {column!r}, found {header}")
        indices.append(header.index(column))

    table: np.ndarray = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
    return table[:, indices]


def load_history(optimizer_dir: Path) -> OptimizerHistory:
    """Load the particle history of a run (any dimension).

    Inputs
    ------
    optimizer_dir : Path
        Optimizer folder of the run, ``<run_dir>/<optimizer_dir>``, holding
        ``history.csv`` and ``domain.csv`` (written by
        ``gfo.pso(..., save_history=True)``).

    Returns
    -------
    OptimizerHistory
        Every particle of every iteration, sorted by iteration and particle.

    Raises
    ------
    FileNotFoundError
        If ``history.csv`` or ``domain.csv`` does not exist.
    ValueError
        If a file is malformed, the particle count changes between
        iterations, or the bounds do not match the positions.
    """
    folder = Path(optimizer_dir)
    history_path: Path = folder / HISTORY_FILENAME
    with history_path.open() as handle:
        header: list[str] = [name.strip() for name in handle.readline().split(",")]
    position_columns: list[str] = []
    while f"{HISTORY_POSITION_PREFIX}{len(position_columns)}" in header:
        position_columns.append(f"{HISTORY_POSITION_PREFIX}{len(position_columns)}")
    if not position_columns:
        raise ValueError(
            f"{history_path} has no position columns "
            f"({HISTORY_POSITION_PREFIX}0, {HISTORY_POSITION_PREFIX}1, ...), "
            f"found {header}"
        )
    columns: tuple[str, ...] = (
        HISTORY_ITERATION_COLUMN,
        HISTORY_PARTICLE_COLUMN,
        *position_columns,
        HISTORY_LOSS_COLUMN,
    )
    # table: shape=(n_iter * n_particles, d + 3), columns in the order above.
    table: np.ndarray = read_csv_columns(history_path, columns)
    table = table[np.lexsort((table[:, 1], table[:, 0]))]

    iterations, counts = np.unique(table[:, 0], return_counts=True)
    if np.any(counts != counts[0]):
        raise ValueError(
            f"{HISTORY_FILENAME} has a different particle count per iteration"
        )
    n_iter: int = iterations.size
    n_particles: int = int(counts[0])
    dims: int = len(position_columns)
    expected_particles: np.ndarray = np.tile(np.arange(n_particles), n_iter)
    if not np.array_equal(table[:, 1], expected_particles):
        raise ValueError(
            f"{HISTORY_FILENAME} does not hold particles 0 ... {n_particles - 1} "
            "once per iteration"
        )

    # domain: shape=(d, 3), columns DOMAIN_COLUMNS, one row per dimension.
    domain: np.ndarray = read_csv_columns(folder / DOMAIN_FILENAME, DOMAIN_COLUMNS)
    domain = domain[np.argsort(domain[:, 0])]
    if not np.array_equal(domain[:, 0], np.arange(dims)):
        raise ValueError(
            f"{DOMAIN_FILENAME} must have one row per dimension 0 ... {dims - 1}, "
            f"found dimensions {domain[:, 0].astype(int).tolist()}"
        )

    return OptimizerHistory(
        iterations=iterations,
        positions=table[:, 2 : 2 + dims].reshape(n_iter, n_particles, dims),
        f=table[:, 2 + dims].reshape(n_iter, n_particles),
        lo=domain[:, 1].copy(),
        hi=domain[:, 2].copy(),
    )


def load_loss(optimizer_dir: Path) -> OptimizerLoss:
    """Load the global best loss history of a run (any dimension).

    Inputs
    ------
    optimizer_dir : Path
        Optimizer folder of the run, ``<run_dir>/<optimizer_dir>``, holding
        ``loss.csv`` (written by ``gfo.pso(..., save_loss=True)``).

    Returns
    -------
    OptimizerLoss
        Global best loss after every iteration.

    Raises
    ------
    FileNotFoundError
        If ``loss.csv`` does not exist.
    ValueError
        If the file is malformed.
    """
    # table: shape=(n_iter, 2), columns LOSS_COLUMNS.
    table: np.ndarray = read_csv_columns(
        Path(optimizer_dir) / LOSS_FILENAME, LOSS_COLUMNS
    )
    return OptimizerLoss(iterations=table[:, 0], best=table[:, 1])
