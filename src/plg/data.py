from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


class GridValidationError(ValueError):
    """Raised when a text level does not satisfy the agreed grid contract."""


@dataclass(frozen=True)
class Level:
    name: str
    rows: tuple[str, ...]

    @property
    def height(self) -> int:
        return len(self.rows)

    @property
    def width(self) -> int:
        return len(self.rows[0])


def read_level(path: Path, expected_height: int = 0) -> Level:
    """Read one non-empty UTF-8 tile grid and enforce a rectangular shape."""
    rows = tuple(line.rstrip("\r\n") for line in path.read_text(encoding="utf-8").splitlines())
    if not rows:
        raise GridValidationError(f"{path}: level is empty")
    if any(not row for row in rows):
        raise GridValidationError(f"{path}: blank rows are not valid tiles")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise GridValidationError(f"{path}: non-rectangular row lengths {sorted(widths)}")
    if expected_height and len(rows) != expected_height:
        raise GridValidationError(f"{path}: expected {expected_height} rows, found {len(rows)}")
    return Level(name=path.stem, rows=rows)


def load_levels(directory: Path, expected_height: int = 0) -> list[Level]:
    paths = sorted(path for path in directory.rglob("*.txt") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No .txt level grids found beneath {directory}")
    names: set[str] = set()
    levels: list[Level] = []
    for path in paths:
        level = read_level(path, expected_height)
        if level.name in names:
            raise GridValidationError(f"Duplicate level filename stem: {level.name}")
        names.add(level.name)
        levels.append(level)
    return levels


def vocabulary(levels: Iterable[Level]) -> list[str]:
    """Return a stable character vocabulary (lexicographically sorted)."""
    return sorted({tile for level in levels for row in level.rows for tile in row})


def encode(level: Level, tile_to_index: dict[str, int]) -> np.ndarray:
    return np.array([[tile_to_index[tile] for tile in row] for row in level.rows], dtype=np.int16)


def chunk_level(level: Level, width: int, stride: int) -> list[Level]:
    """Create left-to-right fixed-width windows, never padding incomplete tails."""
    if width <= 0 or stride <= 0:
        raise ValueError("width and stride must both be positive")
    if level.width < width:
        return []
    return [
        Level(name=f"{level.name}@{start:04d}", rows=tuple(row[start : start + width] for row in level.rows))
        for start in range(0, level.width - width + 1, stride)
    ]


def split_level_names(
    names: list[str], seed: int = 42, validation_fraction: float = 0.10, test_fraction: float = 0.10
) -> dict[str, list[str]]:
    """Split full levels deterministically; windows inherit their parent's split."""
    if len(names) < 3:
        raise ValueError("Need at least three source levels for train/validation/test splits")
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation and test fractions must both be between zero and one")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must leave a non-empty training split")
    ordered = np.array(sorted(names), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(ordered)
    n = len(ordered)
    n_test = max(1, round(n * test_fraction))
    n_val = max(1, round(n * validation_fraction))
    if n_test + n_val >= n:
        raise ValueError("split fractions leave no source level for training")
    return {
        "test": sorted(ordered[:n_test].tolist()),
        "validation": sorted(ordered[n_test : n_test + n_val].tolist()),
        "train": sorted(ordered[n_test + n_val :].tolist()),
    }
