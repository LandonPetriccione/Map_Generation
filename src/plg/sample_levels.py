"""Deterministic original grid levels used to expand the local training feed.

These are not VGLC or commercial-game level copies. They are varied, hand-coded
platformer patterns intended as small supplemental examples for pipeline tests
and baseline training experiments.
"""

from __future__ import annotations

import random


GRID_HEIGHT = 14
KNOWN_TILES = frozenset("-<>?BEQSX[]bo")


def _put(grid: list[list[str]], x: int, y: int, tile: str) -> None:
    if 0 <= x < len(grid[0]) and 0 <= y < len(grid):
        grid[y][x] = tile


def create_sample_level(index: int, width: int = 96) -> tuple[str, ...]:
    """Create a varied, rectangular original platformer grid from a stable seed."""
    if index < 1 or width < 32:
        raise ValueError("index must be positive and width must be at least 32")
    rng = random.Random(10_000 + index)
    grid = [["-" for _ in range(width)] for _ in range(GRID_HEIGHT)]
    for x in range(width):
        _put(grid, x, GRID_HEIGHT - 1, "X")

    # Raised terrain and stone platforms give each sample a distinct local flow.
    for _ in range(5 + index % 4):
        start = rng.randrange(2, width - 10)
        hill_width = rng.randrange(3, 8)
        hill_height = rng.randrange(1, 4)
        for x in range(start, min(width, start + hill_width)):
            for y in range(GRID_HEIGHT - 1 - hill_height, GRID_HEIGHT - 1):
                _put(grid, x, y, "X")
    for _ in range(4 + index % 3):
        start = rng.randrange(2, width - 8)
        y = rng.randrange(5, 10)
        platform_width = rng.randrange(3, 7)
        for x in range(start, min(width, start + platform_width)):
            _put(grid, x, y, "S")

    # Pipes, crates, collectibles, and creatures preserve the full vocabulary.
    for _ in range(2 + index % 2):
        x = rng.randrange(4, width - 4)
        pipe_height = rng.randrange(2, 5)
        top = GRID_HEIGHT - 1 - pipe_height
        _put(grid, x, top, "<")
        _put(grid, x + 1, top, ">")
        for y in range(top + 1, GRID_HEIGHT - 1):
            _put(grid, x, y, "[")
            _put(grid, x + 1, y, "]")
    for _ in range(3 + index % 3):
        x, y = rng.randrange(2, width - 2), rng.randrange(4, 10)
        _put(grid, x, y, "?" if rng.random() < 0.7 else "Q")
        for offset in (-1, 1):
            if rng.random() < 0.65:
                _put(grid, x + offset, max(1, y - 1), "o")
    for _ in range(2 + index % 3):
        x = rng.randrange(2, width - 2)
        _put(grid, x, GRID_HEIGHT - 2, "E")
    if index % 3 == 0:
        x = rng.randrange(2, width - 2)
        _put(grid, x, GRID_HEIGHT - 3, "B")
    return tuple("".join(row) for row in grid)
