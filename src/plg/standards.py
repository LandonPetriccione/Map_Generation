"""Quality checks for runtime platformer levels.

The VAE produces local tile candidates. A candidate becomes a playable runtime
level only after it satisfies these structural requirements and passes the A*
physics evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass


REQUIRED_TILES = frozenset("-XS?QoE<>[]B")


@dataclass(frozen=True)
class StandardReport:
    passed: bool
    missing_tiles: tuple[str, ...]
    issues: tuple[str, ...]
    width: int
    height: int
    goal_x: int | None


def validate_standard_level(rows: tuple[str, ...] | list[str], min_width: int = 64) -> StandardReport:
    """Check visual/runtime requirements before running the physics agent."""
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        return StandardReport(False, tuple(sorted(REQUIRED_TILES)), ("level must be a non-empty rectangular grid",), 0, 0, None)
    tiles = set("".join(rows))
    missing = tuple(sorted(REQUIRED_TILES - tiles))
    issues: list[str] = []
    if len(rows) != 14:
        issues.append(f"expected 14 rows, found {len(rows)}")
    if len(rows[0]) < min_width:
        issues.append(f"expected at least {min_width} columns, found {len(rows[0])}")
    # The final collectible sits above the last pipe, so it is deliberately
    # allowed to occupy an elevated cell rather than only the ground-adjacent
    # row. Its horizontal placement still defines the end of the level.
    orbs = [(x, y) for y, row in enumerate(rows) for x, tile in enumerate(row) if tile == "o"]
    goal_x = max((x for x, _ in orbs), default=None)
    if goal_x is None:
        issues.append("missing an end collectible orb")
    elif goal_x < len(rows[0]) * 3 // 4:
        issues.append("end collectible orb must be in the final quarter of the level")
    if missing:
        issues.append("missing required custom-tile aspects")
    return StandardReport(not issues, missing, tuple(issues), len(rows[0]), len(rows), goal_x)
