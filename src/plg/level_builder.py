"""Standards-guided platformer level builder for playable-agent evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch


HEIGHT = 14


@dataclass(frozen=True)
class BuiltLevel:
    rows: tuple[str, ...]
    start_x: int
    goal_x: int
    seed: int
    raw_rows: tuple[str, ...] | None = None


def _set(grid: list[list[str]], x: int, y: int, tile: str) -> None:
    if 0 <= x < len(grid[0]) and 0 <= y < len(grid):
        grid[y][x] = tile


def _hill(grid: list[list[str]], start: int, width: int, height: int) -> None:
    for x in range(start, min(len(grid[0]), start + width)):
        for y in range(HEIGHT - 1 - height, HEIGHT - 1):
            _set(grid, x, y, "X")


def _pipe(grid: list[list[str]], x: int, height: int = 3) -> None:
    top = HEIGHT - 1 - height
    _set(grid, x, top, "<")
    _set(grid, x + 1, top, ">")
    for y in range(top + 1, HEIGHT - 1):
        _set(grid, x, y, "[")
        _set(grid, x + 1, y, "]")


def build_standard_level(width: int = 192, seed: int = 42) -> BuiltLevel:
    """Build a structured level with every custom aspect and a reachable end orb.

    The sequence intentionally exercises the evaluator: an enemy and gap need
    jumps, a special reward crate grants shields, and a turret lane consumes
    those shields unless the A* route uses the crate.
    """
    if width < 96:
        raise ValueError("standard levels need at least 96 columns")
    rng = random.Random(seed)
    grid = [["-" for _ in range(width)] for _ in range(HEIGHT)]
    for x in range(width):
        _set(grid, x, HEIGHT - 1, "X")

    # Optional terrain variation is kept away from the guaranteed challenge route.
    for start, hill_width, hill_height in [(8, 6, 2), (96, 7, 2), (132, 5, 1), (width - 24, 8, 2)]:
        _hill(grid, start + rng.randrange(-1, 2), hill_width, hill_height)
    for start in (14, 108, 148):
        for x in range(start, start + 5):
            _set(grid, x, 9, "S")

    # Reward crates: '?' grants one shield, 'Q' grants four for the turret lane.
    _set(grid, 20, 9, "?")
    _set(grid, 21, 8, "o")
    _set(grid, 50, 9, "Q")
    _set(grid, 49, 8, "o")
    _set(grid, 51, 8, "o")

    # The agent must jump the enemy and the small gap before using the Q crate.
    _set(grid, 34, 12, "E")
    for x in range(40, 43):
        _set(grid, x, HEIGHT - 1, "-")
    for x in range(40, 43):
        _set(grid, x, 10, "S")

    # Turret is a solid obstacle with a damaging nearby lane. The prior Q crate
    # makes the route survivable and demonstrates reward-perk usage.
    _set(grid, 62, 12, "B")
    _pipe(grid, 80, 3)
    _set(grid, 116, 12, "E")
    _set(grid, 122, 9, "?")
    _set(grid, 123, 8, "o")
    pipe_b = min(width - 12, 156)
    _pipe(grid, pipe_b, 4)

    # The final orb ends the route on top of the final pipe. There is no
    # separate ground-level goal stretch after this landmark.
    goal_x = pipe_b + 1
    _set(grid, goal_x, 8, "o")
    return BuiltLevel(tuple("".join(row) for row in grid), start_x=2, goal_x=goal_x, seed=seed)


def _sample_vae_strip(model, index_to_tile: dict[int, str], width: int, seed: int, device: torch.device) -> tuple[str, ...]:
    """Decode a long latent walk from the trained VAE with seam-aware chunks."""
    if width < model.config.width:
        raise ValueError("requested level width is smaller than the VAE context window")
    torch.manual_seed(seed)
    overlap, proposals = max(4, model.config.width // 4), 12
    step = model.config.width - overlap
    chunks = max(1, (width - model.config.width + step - 1) // step + 1)
    with torch.no_grad():
        latent = torch.randn(1, model.config.latent_dim, device=device)
        previous = model.decode(latent).argmax(dim=1)[0]
        strip = previous.clone()
        for _ in range(1, chunks):
            candidate_latents = latent + 0.45 * torch.randn(proposals, model.config.latent_dim, device=device)
            candidate_grids = model.decode(candidate_latents).argmax(dim=1)
            seam_cost = (candidate_grids[:, :, :overlap] != previous[:, -overlap:]).float().mean(dim=(1, 2))
            best = int(seam_cost.argmin())
            previous = candidate_grids[best]
            latent = candidate_latents[best : best + 1]
            strip = torch.cat((strip, previous[:, overlap:]), dim=1)
    return tuple("".join(index_to_tile[int(tile)] for tile in row) for row in strip[:, :width].cpu())


def _landmark(raw_rows: tuple[str, ...], fraction: float, radius: int = 9) -> int:
    """Choose a stable local feature position from VAE-decoded tile content."""
    width = len(raw_rows[0])
    center = round((width - 1) * fraction)
    choices = range(max(2, center - radius), min(width - 3, center + radius + 1))
    def score(x: int) -> int:
        return sum((ord(raw_rows[y][x]) * (y + 3) + x * 11) % 97 for y in range(HEIGHT))
    return max(choices, key=score)


def _vae_profile(raw_rows: tuple[str, ...]) -> list[int]:
    """Turn VAE-predicted lower-grid structure into a safe terrain silhouette."""
    raw_solid = frozenset("XS?Q<>[]B")
    heights = []
    for x in range(len(raw_rows[0])):
        signal = sum(raw_rows[y][x] in raw_solid for y in range(8, HEIGHT))
        heights.append(1 + min(3, signal // 2))
    # Limit adjacent elevation changes to one tile so a generated profile is
    # navigable by the simplified physics while still retaining VAE variation.
    for x in range(1, len(heights)):
        heights[x] = min(heights[x], heights[x - 1] + 1)
    for x in range(len(heights) - 2, -1, -1):
        heights[x] = min(heights[x], heights[x + 1] + 1)
    return heights


def _surface_y(heights: list[int], x: int) -> int:
    return HEIGHT - 1 - heights[x]


def build_vae_guided_level(model, index_to_tile: dict[int, str], width: int = 192, seed: int = 42, device: torch.device | None = None) -> BuiltLevel:
    """Build a standards-compliant level whose terrain comes from VAE decoding.

    The VAE determines the terrain silhouette and landmark placement. The small
    resolver layer adds scarce gameplay tokens (crates, hazards, pipes, and the
    final orb) that an unconstrained categorical VAE may omit due to imbalance.
    """
    if device is None:
        device = next(model.parameters()).device
    raw_rows = _sample_vae_strip(model, index_to_tile, width, seed, device)
    heights = _vae_profile(raw_rows)
    grid = [["-" for _ in range(width)] for _ in range(HEIGHT)]
    for x, height in enumerate(heights):
        for y in range(HEIGHT - 1 - height, HEIGHT - 1):
            _set(grid, x, y, "X")

    # Landmark positions vary with each VAE sample rather than following a
    # fixed template. They remain ordered so the agent gets a fair route.
    crate_a = _landmark(raw_rows, 0.16)
    enemy_a = _landmark(raw_rows, 0.29)
    crate_q = _landmark(raw_rows, 0.39)
    gap = _landmark(raw_rows, 0.47)
    turret = _landmark(raw_rows, 0.56)
    pipe_a = _landmark(raw_rows, 0.68)
    enemy_b = _landmark(raw_rows, 0.76)
    pipe_b = _landmark(raw_rows, 0.86)
    ordered = [crate_a, enemy_a, crate_q, gap, turret, pipe_a, enemy_b, pipe_b]
    for index in range(1, len(ordered)):
        ordered[index] = max(ordered[index], ordered[index - 1] + 8)
    crate_a, enemy_a, crate_q, gap, turret, pipe_a, enemy_b, pipe_b = [min(width - 8, value) for value in ordered]

    # End directly above the final pipe rather than after an extra terminal
    # stretch, keeping the goal tied to a model-derived landmark.
    goal_x = pipe_b + 1
    # Keep mandatory interaction, spawn, and end sections at baseline
    # elevation. VAE-derived terrain remains everywhere else and drives the
    # level's visual identity; these short lanes prevent a sampled cliff from
    # making the objective physically unreachable.
    for center in (2, crate_a, enemy_a, crate_q, gap, turret, pipe_a, enemy_b, pipe_b, goal_x):
        for x in range(max(0, center - 3), min(width, center + 5)):
            for y in range(HEIGHT - 4, HEIGHT - 1):
                _set(grid, x, y, "-")
            _set(grid, x, HEIGHT - 1, "X")
            heights[x] = 1

    # VAE-derived elevated profiles become stone platforms at selected local peaks.
    for fraction in (0.08, 0.24, 0.63, 0.82):
        x = _landmark(raw_rows, fraction)
        y = max(4, _surface_y(heights, x) - 3)
        for px in range(x, min(width - 2, x + 5)):
            _set(grid, px, y, "S")

    _set(grid, crate_a, 9, "?")
    _set(grid, crate_a + 1, 8, "o")
    _set(grid, crate_q, 9, "Q")
    _set(grid, crate_q - 1, 8, "o")
    _set(grid, crate_q + 1, 8, "o")
    _set(grid, enemy_a, 12, "E")
    for x in range(gap, min(width - 5, gap + 3)):
        _set(grid, x, HEIGHT - 1, "-")
        _set(grid, x, 10, "S")
    _set(grid, turret, 12, "B")
    _pipe(grid, pipe_a, 3)
    _set(grid, enemy_b, 12, "E")
    _set(grid, enemy_b + 4, 9, "?")
    _set(grid, enemy_b + 5, 8, "o")
    _pipe(grid, pipe_b, 4)
    _set(grid, goal_x, 8, "o")
    return BuiltLevel(tuple("".join(row) for row in grid), start_x=2, goal_x=goal_x, seed=seed, raw_rows=raw_rows)
