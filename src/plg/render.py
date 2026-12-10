"""Original, code-drawn tile artwork for legible dataset and generation previews.

The visuals in this module are intentionally not game sprites. They are a small
procedural art language used to inspect VGLC character grids without rendering
letters such as ``X`` over every tile.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TILE_LABELS = {
    "-": "open sky",
    "X": "terrain",
    "S": "stone platform",
    "?": "reward crate",
    "Q": "special reward crate",
    "o": "collectible orb",
    "E": "roaming creature",
    "<": "pipe cap, left",
    ">": "pipe cap, right",
    "[": "pipe body, left",
    "]": "pipe body, right",
    "B": "turret",
}
SOLID_TILES = {"X", "S", "?", "Q", "<", ">", "[", "]", "B"}


def load_palette(path: Path) -> dict[str, str]:
    """Read the existing preview palette for backwards-compatible callers."""
    return json.loads(path.read_text(encoding="utf-8"))


def _rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, outline: str | None = None) -> None:
    draw.rectangle(box, fill=fill, outline=outline)


def _background(width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    for y in range(height):
        ratio = y / max(1, height - 1)
        draw.line((0, y, width, y), fill=(int(99 + ratio * 30), int(193 + ratio * 22), int(236 + ratio * 12)))
    return image


def _terrain(draw: ImageDraw.ImageDraw, left: int, top: int, size: int, exposed_top: bool, seed: int) -> None:
    _rect(draw, (left, top, left + size - 1, top + size - 1), "#8B4B2C", "#5A2C1A")
    if exposed_top:
        _rect(draw, (left, top, left + size - 1, top + max(3, size // 6)), "#50A84F", "#357A38")
    dot = max(2, size // 10)
    for index in range(5):
        x = left + ((seed * 17 + index * 11) % max(1, size - dot))
        y = top + max(4, size // 5) + ((seed * 7 + index * 13) % max(1, size - dot - max(4, size // 5)))
        _rect(draw, (x, y, x + dot, y + dot), "#B66A3C")


def _stone(draw: ImageDraw.ImageDraw, left: int, top: int, size: int) -> None:
    _rect(draw, (left, top, left + size - 1, top + size - 1), "#A7A0AB", "#554D5D")
    mid = size // 2
    line = max(1, size // 14)
    draw.line((left, top + mid, left + size - 1, top + mid), fill="#766D7A", width=line)
    draw.line((left + mid, top, left + mid, top + mid), fill="#766D7A", width=line)
    draw.line((left + size // 4, top + mid, left + size // 4, top + size - 1), fill="#766D7A", width=line)


def _crate(draw: ImageDraw.ImageDraw, left: int, top: int, size: int, special: bool) -> None:
    base, edge, gem = ("#E7A33A", "#8B4C1C", "#FFF0A0") if not special else ("#D77855", "#7C3140", "#F7D6FF")
    inset = max(2, size // 8)
    _rect(draw, (left + inset, top + inset, left + size - inset - 1, top + size - inset - 1), base, edge)
    center = left + size // 2
    draw.polygon([(center, top + size // 4), (left + size * 3 // 4, top + size // 2), (center, top + size * 3 // 4), (left + size // 4, top + size // 2)], fill=gem, outline=edge)


def _orb(draw: ImageDraw.ImageDraw, left: int, top: int, size: int) -> None:
    inset = max(3, size // 5)
    draw.ellipse((left + inset, top + inset, left + size - inset, top + size - inset), fill="#FFE26D", outline="#B9791C", width=max(1, size // 14))
    draw.ellipse((left + size // 3, top + size // 4, left + size // 2, top + size // 2), fill="#FFF9D2")


def _creature(draw: ImageDraw.ImageDraw, left: int, top: int, size: int) -> None:
    base_y = top + size * 3 // 4
    draw.ellipse((left + size // 6, top + size // 3, left + size * 5 // 6, base_y), fill="#8E5CB3", outline="#4D276A")
    for eye in (size // 4, size * 5 // 8):
        draw.ellipse((left + eye, top + size // 2, left + eye + size // 8, top + size * 5 // 8), fill="#FFFFFF")
        draw.ellipse((left + eye + size // 24, top + size * 9 // 16, left + eye + size // 10, top + size * 11 // 16), fill="#24172D")
    draw.line((left + size // 4, base_y, left + size // 3, base_y + size // 8), fill="#4D276A", width=max(1, size // 12))
    draw.line((left + size * 2 // 3, base_y, left + size * 3 // 4, base_y + size // 8), fill="#4D276A", width=max(1, size // 12))


def _pipe(draw: ImageDraw.ImageDraw, left: int, top: int, size: int, tile: str) -> None:
    is_left, is_cap = tile in {"<", "["}, tile in {"<", ">"}
    _rect(draw, (left, top, left + size - 1, top + size - 1), "#3F9D68", "#1D5C44")
    if is_cap:
        _rect(draw, (left, top + size // 8, left + size - 1, top + size // 2), "#69C987", "#1D5C44")
    edge_x = left + size // 5 if is_left else left + size * 4 // 5
    draw.line((edge_x, top + size // 7, edge_x, top + size - 1), fill="#B9F0B4", width=max(2, size // 8))


def _turret(draw: ImageDraw.ImageDraw, left: int, top: int, size: int) -> None:
    _rect(draw, (left + size // 5, top + size // 4, left + size * 4 // 5, top + size - 1), "#465463", "#202D3A")
    _rect(draw, (left + size // 8, top + size // 8, left + size * 7 // 8, top + size // 3), "#657789", "#202D3A")
    draw.ellipse((left + size // 3, top + size // 6, left + size * 2 // 3, top + size // 2), fill="#17212B")


def render_rows(rows: list[str] | tuple[str, ...], palette: dict[str, str] | None = None, tile_size: int = 32) -> Image.Image:
    """Render a grid with original visual tiles; no character overlays are drawn."""
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("cannot render an empty or non-rectangular grid")
    height, width = len(rows), len(rows[0])
    image = _background(width * tile_size, height * tile_size)
    draw = ImageDraw.Draw(image)
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            left, top = x * tile_size, y * tile_size
            above = rows[y - 1][x] if y else "-"
            if tile == "X":
                _terrain(draw, left, top, tile_size, above not in SOLID_TILES, x + y * width)
            elif tile == "S":
                _stone(draw, left, top, tile_size)
            elif tile in {"?", "Q"}:
                _crate(draw, left, top, tile_size, tile == "Q")
            elif tile == "o":
                _orb(draw, left, top, tile_size)
            elif tile == "E":
                _creature(draw, left, top, tile_size)
            elif tile in {"<", ">", "[", "]"}:
                _pipe(draw, left, top, tile_size, tile)
            elif tile == "B":
                _turret(draw, left, top, tile_size)
            elif tile != "-":
                draw.polygon([(left + tile_size // 2, top + tile_size // 6), (left + tile_size * 5 // 6, top + tile_size // 2), (left + tile_size // 2, top + tile_size * 5 // 6), (left + tile_size // 6, top + tile_size // 2)], fill="#E74C8B", outline="#6D1943")
    return image


def render_tile_guide(tile_size: int = 72, columns: int = 3) -> Image.Image:
    """Create a labeled diagram of the custom code-drawn preview tiles."""
    entries = list(TILE_LABELS.items())
    cell_width, cell_height, title_height = tile_size * 3, tile_size + 42, 58
    rows = (len(entries) + columns - 1) // columns
    image = Image.new("RGB", (columns * cell_width, title_height + rows * cell_height), "#F5F7FA")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((16, 14), "CUSTOM GRID PREVIEW TILE GUIDE", fill="#17212B", font=font)
    draw.text((16, 32), "Original code-drawn placeholder art - not commercial game sprites", fill="#566573", font=font)
    for index, (tile, label) in enumerate(entries):
        column, row = index % columns, index // columns
        x, y = column * cell_width, title_height + row * cell_height
        image.paste(render_rows([tile], tile_size=tile_size), (x + 12, y + 8))
        draw.text((x + tile_size + 24, y + 20), label, fill="#17212B", font=font)
        draw.text((x + tile_size + 24, y + 38), f"VGLC token: {tile}", fill="#566573", font=font)
    return image


def render_playthrough(rows: list[str] | tuple[str, ...], path: tuple[tuple[int, int], ...], tile_size: int = 32) -> Image.Image:
    """Overlay an A* route, spawn, and final-orb collection on custom tile art."""
    image = render_rows(rows, tile_size=tile_size)
    if not path:
        return image
    draw = ImageDraw.Draw(image, "RGBA")
    points = [(x * tile_size + tile_size // 2, y * tile_size + tile_size // 2) for x, y in path]
    if len(points) > 1:
        draw.line(points, fill=(32, 82, 170, 180), width=max(2, tile_size // 8))
    start_x, start_y = points[0]
    end_x, end_y = points[-1]
    radius = max(4, tile_size // 4)
    draw.ellipse((start_x - radius, start_y - radius, start_x + radius, start_y + radius), fill=(45, 180, 220, 235), outline=(16, 76, 120, 255), width=2)
    draw.ellipse((end_x - radius, end_y - radius, end_x + radius, end_y + radius), fill=(255, 215, 70, 235), outline=(160, 100, 20, 255), width=2)
    return image
