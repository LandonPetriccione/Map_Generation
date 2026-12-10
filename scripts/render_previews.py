#!/usr/bin/env python
"""Render a contact sheet from prepared grids for visual QA."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.render import load_palette, render_rows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "processed" / "smb_windows.npz")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "processed" / "metadata.json")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "previews" / "smb_contact_sheet.png")
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    index_to_tile = {index: tile for tile, index in metadata["tile_to_index"].items()}
    grids = np.load(args.dataset)[args.split][: args.count]
    if len(grids) == 0:
        raise ValueError("No grids to render")
    palette = load_palette(ROOT / "configs" / "preview_palette.json")
    images = [render_rows(["".join(index_to_tile[int(value)] for value in row) for row in grid], palette, tile_size=32) for grid in grids]
    tile_width, tile_height = images[0].size
    rows = math.ceil(len(images) / args.columns)
    sheet = Image.new("RGB", (args.columns * tile_width, rows * tile_height), "#FFFFFF")
    for number, image in enumerate(images):
        sheet.paste(image, ((number % args.columns) * tile_width, (number // args.columns) * tile_height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"Rendered {len(images)} {args.split} windows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
