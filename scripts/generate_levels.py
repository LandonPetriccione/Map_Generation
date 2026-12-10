#!/usr/bin/env python
"""Decode prior samples or held-out reconstructions from a trained tile VAE."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.checkpoints import load_model, rows_from_grid  # noqa: E402
from plg.dataset import LevelWindowDataset  # noqa: E402
from plg.render import load_palette, render_rows  # noqa: E402
from plg.training import select_device, set_seed  # noqa: E402


def save_contact_sheet(rows_list: list[list[str]], output: Path, columns: int) -> None:
    palette = load_palette(ROOT / "configs" / "preview_palette.json")
    images = [render_rows(rows, palette, tile_size=32) for rows in rows_list]
    rows = (len(images) + columns - 1) // columns
    width, height = images[0].size
    sheet = Image.new("RGB", (columns * width, rows * height), "#FFFFFF")
    for index, image in enumerate(images):
        sheet.paste(image, ((index % columns) * width, (index // columns) * height))
    sheet.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "vae" / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "vae" / "generated")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=("sample", "reconstruct"), default="sample")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "processed" / "smb_windows.npz")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    args = parser.parse_args()
    if args.count <= 0 or args.columns <= 0:
        parser.error("count and columns must be positive")
    set_seed(args.seed)
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if args.mode == "sample":
        with torch.no_grad():
            grids = model.sample(args.count, device)
    else:
        dataset = LevelWindowDataset(args.dataset, args.split)
        grids = []
        with torch.no_grad():
            for tiles in dataset.tiles[: args.count].split(128):
                grids.append(model.reconstruct(tiles.to(device)).argmax(dim=1).cpu())
        grids = torch.cat(grids)
    index_to_tile = {int(index): tile for tile, index in checkpoint["tile_to_index"].items()}
    decoded = [rows_from_grid(grid, index_to_tile) for grid in grids]
    args.output.mkdir(parents=True, exist_ok=True)
    for index, rows in enumerate(decoded, start=1):
        (args.output / f"{args.mode}_{index:03d}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    sheet_path = args.output / f"{args.mode}_contact_sheet.png"
    save_contact_sheet(decoded, sheet_path, args.columns)
    manifest = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "mode": args.mode,
        "count": len(decoded),
        "seed": args.seed,
        "device": str(device),
        "playability_status": "unevaluated; requires the later physics-aware A* evaluator",
    }
    (args.output / f"{args.mode}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(decoded)} {args.mode} grids and {sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
