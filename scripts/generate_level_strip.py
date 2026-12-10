#!/usr/bin/env python
"""Generate one or more longer, continuity-aware visual strips from VAE chunks.

This is a presentation-oriented stitcher, not a playability system. Each new
chunk is selected from latent proposals using a small decoded tile overlap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from plg.checkpoints import load_model, rows_from_grid  # noqa: E402
from plg.render import render_rows  # noqa: E402
from plg.training import select_device, set_seed  # noqa: E402


def generate_strip(model, length: int, overlap: int, candidates: int, device: torch.device) -> torch.Tensor:
    width = model.config.width
    if not 0 < overlap < width:
        raise ValueError(f"overlap must be between 1 and {width - 1}")
    chunks = max(1, math.ceil((length - width) / (width - overlap)) + 1)
    latent = torch.randn(1, model.config.latent_dim, device=device)
    with torch.no_grad():
        previous = model.decode(latent).argmax(dim=1)[0]
        strip = previous.clone()
        for _ in range(1, chunks):
            candidate_latents = latent + 0.45 * torch.randn(candidates, model.config.latent_dim, device=device)
            candidate_grids = model.decode(candidate_latents).argmax(dim=1)
            seam_cost = (candidate_grids[:, :, :overlap] != previous[:, -overlap:]).float().mean(dim=(1, 2))
            best_index = int(seam_cost.argmin())
            previous = candidate_grids[best_index]
            latent = candidate_latents[best_index : best_index + 1]
            strip = torch.cat((strip, previous[:, overlap:]), dim=1)
    return strip[:, :length]


def clear_previous_visuals(output: Path) -> int:
    """Remove only known strip-gallery output files, never models or datasets."""
    patterns = ("generated_strip.*", "manifest.json", "strip_*.png", "strip_*.txt", "strip_*.json", "gallery_overview.png", "gallery_manifest.json")
    removed = 0
    for pattern in patterns:
        for path in output.glob(pattern):
            if path.is_file():
                path.unlink()
                removed += 1
    return removed


def save_overview(paths: list[Path], output: Path, preview_width: int = 1200) -> None:
    """Stack downscaled long strips for fast side-by-side gallery comparison."""
    previews = []
    for path in paths:
        with Image.open(path) as image:
            height = max(1, round(image.height * preview_width / image.width))
            previews.append(image.resize((preview_width, height), Image.Resampling.LANCZOS).copy())
    label_height, padding = 26, 12
    canvas_height = sum(image.height + label_height + padding for image in previews) + padding
    canvas = Image.new("RGB", (preview_width + padding * 2, canvas_height), "#F5F7FA")
    draw = ImageDraw.Draw(canvas)
    y = padding
    for index, image in enumerate(previews, start=1):
        draw.text((padding, y), f"Generated strip {index:03d}", fill="#17212B")
        y += label_height
        canvas.paste(image, (padding, y))
        y += image.height + padding
    canvas.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "vae" / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "vae" / "strips")
    parser.add_argument("--length", type=int, default=160, help="Final visual width in tiles")
    parser.add_argument("--count", type=int, default=1, help="Number of numbered strips to generate")
    parser.add_argument("--overlap", type=int, default=4, help="Decoded seam overlap in tiles")
    parser.add_argument("--candidates", type=int, default=12, help="Latent proposals tested per new chunk")
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clean", action="store_true", help="Remove prior strip-gallery outputs in --output before generating")
    args = parser.parse_args()
    if args.count <= 0 or args.candidates <= 0 or args.tile_size < 12:
        parser.error("count, candidates, and tile size must be positive")
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if args.length < model.config.width:
        parser.error(f"length must be at least the checkpoint window width ({model.config.width})")
    index_to_tile = {int(index): tile for tile, index in checkpoint["tile_to_index"].items()}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.clean:
        print(f"Removed {clear_previous_visuals(args.output)} prior strip-gallery artifact(s).")

    entries, image_paths = [], []
    for number in range(1, args.count + 1):
        seed = args.seed + number - 1
        set_seed(seed)
        strip = generate_strip(model, args.length, args.overlap, args.candidates, device)
        rows = rows_from_grid(strip, index_to_tile)
        stem = f"strip_{number:03d}"
        text_path, image_path, item_path = args.output / f"{stem}.txt", args.output / f"{stem}.png", args.output / f"{stem}.json"
        text_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        render_rows(rows, tile_size=args.tile_size).save(image_path)
        entry = {"name": stem, "seed": seed, "text": text_path.name, "image": image_path.name, "dimensions": {"height": len(rows), "width": len(rows[0])}}
        item_path.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        entries.append(entry)
        image_paths.append(image_path)

    save_overview(image_paths, args.output / "gallery_overview.png")
    manifest = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "seed_start": args.seed,
        "count": args.count,
        "overlap": args.overlap,
        "candidate_count_per_seam": args.candidates,
        "method": "latent random walk with decoded tile-overlap seam selection",
        "playability_status": "unevaluated; presentation stitching is not a physics or A* guarantee",
        "strips": entries,
    }
    (args.output / "gallery_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    dimensions = entries[0]["dimensions"]
    print(f"Wrote {args.count} generated {dimensions['height']}x{dimensions['width']} strip(s) and gallery_overview.png to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
