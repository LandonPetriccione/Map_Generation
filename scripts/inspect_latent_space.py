#!/usr/bin/env python
"""Export VAE posterior means and a PCA contact plot for latent-space QA."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.checkpoints import load_model  # noqa: E402
from plg.dataset import LevelWindowDataset  # noqa: E402
from plg.training import select_device  # noqa: E402


def project_pca(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    points = centered @ right_vectors[:2].T
    explained = np.square(singular_values[:2]) / max(1, len(vectors) - 1)
    total = np.square(singular_values).sum() / max(1, len(vectors) - 1)
    return points, explained / total if total else np.zeros(2)


def write_plot(points: np.ndarray, output: Path, width: int = 800, height: int = 600) -> None:
    image = Image.new("RGB", (width, height), "#FAFAFA")
    draw = ImageDraw.Draw(image)
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    span = np.maximum(maximum - minimum, 1e-8)
    scaled = (points - minimum) / span
    for x, y in scaled:
        draw.ellipse((20 + x * (width - 40) - 2, 20 + (1 - y) * (height - 40) - 2, 20 + x * (width - 40) + 2, 20 + (1 - y) * (height - 40) + 2), fill="#2E86C1")
    draw.rectangle((20, 20, width - 20, height - 20), outline="#566573")
    image.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "vae" / "best.pt")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "processed" / "smb_windows.npz")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "vae" / "latent")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    dataset = LevelWindowDataset(args.dataset, args.split)
    means = []
    with torch.no_grad():
        for tiles in dataset.tiles.split(128):
            mu, _ = model.encode(tiles.to(device))
            means.append(mu.cpu().numpy())
    vectors = np.concatenate(means)
    points, explained = project_pca(vectors)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "latent_points.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "pc1", "pc2", *[f"z_{index}" for index in range(vectors.shape[1])]])
        for index, (point, vector) in enumerate(zip(points, vectors)):
            writer.writerow([index, *point.tolist(), *vector.tolist()])
    write_plot(points, args.output / "pca.png")
    report = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint.get("epoch"), "split": args.split, "sample_count": len(vectors), "latent_dim": vectors.shape[1], "pca_explained_variance_ratio": explained.tolist()}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Encoded {len(vectors)} {args.split} windows; PCA variance={explained.tolist()}; output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
