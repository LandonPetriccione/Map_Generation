#!/usr/bin/env python
"""Validate VGLC SMB grids, split complete levels, and emit fixed-size windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.data import Level, chunk_level, encode, load_levels, split_level_names, vocabulary  # noqa: E402


def load_source(directory: Path, namespace: str) -> tuple[list[Level], dict]:
    """Load one folder and namespace names so independent corpora can coexist."""
    source_levels = load_levels(directory)
    levels = [Level(name=f"{namespace}__{level.name}", rows=level.rows) for level in source_levels]
    manifest_path = directory / "manifest.json"
    return levels, {
        "path": str(directory),
        "namespace": namespace,
        "level_count": len(levels),
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "raw" / "vglc_smb")
    parser.add_argument("--extra-source", type=Path, action="append", default=[], help="Additional VGLC-format folder to split normally; repeat as needed")
    parser.add_argument("--train-source", type=Path, action="append", default=[], help="Additional folder forced into the training split")
    parser.add_argument("--validation-source", type=Path, action="append", default=[], help="Additional folder forced into validation")
    parser.add_argument("--test-source", type=Path, action="append", default=[], help="Additional folder forced into test")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--window-width", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--min-train-windows", type=int, default=1000, help="Fail preparation when fewer training windows are produced")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.min_train_windows < 1:
        parser.error("min-train-windows must be at least one")

    random_sources = [args.source, *args.extra_source]
    all_sources: list[dict] = []
    random_levels: list[Level] = []
    forced_levels: dict[str, list[Level]] = {"train": [], "validation": [], "test": []}
    source_index = 0
    for role, directories in [("random", random_sources), ("train", args.train_source), ("validation", args.validation_source), ("test", args.test_source)]:
        for directory in directories:
            if not directory.is_dir():
                available = sorted(path.name for path in (ROOT / "data" / "raw").glob("*") if path.is_dir())
                raise FileNotFoundError(
                    f"Level source directory does not exist: {directory}. "
                    "Create the folder and place rectangular 14-row .txt level grids inside it, "
                    f"or use an existing project source: {', '.join(available) or '(none)'}."
                )
            source_index += 1
            levels, record = load_source(directory, f"source_{source_index}_{directory.name}")
            record["requested_split"] = role
            all_sources.append(record)
            if role == "random":
                random_levels.extend(levels)
            else:
                forced_levels[role].extend(levels)
    levels = [*random_levels, *forced_levels["train"], *forced_levels["validation"], *forced_levels["test"]]
    heights = {level.height for level in levels}
    if len(heights) != 1:
        raise ValueError(f"Source levels must share one height; found {sorted(heights)}")
    grid_height = heights.pop()
    tiles = vocabulary(levels)
    print(f"Validated {len(levels)} levels from {len(all_sources)} source folder(s); each has height {grid_height}. Vocabulary ({len(tiles)}): {''.join(tiles)}")
    print(f"Widths: min={min(level.width for level in levels)}, max={max(level.width for level in levels)}")
    if args.validate_only:
        return 0

    splits = split_level_names(
        [level.name for level in random_levels], args.seed, args.validation_fraction, args.test_fraction
    )
    for split, forced in forced_levels.items():
        splits[split].extend(sorted(level.name for level in forced))
        splits[split].sort()
    tile_to_index = {tile: index for index, tile in enumerate(tiles)}
    arrays: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for split, names in splits.items():
        by_name = {level.name: level for level in levels}
        windows = [window for name in names for window in chunk_level(by_name[name], args.window_width, args.stride)]
        if not windows:
            raise ValueError(f"{split} has no windows; reduce --window-width")
        arrays[split] = np.stack([encode(window, tile_to_index) for window in windows])
        counts[split] = len(windows)

    if counts["train"] < args.min_train_windows:
        raise ValueError(
            f"Prepared only {counts['train']} training windows; minimum is {args.min_train_windows}. "
            "Add sources, lower stride, or explicitly set --min-train-windows for a small experiment."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "smb_windows.npz", **arrays)
    metadata = {
        "format": "integer tile grids: (samples, grid_height, window_width)",
        "sources": all_sources,
        "tile_to_index": tile_to_index,
        "grid_height": grid_height,
        "window_width": args.window_width,
        "stride": args.stride,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
        "min_train_windows": args.min_train_windows,
        "level_splits": splits,
        "window_counts": counts,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sum(counts.values())} windows to {args.output / 'smb_windows.npz'}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
