from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class LevelWindowDataset(Dataset[torch.Tensor]):
    """Read one split of integer tile grids without materializing one-hot copies."""

    def __init__(self, archive_path: Path, split: str) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        with np.load(archive_path) as archive:
            if split not in archive:
                raise KeyError(f"Split '{split}' not found in {archive_path}")
            self.tiles = torch.from_numpy(archive[split].astype(np.int64, copy=True))
        if self.tiles.ndim != 3 or len(self.tiles) == 0:
            raise ValueError(f"Expected non-empty (samples, height, width) archive, got {tuple(self.tiles.shape)}")

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.tiles[index]


def load_metadata(path: Path) -> dict:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    required = {"tile_to_index", "grid_height", "window_width"}
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"Dataset metadata is missing: {sorted(missing)}")
    return metadata
