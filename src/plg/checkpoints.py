"""Checkpoint loading and tile-grid conversion shared by generation scripts."""

from __future__ import annotations

from pathlib import Path

import torch

from plg.vae import TileVAE, VAEConfig


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[TileVAE, dict]:
    """Load a self-describing VAE checkpoint onto the selected device."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    required = {"model_config", "model_state_dict", "tile_to_index"}
    if missing := required - checkpoint.keys():
        raise ValueError(f"Checkpoint is missing {sorted(missing)}")
    model = TileVAE(VAEConfig.from_dict(checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def rows_from_grid(grid: torch.Tensor, index_to_tile: dict[int, str]) -> list[str]:
    """Convert integer tile IDs back into the VGLC-compatible text-grid form."""
    return ["".join(index_to_tile[int(tile)] for tile in row) for row in grid.cpu()]
