"""Shared training and checkpoint helpers for the VAE baseline."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from plg.vae import TileVAE, vae_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def beta_at_epoch(epoch: int, target_beta: float, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return target_beta
    return target_beta * min(1.0, (epoch + 1) / warmup_epochs)


def run_epoch(
    model: TileVAE,
    loader: DataLoader[Tensor],
    device: torch.device,
    beta: float,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "samples": 0}
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_number, tiles in enumerate(loader):
            if max_batches is not None and batch_number >= max_batches:
                break
            tiles = tiles.to(device, non_blocking=True)
            logits, mu, logvar = model(tiles)
            loss, reconstruction, kl = vae_loss(logits, tiles, mu, logvar, beta)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            count = len(tiles)
            totals["loss"] += loss.item() * count
            totals["reconstruction"] += reconstruction.item() * count
            totals["kl"] += kl.item() * count
            totals["samples"] += count
    if not totals["samples"]:
        raise ValueError("Epoch ran zero batches")
    return {key: totals[key] / totals["samples"] for key in ("loss", "reconstruction", "kl")}


def save_checkpoint(path: Path, model: TileVAE, training_config: dict, metadata: dict, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "training_config": training_config,
            "tile_to_index": metadata["tile_to_index"],
            "epoch": epoch,
        },
        path,
    )
