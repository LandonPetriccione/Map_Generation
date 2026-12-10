from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.dataset import LevelWindowDataset, load_metadata  # noqa: E402
from plg.training import beta_at_epoch, run_epoch, save_checkpoint, select_device, set_seed  # noqa: E402
from plg.vae import TileVAE, VAEConfig  # noqa: E402


def defaults() -> dict:
    return json.loads((ROOT / "configs" / "vae_baseline.json").read_text(encoding="utf-8"))


def main() -> int:
    values = defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "processed" / "smb_windows.npz")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "processed" / "metadata.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "vae")
    parser.add_argument("--epochs", type=int, default=values["epochs"])
    parser.add_argument("--batch-size", type=int, default=values["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=values["learning_rate"])
    parser.add_argument("--latent-dim", type=int, default=values["latent_dim"])
    parser.add_argument("--hidden-channels", type=int, default=values["hidden_channels"])
    parser.add_argument("--beta", type=float, default=values["beta"])
    parser.add_argument("--kl-warmup-epochs", type=int, default=values["kl_warmup_epochs"])
    parser.add_argument("--seed", type=int, default=values["seed"])
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device string")
    parser.add_argument("--max-train-batches", type=int, help="Debug limit; do not use for final training")
    parser.add_argument("--max-validation-batches", type=int, help="Debug limit; do not use for final training")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0 or args.beta < 0:
        parser.error("epochs, batch size, and learning rate must be positive; beta must be non-negative")

    metadata = load_metadata(args.metadata)
    train_set = LevelWindowDataset(args.dataset, "train")
    validation_set = LevelWindowDataset(args.dataset, "validation")
    expected_shape = (metadata["grid_height"], metadata["window_width"])
    if tuple(train_set.tiles.shape[1:]) != expected_shape:
        raise ValueError(f"Dataset shape {tuple(train_set.tiles.shape[1:])} disagrees with metadata {expected_shape}")
    set_seed(args.seed)
    device = select_device(args.device)
    config = VAEConfig(
        num_tiles=len(metadata["tile_to_index"]),
        height=metadata["grid_height"],
        width=metadata["window_width"],
        latent_dim=args.latent_dim,
        hidden_channels=args.hidden_channels,
    )
    model = TileVAE(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    training_config = vars(args) | {"device": str(device), "model": config.to_dict()}
    training_config["dataset"] = str(args.dataset)
    training_config["metadata"] = str(args.metadata)
    args.output.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "beta", "train_loss", "train_reconstruction", "train_kl", "validation_loss", "validation_reconstruction", "validation_kl"])
        writer.writeheader()
        print(f"Training {len(train_set)} windows; validating {len(validation_set)}; device={device}; model={config}")
        for epoch in range(args.epochs):
            beta = beta_at_epoch(epoch, args.beta, args.kl_warmup_epochs)
            train_metrics = run_epoch(model, train_loader, device, beta, optimizer, args.max_train_batches)
            validation_metrics = run_epoch(model, validation_loader, device, beta, None, args.max_validation_batches)
            row = {
                "epoch": epoch + 1,
                "beta": beta,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
            }
            writer.writerow(row)
            handle.flush()
            print("epoch {epoch:03d}/{total}: train={train:.4f} (recon={recon:.4f}, kl={kl:.4f}) val={val:.4f}".format(epoch=epoch + 1, total=args.epochs, train=train_metrics["loss"], recon=train_metrics["reconstruction"], kl=train_metrics["kl"], val=validation_metrics["loss"]))
            save_checkpoint(args.output / "last.pt", model, training_config, metadata, epoch + 1)
            if validation_metrics["loss"] < best_loss:
                best_loss = validation_metrics["loss"]
                save_checkpoint(args.output / "best.pt", model, training_config, metadata, epoch + 1)
    (args.output / "training_config.json").write_text(json.dumps(training_config, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Complete. Best validation loss={best_loss:.4f}; checkpoint={args.output / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
