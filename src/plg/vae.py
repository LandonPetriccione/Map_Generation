"""Convolutional categorical VAE for fixed-size platformer tile windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class VAEConfig:
    num_tiles: int
    height: int
    width: int
    latent_dim: int = 16
    hidden_channels: int = 32

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "VAEConfig":
        return cls(**values)


class TileVAE(nn.Module):
    """VAE that predicts a categorical distribution for every grid location."""

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        if config.height < 4 or config.width < 4:
            raise ValueError("tile grids must be at least 4×4")
        self.config = config
        h = config.hidden_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(config.num_tiles, h, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(h, 2 * h, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            encoded = self.encoder(torch.zeros(1, config.num_tiles, config.height, config.width))
        self.encoded_shape = tuple(encoded.shape[1:])
        flattened = encoded.numel()
        self.to_mu = nn.Linear(flattened, config.latent_dim)
        self.to_logvar = nn.Linear(flattened, config.latent_dim)
        self.from_latent = nn.Linear(config.latent_dim, flattened)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2 * h, h, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(h, config.num_tiles, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, tiles: Tensor) -> tuple[Tensor, Tensor]:
        if tiles.ndim != 3:
            raise ValueError(f"Expected (batch, height, width) tile IDs, got {tuple(tiles.shape)}")
        if tuple(tiles.shape[1:]) != (self.config.height, self.config.width):
            raise ValueError(f"Expected grid {self.config.height}×{self.config.width}, got {tuple(tiles.shape[1:])}")
        one_hot = F.one_hot(tiles.long(), num_classes=self.config.num_tiles).permute(0, 3, 1, 2).float()
        flattened = self.encoder(one_hot).flatten(start_dim=1)
        return self.to_mu(flattened), self.to_logvar(flattened)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, latent: Tensor) -> Tensor:
        encoded = self.from_latent(latent).view(latent.shape[0], *self.encoded_shape)
        logits = self.decoder(encoded)
        return logits[:, :, : self.config.height, : self.config.width]

    def forward(self, tiles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(tiles)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

    def reconstruct(self, tiles: Tensor) -> Tensor:
        """Decode posterior means for deterministic reconstruction inspection."""
        mu, _ = self.encode(tiles)
        return self.decode(mu)

    def sample(self, count: int, device: torch.device) -> Tensor:
        latent = torch.randn(count, self.config.latent_dim, device=device)
        return self.decode(latent).argmax(dim=1)


def vae_loss(logits: Tensor, targets: Tensor, mu: Tensor, logvar: Tensor, beta: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return negative-ELBO loss, reconstruction CE, and KL, each batch-averaged."""
    reconstruction = F.cross_entropy(logits, targets.long(), reduction="mean")
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1))
    return reconstruction + beta * kl, reconstruction, kl
