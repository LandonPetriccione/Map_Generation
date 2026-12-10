import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.vae import TileVAE, VAEConfig, vae_loss
from plg.render import render_rows, render_tile_guide
from plg.level_builder import build_standard_level
from plg.playability import evaluate_playability


class TileVAETests(unittest.TestCase):
    def setUp(self):
        self.config = VAEConfig(num_tiles=13, height=14, width=16, latent_dim=5, hidden_channels=8)
        self.model = TileVAE(self.config)
        self.tiles = torch.randint(0, self.config.num_tiles, (3, self.config.height, self.config.width))

    def test_forward_preserves_categorical_grid_shape(self):
        logits, mu, logvar = self.model(self.tiles)
        self.assertEqual(tuple(logits.shape), (3, 13, 14, 16))
        self.assertEqual(tuple(mu.shape), (3, 5))
        self.assertEqual(tuple(logvar.shape), (3, 5))

    def test_loss_backpropagates(self):
        logits, mu, logvar = self.model(self.tiles)
        loss, reconstruction, kl = vae_loss(logits, self.tiles, mu, logvar, beta=0.01)
        loss.backward()
        self.assertGreater(reconstruction.item(), 0)
        self.assertGreaterEqual(kl.item(), 0)
        self.assertIsNotNone(self.model.to_mu.weight.grad)

    def test_sampling_returns_tile_ids(self):
        samples = self.model.sample(4, torch.device("cpu"))
        self.assertEqual(tuple(samples.shape), (4, 14, 16))
        self.assertTrue(torch.all((samples >= 0) & (samples < 13)))

    def test_custom_renderer_draws_tiles_without_text_grid(self):
        image = render_rows(["XSoE?Q<>[]B-----"])
        self.assertEqual(image.size, (16 * 32, 32))
        self.assertGreater(len(set(image.getdata())), 10)
        guide = render_tile_guide(tile_size=24)
        self.assertGreater(guide.width, 0)
        self.assertGreater(guide.height, 0)

    def test_standards_guided_level_is_playable_without_hazard_contact(self):
        level = build_standard_level(width=192, seed=42)
        result = evaluate_playability(level.rows, level.start_x)
        self.assertTrue(result.standards.passed)
        self.assertTrue(result.playable)
        self.assertEqual(result.hazard_contacts, 0)
        self.assertEqual(result.final_health, 2)


if __name__ == "__main__":
    unittest.main()
