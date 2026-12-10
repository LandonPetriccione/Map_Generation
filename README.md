# Playable Level Generation

Foundation and baseline VAE for a research project on AI-generated, Mario-like 2D platformer levels.

- downloads the **Super Mario Bros / Processed** text-grid subset from the [Video Game Level Corpus (VGLC)](https://github.com/TheVGLC/TheVGLC);
- validates the source grids and records their discovered tile vocabulary;
- slices each source-height level into fixed-width training screens without crossing level boundaries;
- writes deterministic train/validation/test splits and PNG grid previews; and
- includes a small original smoke-test level for checking the tooling before downloading data.
- trains a convolutional variational autoencoder (VAE) with categorical tile reconstruction;
- samples novel 14×16 tile windows from the learned latent prior; and
- exports reconstruction/KL metrics and a PCA view of encoder latent means.

Physics, A* playability evaluation, diffusion, transformers, and Java runtime integration remain later milestones.

## Quick start

Requires Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Or create the project environment and run every script through it.
.\scripts\setup_env.ps1
.\scripts\run.ps1 scripts\train_vae.py --help

# Fetch only the VGLC SMB processed grid files (network access required).
python scripts/fetch_vglc.py

# Inspect and turn the full levels into 14x16 screens. The current VGLC
# processed SMB snapshot has 14 tile rows. Stride 1 is the
# research default and typically yields thousands of overlapping examples.
python scripts/prepare_smb.py --window-width 16 --stride 1

# Optional: add 128 original supplemental platformer samples, rebuild the feed,
# then train a wider 14x32 VAE for long-strip visualization.
python scripts/create_sample_levels.py --count 128 --force
python scripts/prepare_smb.py --extra-source data\raw\original_platformer_samples
python scripts/prepare_smb.py --extra-source data\raw\original_platformer_samples --window-width 32 --output data\processed_w32

# Produce a readable contact sheet from the prepared dataset.
python scripts/render_previews.py --split train --count 32

# Weeks 3-6: train the categorical tile VAE. Uses CUDA when available,
# otherwise runs on CPU. The best checkpoint and metrics go in artifacts/.
python scripts/train_vae.py --epochs 60
python scripts/train_vae.py --dataset data\processed_w32\smb_windows.npz --metadata data\processed_w32\metadata.json --output artifacts\vae_w32 --epochs 60

# Sample decoded grids and inspect how the VAE organised the dataset.
python scripts/generate_levels.py --count 32
python scripts/inspect_latent_space.py

# Render custom visual tile legend and a longer 160-tile generated level strip.
python scripts/render_tile_guide.py
python scripts/generate_level_strip.py --length 160 --count 4 --clean

# Decode terrain from the trained wide VAE, then run the A* playability agent.
python scripts/build_playable_levels.py --count 4 --width 192 --checkpoint artifacts/vae_w32/best.pt

# Turn the real dataset metadata, recorded training curve, VAE-derived levels,
# and freshly re-evaluated A* routes into an animated project simulation.
python scripts/render_simulation_video.py

# Run the project checks.
python -m unittest discover -s tests -v
```

If downloading is unavailable, download/clone [TheVGLC](https://github.com/TheVGLC/TheVGLC) yourself and point the fetch script at its `Super Mario Bros/Processed` directory:

```powershell
python scripts/fetch_vglc.py --source "C:\path\to\TheVGLC\Super Mario Bros\Processed"
```

## Data contract

VGLC source levels are plain text grids. A row is a tile row and a character is a tile. The source file is immutable once fetched; derived datasets are stored under `data/processed/` and ignored by Git. The currently fetched VGLC SMB *Processed* subset is rectangular and 14 rows high; the preparation step validates this rather than padding it to an assumed size. It keeps the original characters rather than prematurely collapsing tiles, and creates whole-level splits to prevent neighboring windows of one level appearing in both train and test.

`data/processed/metadata.json` records the source manifest, tile-to-index mapping, preparation arguments, level split, and counts. Treat it as the provenance record for any future experiment.

## Baseline VAE (Weeks 3-6)

The baseline is intentionally small: source tile IDs are one-hot encoded, two strided convolutions produce a posterior mean and log-variance, and a mirrored decoder outputs one categorical logit distribution per tile. The loss is the mean categorical cross-entropy plus a warm-started KL-divergence penalty (the negative ELBO). The exact input shape and tile vocabulary are read from the prepared dataset metadata; the current VGLC snapshot produces **14×16** samples with 13 tile classes.

Training stores `best.pt`, `last.pt`, and `metrics.csv` under `artifacts/vae/`. `best.pt` embeds the architecture configuration and tile mapping, so generation is self-contained. `scripts/generate_levels.py` samples `z ~ N(0, I)`, decodes tiles by categorical argmax, writes text grids, and renders a neutral contact sheet. Generated grids are candidate layouts only—they have not been declared playable. The later A* stage must evaluate every candidate.

Useful small-run commands:

```powershell
# Fast end-to-end hardware check (not a converged research run)
python scripts/train_vae.py --epochs 2 --max-train-batches 4 --max-validation-batches 2

# Reconstruct held-out samples for qualitative inspection
python scripts/generate_levels.py --mode reconstruct --split validation --count 16
```

## Tile previews and sprites

The preview renderer uses original, code-drawn tiles rather than copyrighted game art. See the organized [project guide](docs/PROJECT_GUIDE.md#8-data-and-asset-policy).

## Simulation video

`scripts/render_simulation_video.py` creates `artifacts/playability/simulation/map_creation_and_testing.gif` and a matching JSON manifest. By default it features six independently revalidated maps, one genuine rejected raw-VAE candidate, and two evaluator-checked stress variants: an extra-enemy wall and a wide void. It starts with the actual training-data feed and recorded VAE metrics, then re-runs the physics-aware A* evaluator while slowly animating movement, jumps, turret-cannon fire, and the final walk from the last pipe to the orb. The script refuses to render a passing claim if a featured saved level no longer passes.

The default route review preserves up to 96 states per map at 5 FPS and holds each post-pipe movement state for three beats. Use `--frames-per-level` and `--post-pipe-hold` to make a review even more granular.

Generated levels place the final collectible above the last pipe, rather than on a separate terminal ground stretch. The route animation stops at collection; it does not add a per-map post-collection result card.

## Untrained long-level practice

`scripts/render_untrained_practice_video.py` creates `artifacts/playability/practice/long_practice_learning.gif`. Attempt one starts with no learned action values. After every rollout, the script applies tabular Q-learning updates to its observation-blind action-policy model, displays the training panel in the GIF, and uses the updated model for the following attempt. The terrain VAE remains frozen. The transition buffer and learned Q-policy are both saved alongside the video.

## Project layout

```
configs/              preparation defaults and tile-display palette
data/raw/             fetched VGLC text grids (ignored)
data/processed/       generated `.npz` dataset + metadata (ignored)
data/samples/         original tooling smoke-test grid
docs/                 organized project guide, legacy notes, and workflow records
scripts/              fetch, prepare, train, sample, inspect, and preview commands
src/plg/              reusable data, VAE, and rendering code
tests/                no-network unit tests for data and model shapes
```

## VGLC attribution

The downloader preserves a source manifest and the VGLC URL. For academic use, cite: Summerville, Snodgrass, Mateas, and Ontañón (2016), *The VGLC: The Video Game Level Corpus*, Proceedings of the 7th Workshop on Procedural Content Generation. The upstream repository states it is MIT licensed; review its current license and any relevant game-data considerations before redistribution.

## Next planned milestone

Week 7 will connect candidate grids to a game/runtime format; Weeks 8-9 will add the physics-aware A* playability evaluation and targeted latent sampling. Diffusion and transformer models should use the same dataset contract as a comparative future baseline.
