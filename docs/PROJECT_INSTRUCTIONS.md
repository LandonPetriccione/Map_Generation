# Legacy Project Notes

> The current operational documentation is [PROJECT_GUIDE.md](PROJECT_GUIDE.md). It supersedes these chronological notes and should be used for setup, data preparation, training, generation, and troubleshooting.

This document is the single operating guide for the procedural platformer-level generation project. It covers the completed data foundation and VAE baseline, how to reproduce them, and the boundaries of the current system.

## 1. Environment setup

Requires Python 3.10 or later. Use a virtual environment so training dependencies stay isolated from other Python projects.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project uses NumPy and Pillow for data preparation/inspection and PyTorch for the VAE.

If VS Code or PowerShell reports unresolved `torch`, `numpy`, or `plg` imports, create the local environment and run through the supplied launcher:

```powershell
.\scripts\setup_env.ps1
.\scripts\run.ps1 scripts\train_vae.py --help
```

The workspace includes `.vscode/settings.json`, which selects `.venv` and adds `src/` to the editor's import path. The setup environment uses the verified machine-wide package set but excludes conflicting user-site packages. Reload the VS Code window after setup if existing diagnostics remain visible.

## 2. Get and prepare the VGLC data

The project uses the **Super Mario Bros / Processed** text-grid subset from the [Video Game Level Corpus](https://github.com/TheVGLC/TheVGLC). Fetch it and prepare fixed-width training examples:

```powershell
python scripts/fetch_vglc.py
python scripts/prepare_smb.py --validate-only
python scripts/prepare_smb.py --window-width 16 --stride 1
python scripts/render_previews.py --split train --count 32
```

If the VGLC archive cannot be downloaded by the script, obtain it manually and pass its `Super Mario Bros/Processed` directory to `fetch_vglc.py`.

```powershell
python scripts/fetch_vglc.py --source "C:\path\to\TheVGLC\Super Mario Bros\Processed"
```

### Add more training and test data

Any extra folder of rectangular VGLC-style `.txt` grids can be added to the feed. Every folder must use the same grid height as the primary SMB source (currently 14 rows). Level names are automatically namespaced, so identical filenames from different folders remain safe.

```powershell
# This command works with the supplemental source already included in this project.
python scripts/prepare_smb.py `
  --extra-source data\raw\original_platformer_samples `
  --validation-fraction 0.15 --test-fraction 0.15
```

For your own data, first create a folder containing one or more rectangular 14-row `.txt` tile grids, then use its real path. For example, after adding files to `data\raw\my_levels`:

```powershell
# Split your added source normally.
python scripts/prepare_smb.py --extra-source data\raw\my_levels

# Or deliberately assign an existing custom source to training while VGLC
# continues supplying validation and test levels.
python scripts/prepare_smb.py --train-source data\raw\my_levels
```

`additional_levels`, `custom_train`, and `custom_test` were illustrative names, not folders that already exist in this project.

Running `prepare_smb.py` replaces only the prepared `smb_windows.npz` and metadata feed. Retrain the VAE after changing the feed; an old checkpoint may no longer match the new vocabulary or data distribution.

By default, preparation requires at least 1,000 training windows. The trainer reads those 14×16 windows directly from `smb_windows.npz`; this is the relevant sample count, not the number of long source-level text files. Use `--min-train-windows` only to lower that guard for a deliberately small smoke test.

### Include the supplied original sample set

The repository can create 128 supplemental original platformer grids. They use the same 14-row symbolic format but are clearly labeled as project-created examples, not VGLC levels. Generate and add them with:

```powershell
python scripts/create_sample_levels.py --count 128 --force
python scripts/prepare_smb.py --extra-source data\raw\original_platformer_samples
python scripts/train_vae.py --epochs 60 --batch-size 256
```

The added folder is split by whole level alongside VGLC data, so its windows contribute to training, validation, and test without cross-split leakage. Use `--force` only when intentionally recreating the original samples.

### Train a wider VAE for strip visuals

The baseline uses 14×16 chunks. The same preparation and model code also support a 14×32 context window, which gives the decoder twice as much horizontal terrain context and produces chunks that align more naturally with the long-strip visualizer.

```powershell
python scripts/prepare_smb.py `
  --extra-source data\raw\original_platformer_samples `
  --window-width 32 --output data\processed_w32
python scripts/train_vae.py `
  --dataset data\processed_w32\smb_windows.npz `
  --metadata data\processed_w32\metadata.json `
  --output artifacts\vae_w32 --epochs 60 --batch-size 256
python scripts/generate_level_strip.py `
  --checkpoint artifacts\vae_w32\best.pt `
  --output artifacts\vae_w32\strips --length 192 --count 4 --clean
```

The 32-column dataset and checkpoint are stored separately from the 16-column baseline, so they can be compared without replacing one another.

### Data rules

- A source level is a rectangular text grid: one character per tile.
- The fetched VGLC SMB processed snapshot has 15 levels, 14 rows each, and 13 observed tile characters.
- `stride=1` creates overlapping 14×16 chunks; the current snapshot produces 2,698 windows.
- Splits occur at the full-level level, not at the window level. This prevents neighboring windows from the same original level leaking into train and validation/test.
- Keep `data/raw/vglc_smb/manifest.json`; it records source file hashes and provenance.
- Review the contact sheet before training for malformed rows, unfamiliar tile symbols, or cropped structures.

## 3. Train the categorical-tile VAE

The VAE predicts a categorical distribution for each tile—not RGB pixels. Integer tile grids are one-hot encoded internally, encoded into a diagonal Gaussian posterior, sampled using the reparameterization trick, and decoded back to tile logits.

```powershell
python scripts/train_vae.py --epochs 60
```

For the recorded baseline run, use:

```powershell
python scripts/train_vae.py --epochs 60 --batch-size 256 --device cpu --output artifacts\vae
```

The objective is the negative ELBO:

`loss = categorical_reconstruction_cross_entropy + beta(epoch) × KL(q(z|x) || N(0, I))`

`beta` warms from zero to its configured target. Training writes these files beneath `artifacts/vae/`:

- `best.pt` — lowest-validation-loss checkpoint, including the architecture and vocabulary.
- `last.pt` — final-epoch checkpoint.
- `metrics.csv` — loss, reconstruction, and KL values per epoch.
- `training_config.json` — command configuration and selected device.

Monitor reconstruction and KL together. A KL value that stays near zero may indicate posterior collapse; high KL with poor reconstruction may mean excessive regularization. Change one setting at a time (`--beta`, `--latent-dim`, or KL warmup) and retain each run's artifacts.

## 4. Generate and inspect candidate level chunks

```powershell
# Samples z from the normal prior, decodes 32 candidate 14×16 grids, and renders them.
python scripts/generate_levels.py --count 32

# Decode held-out validation windows through posterior means for reconstruction QA.
python scripts/generate_levels.py --mode reconstruct --split validation --count 16

# Export posterior means and a two-dimensional PCA plot.
python scripts/inspect_latent_space.py
```

Generated grids are stored as plain text and in contact sheets beneath `artifacts/vae/generated/`. Latent coordinates, a PCA plot, and its variance report are stored beneath `artifacts/vae/latent/`.

### Longer visual level strips

The normal VAE output is a 14×16 chunk. For a presentation-sized level view, generate and stitch a 160-tile strip:

```powershell
python scripts/generate_level_strip.py --length 160 --count 4 --clean
```

The strip generator follows a small latent random walk and tests several next-chunk candidates at every seam, retaining the decoded candidate with the closest four-column overlap. It writes numbered `.txt`, `.png`, and metadata files plus `gallery_overview.png` under `artifacts/vae/strips/`. `--count` controls how many independent seeds are rendered. `--clean` removes only prior strip-gallery output files before generating; it never deletes checkpoints, raw datasets, or code tests. This makes structures and terrain patterns visible at level scale, but the seam matching is visual continuity only—not a full-level generation or playability guarantee.

## 5. Current baseline result

The current expanded wide-window baseline uses 8,596 training windows, 1,016 validation windows, and 1,166 test windows from 15 VGLC levels plus 128 original supplemental levels. It uses 14×32 tile windows, 16 latent dimensions, two strided convolutional encoder layers, Adam with learning rate 0.001, a KL target of 0.01 warmed over ten epochs, CPU training, batch size 256, and seed 42.

The best wide-window checkpoint occurred at epoch 53 of 60:

| Metric | Epoch 1 | Best checkpoint |
| --- | ---: | ---: |
| Validation negative ELBO | 2.3965 | 0.2923 |
| Validation reconstruction cross-entropy | 2.3948 | 0.2591 |
| Validation KL divergence | 1.6619 | 3.3238 |

The first two PCA axes explain 38.7% of variation among validation posterior means. This supports that the wider model has learned a compact representation of terrain/platform patterns while retaining a more varied expanded feed.

## 6. Custom visual tile guide and asset guidance

The repository does not ship Nintendo sprites, ROMs, screenshots, or audio. Dataset inspection uses original, code-drawn tiles from `plg.render`; they are not a reproduction of game artwork and no raw VGLC symbols are drawn over the preview.

```powershell
python scripts/render_tile_guide.py
```

The command writes a visual legend to `artifacts/visuals/custom_tile_guide.png`. It maps each VGLC token to its preview visual: terrain, stone platform, reward crate, collectible orb, roaming creature, pipe segments, and turret. This art is custom procedural placeholder art made for inspecting model output, not a sprite extraction or a commercial game asset.

For a future playable demo, use original or explicitly reusable assets. Record every asset's source and license in `assets/ATTRIBUTION.md`, and keep binary assets outside the training-data directory.

## 7. Verification

Run the automated checks after changing preprocessing or model code:

```powershell
python -m unittest discover -s tests -v
```

The tests cover grid validation/chunking/splitting plus VAE output shape, loss backpropagation, and sampling tile bounds.

## 8. Current boundary and next work

The VAE is a **local chunk generator**, not a full-level generator: it produces 14×16 tile windows. Its output is a novel candidate layout, not evidence that a level is playable.

The next implementation phase must define chunk stitching or conditioning for full levels, convert candidate grids into the target runtime format, and run a physics-aware A* agent against every candidate. Only then can playability rate and targeted latent sampling be evaluated. Diffusion and transformer generators can reuse this project’s prepared arrays and metadata for a comparable later baseline.
