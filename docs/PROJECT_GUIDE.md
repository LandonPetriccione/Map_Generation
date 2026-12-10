# Procedural Level Generation Project Guide

This is the day-to-day guide for preparing data, training a VAE, and reviewing generated platformer-level visuals. Use the **wide 14×32 workflow** unless you are intentionally comparing it with the older 14×16 baseline.

## Project at a glance

| Component | Current choice | Purpose |
| --- | --- | --- |
| Primary corpus | VGLC Super Mario Bros / Processed | Original symbolic level grids |
| Supplemental corpus | 128 original project-created levels | Adds varied platform/terrain patterns |
| Recommended window | 14×32 tiles | Wider local context for generation and strip visuals |
| Model | Convolutional categorical VAE | Learns a latent distribution over tile grids |
| Long-level view | Overlap-aware strip stitcher | Makes generated chunks easy to inspect |
| Playability | Not implemented yet | Reserved for the later physics/A* phase |

## 1. Set up the project environment

Run this once after opening the project:

```powershell
.\scripts\setup_env.ps1
```

Run every Python command through the project launcher. This ensures `torch`, `numpy`, Pillow, and the `src/plg` package are found consistently:

```powershell
.\scripts\run.ps1 scripts\train_vae.py --help
```

VS Code is configured to use `.venv`. If import warnings remain after setup, reload the editor window.

## 2. Recommended workflow: wide 14×32 model

Run these commands in order. They are safe to repeat; preparation and training overwrite only their selected output directories.

```powershell
# A. Fetch VGLC once, if data\raw\vglc_smb is not already present.
.\scripts\run.ps1 scripts\fetch_vglc.py

# B. Create or refresh 128 original supplemental levels.
.\scripts\run.ps1 scripts\create_sample_levels.py --count 128 --force

# C. Build the wide prepared feed. It must produce at least 1,000 train windows.
.\scripts\run.ps1 scripts\prepare_smb.py `
  --extra-source data\raw\original_platformer_samples `
  --window-width 32 `
  --output data\processed_w32

# D. Train the wide VAE.
.\scripts\run.ps1 scripts\train_vae.py `
  --dataset data\processed_w32\smb_windows.npz `
  --metadata data\processed_w32\metadata.json `
  --output artifacts\vae_w32 `
  --epochs 60 --batch-size 256

# E. Produce four long, visual level strips and one overview image.
.\scripts\run.ps1 scripts\generate_level_strip.py `
  --checkpoint artifacts\vae_w32\best.pt `
  --output artifacts\vae_w32\strips `
  --length 192 --count 8 --clean
```

The current wide feed contains 143 source levels and 10,778 windows: 8,596 training, 1,016 validation, and 1,166 test.

## 3. Add your own training data

Each source folder must contain one or more UTF-8 `.txt` files. Each file must be a rectangular **14-row** grid using the current tile vocabulary. The preparation script keeps full levels in one split, so neighboring windows cannot leak between train, validation, and test.

1. Create a folder, for example `data\raw\my_levels`.
2. Put your 14-row grid files in that folder.
3. Run one of the following commands.

```powershell
# Normal use: split VGLC and your data across train/validation/test.
.\scripts\run.ps1 scripts\prepare_smb.py --extra-source data\raw\my_levels

# Put your custom data in training only; VGLC still supplies held-out data.
.\scripts\run.ps1 scripts\prepare_smb.py --train-source data\raw\my_levels

# Change normal split fractions if needed.
.\scripts\run.ps1 scripts\prepare_smb.py `
  --extra-source data\raw\my_levels `
  --validation-fraction 0.15 --test-fraction 0.15
```

Do not use placeholder folder names unless you have actually created them. Existing project sources are `data\raw\vglc_smb` and `data\raw\original_platformer_samples`.

## 4. Choose the correct window size

| Use case | Preparation output | Checkpoint output | Window |
| --- | --- | --- | --- |
| Original baseline comparison | `data\processed` | `artifacts\vae` | 14×16 |
| Recommended visual generation | `data\processed_w32` | `artifacts\vae_w32` | 14×32 |

The model reads its dimensions from metadata, so the same training code supports either window. Keep each dataset/checkpoint pair together. A checkpoint trained on 14×16 cannot be used as a 14×32 model.

## 5. Review outputs

| What to review | Location | Command |
| --- | --- | --- |
| Tile visual legend | `artifacts\visuals\custom_tile_guide.png` | `.\scripts\run.ps1 scripts\render_tile_guide.py` |
| Generated wide strips | `artifacts\vae_w32\strips\gallery_overview.png` | Step E above |
| Individual strip grids | `artifacts\vae_w32\strips\strip_###.png` | Step E above |
| Generated chunk sheet | `artifacts\vae_w32\generated\sample_contact_sheet.png` | command below |
| Reconstruction sheet | `artifacts\vae_w32\generated\reconstruct_contact_sheet.png` | command below |
| Training curves | `artifacts\vae_w32\metrics.csv` | open in a spreadsheet/editor |
| Latent PCA | `artifacts\vae_w32\latent\pca.png` | command below |

```powershell
# Prior samples from the 14×32 VAE.
.\scripts\run.ps1 scripts\generate_levels.py `
  --checkpoint artifacts\vae_w32\best.pt `
  --output artifacts\vae_w32\generated --count 16

# Reconstructions of held-out 14×32 windows.
.\scripts\run.ps1 scripts\generate_levels.py `
  --checkpoint artifacts\vae_w32\best.pt `
  --dataset data\processed_w32\smb_windows.npz `
  --output artifacts\vae_w32\generated `
  --mode reconstruct --split validation --count 16

# Latent-space inspection.
.\scripts\run.ps1 scripts\inspect_latent_space.py `
  --checkpoint artifacts\vae_w32\best.pt `
  --dataset data\processed_w32\smb_windows.npz `
  --output artifacts\vae_w32\latent
```

`--clean` on the strip generator removes only old strip images, text grids, and strip manifests in that output folder. It never deletes models, source data, or automated tests.

## 6. Read training results

The VAE objective is categorical reconstruction cross-entropy plus a warm-started KL-divergence penalty (negative ELBO). In `metrics.csv`, look for a falling validation reconstruction loss and a non-zero, stable KL value.

The current 14×32 baseline’s best checkpoint is epoch 53 of 60:

| Metric | Value |
| --- | ---: |
| Validation negative ELBO | 0.2923 |
| Validation reconstruction cross-entropy | 0.2591 |
| Validation KL divergence | 3.3238 |

Change one training setting at a time (`--beta`, `--latent-dim`, or `--kl-warmup-epochs`) and use a different `--output` folder for each experiment.

## 7. Verify changes

Run this after modifying preprocessing, model, rendering, or script code:

```powershell
.\scripts\run.ps1 -m unittest discover -s tests -v
```

## 8. Data and asset policy

- VGLC files remain raw provenance data; preserve `data\raw\vglc_smb\manifest.json`.
- The original supplemental sample set is project-created and not copied VGLC or commercial-game content.
- Preview graphics are custom code-drawn tiles, not commercial sprites, ROMs, screenshots, or audio.
- Generated images are visual candidates only. They are not verified playable levels.

## 9. Build and evaluate playable levels

The playable-level command starts with a fresh decode from the trained 14x32 VAE for every seed. It turns the decoded lower-grid structure into the terrain silhouette and uses decoded local features to place landmarks, so changing the seed creates a different model-derived level rather than selecting a hand-authored layout. A small playability resolver adds rare required interactions that an unconstrained VAE may omit: stone platforms, both reward-crate types, collectibles, enemies, pipes, turrets, and the final collectible orb.

```powershell
# Build four structured levels, run A* against each one, and render the route.
.\scripts\run.ps1 scripts\build_playable_levels.py --count 4 --width 192 --checkpoint artifacts\vae_w32\best.pt

# Evaluate any existing 14-row text-grid level separately.
.\scripts\run.ps1 scripts\evaluate_playability.py `
  artifacts\playability\levels\playable_001.txt
```

For every built level, `artifacts\playability\levels\` contains:

- `playable_###.png` — the custom-tile level view.
- `playable_###_vae_raw.png` and `.txt` — the unmodified VAE decode used as the source signal for that level. These are the proof that each seed begins with trained-model output.
- `playable_###_agent_path.png` — the A* route; cyan marks spawn and gold marks the collected end orb.
- `playable_###.json` — standards outcome, action sequence, crate rewards, hazard contacts, and final health.
- `summary.json` — aggregate pass/fail result.

The evaluator uses simplified project physics: horizontal movement, jumping, gravity, solid tiles, enemy contact, turret lanes, and crate rewards. A `?` crate gives one shield perk; a `Q` crate gives four. Crates remain useful optional resources, but the A* planner treats every enemy or turret contact as worse than a longer route. The final orb is generated above the last pipe, so a level ends there rather than on an extra ground-level closing stretch. A level passes only if it meets the structural standard, reaches and collects that orb, and does so without a hazard hit or a void fall.

## 10. Render the simulation video

After building at least two playable levels, render the project story with:

```powershell
.\scripts\run.ps1 scripts\render_simulation_video.py
```

This writes `artifacts\playability\simulation\map_creation_and_testing.gif` plus a JSON manifest. By default, the animation reviews one genuine rejected raw-VAE candidate, two evaluator-checked stress variants (an extra-enemy wall and a wide void), and six independently revalidated resolved maps. It begins with the real source-grid counts and 14×32 dataset split, plots the recorded VAE validation curve, then shows the A* test agent moving and jumping through the maps at a reviewable pace. Turret-cannon shots are animated while the agent crosses their lanes. The renderer keeps every route state from the last pipe through final-orb collection and holds each of those states for two GIF beats, so the last segment cannot skip directly to a pass frame.

The video is intentionally precise about roles: the VAE generates the terrain signal; a standards resolver makes the small set of required gameplay interactions explicit; and the A* test agent validates a pass using the project's simplified physics. The renderer independently re-runs every featured route and stops instead of writing a successful video if one no longer passes.

### Long untrained practice video

Render a separate long-level experience-collection run with:

```powershell
.\scripts\run.ps1 scripts\render_untrained_practice_video.py
```

This builds a long VAE-guided level, verifies it has an A* reference solution, then runs six repeated 180-step attempts. Attempt one uses no learned action values. After every attempt, the script applies tabular Q-learning to the newly collected transitions, inserts a training panel into the GIF, and passes the updated policy to the next attempt. It writes `artifacts\playability\practice\long_practice_learning.gif`, its manifest, the generated long-level grid, the transition buffer, and the learned Q-policy. The terrain VAE remains frozen; only the separate action-policy model is trained.

Useful controls:

```powershell
# Feature all currently saved maps and use a different data-grid example.
.\scripts\run.ps1 scripts\render_simulation_video.py `
  --max-levels 8 `
  --source-grid data\raw\original_platformer_samples\sample_021.txt `
  --loop
```

## 11. What is next

The current generator creates local windows and visually stitched strips. The next phase should add full-level assembly/conditioning, conversion to a runtime format, and physics-aware A* evaluation. Diffusion and transformer models can later train on the same prepared datasets for comparison.
