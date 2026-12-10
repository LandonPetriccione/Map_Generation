#!/usr/bin/env python
"""Build VAE-guided levels, evaluate them with A*, and render playthroughs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.checkpoints import load_model  # noqa: E402
from plg.level_builder import build_vae_guided_level  # noqa: E402
from plg.playability import evaluate_playability  # noqa: E402
from plg.render import render_playthrough, render_rows  # noqa: E402
from plg.training import select_device  # noqa: E402


def result_payload(result) -> dict:
    return {
        "playable": result.playable,
        "reason": result.reason,
        "steps": result.steps,
        "explored_states": result.explored_states,
        "final_health": result.final_health,
        "perks_used": result.perks_used,
        "hazard_contacts": result.hazard_contacts,
        "crates_opened": result.crates_opened,
        "standards": asdict(result.standards),
        "actions": list(result.actions),
        "events": [asdict(event) for event in result.events],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "playability" / "levels")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=32,
        help="maximum VAE seeds to try for each requested playable level",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "artifacts" / "vae_w32" / "best.pt",
        help="trained VAE checkpoint used to derive every level's terrain",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.count <= 0 or args.width < 96 or args.tile_size < 12 or args.max_attempts <= 0:
        parser.error("count, tile size, and max attempts must be positive; width must be at least 96")
    if not args.checkpoint.is_file():
        parser.error(
            f"VAE checkpoint does not exist: {args.checkpoint}. "
            "Train the wide model first or pass --checkpoint to a trained .pt file."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    index_to_tile = {index: tile for tile, index in checkpoint["tile_to_index"].items()}
    summaries = []
    used_raw_decodes: set[tuple[str, ...]] = set()
    next_seed = args.seed
    for number in range(1, args.count + 1):
        for attempt in range(1, args.max_attempts + 1):
            level = build_vae_guided_level(model, index_to_tile, args.width, next_seed, device)
            next_seed += 1
            if level.raw_rows in used_raw_decodes:
                continue
            result = evaluate_playability(level.rows, level.start_x)
            if result.playable:
                used_raw_decodes.add(level.raw_rows)
                break
        else:
            raise RuntimeError(
                f"could not find a unique playable VAE decode for level {number} "
                f"after {args.max_attempts} seed(s)"
            )
        stem = f"playable_{number:03d}"
        (args.output / f"{stem}.txt").write_text("\n".join(level.rows) + "\n", encoding="utf-8")
        if level.raw_rows is not None:
            (args.output / f"{stem}_vae_raw.txt").write_text("\n".join(level.raw_rows) + "\n", encoding="utf-8")
            render_rows(level.raw_rows, tile_size=args.tile_size).save(args.output / f"{stem}_vae_raw.png")
        render_rows(level.rows, tile_size=args.tile_size).save(args.output / f"{stem}.png")
        render_playthrough(level.rows, result.path, tile_size=args.tile_size).save(args.output / f"{stem}_agent_path.png")
        payload = {
            "generation_source": "trained_vae_terrain_with_playability_resolver",
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "sampling_attempt": attempt,
            "seed": level.seed,
            "start_x": level.start_x,
            "goal_x": level.goal_x,
            **result_payload(result),
        }
        (args.output / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        summaries.append({"name": stem, **payload})
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "generation_source": "trained_vae_terrain_with_playability_resolver",
                "checkpoint": str(args.checkpoint),
                "checkpoint_epoch": checkpoint.get("epoch"),
                "count": args.count,
                "playable_count": args.count,
                "levels": summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Built {args.count} unique VAE-guided level(s); playable={args.count}/{args.count}; "
        f"checkpoint={args.checkpoint}; output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
