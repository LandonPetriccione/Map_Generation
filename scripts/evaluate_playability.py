#!/usr/bin/env python
"""Run the A* playability evaluator on one existing 14-row text-grid level."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.playability import evaluate_playability  # noqa: E402
from plg.render import render_playthrough  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=Path, help="14-row text-grid level to evaluate")
    parser.add_argument("--start-x", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "playability" / "evaluation")
    parser.add_argument("--tile-size", type=int, default=32)
    args = parser.parse_args()
    rows = tuple(line.rstrip("\r\n") for line in args.level.read_text(encoding="utf-8").splitlines())
    result = evaluate_playability(rows, args.start_x)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "level": str(args.level),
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
    (args.output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    render_playthrough(rows, result.path, tile_size=args.tile_size).save(args.output / "agent_path.png")
    print(f"playable={result.playable}; reason={result.reason}; steps={result.steps}; output={args.output}")
    return 0 if result.playable else 1


if __name__ == "__main__":
    raise SystemExit(main())
