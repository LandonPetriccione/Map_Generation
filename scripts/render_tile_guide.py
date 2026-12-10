#!/usr/bin/env python
"""Render a labeled diagram of the project's original preview tile artwork."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.render import render_tile_guide  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "visuals" / "custom_tile_guide.png")
    parser.add_argument("--tile-size", type=int, default=72)
    args = parser.parse_args()
    if args.tile_size < 24:
        parser.error("tile size must be at least 24")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render_tile_guide(args.tile_size).save(args.output)
    print(f"Wrote custom tile guide to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
