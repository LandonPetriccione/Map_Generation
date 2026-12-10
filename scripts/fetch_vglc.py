#!/usr/bin/env python
"""Fetch the VGLC SMB processed text grids and write a provenance manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "vglc_smb"
ARCHIVE_URL = "https://github.com/TheVGLC/TheVGLC/archive/refs/heads/master.zip"
SOURCE_SUFFIX = Path("Super Mario Bros") / "Processed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_processed_dir(root: Path) -> Path:
    matches = [
        path
        for path in root.rglob("Processed")
        if path.is_dir() and path.parent.name == "Super Mario Bros"
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one '{SOURCE_SUFFIX}' directory in archive, found {len(matches)}")
    return matches[0]


def copy_levels(source: Path, destination: Path) -> list[dict[str, str]]:
    files = sorted(path for path in source.rglob("*.txt") if path.is_file())
    if not files:
        raise RuntimeError(f"No .txt levels found in {source}")
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for level in files:
        target = destination / level.name
        if target.exists() and target.read_bytes() != level.read_bytes():
            raise RuntimeError(f"Refusing to overwrite different file: {target}")
        shutil.copy2(level, target)
        records.append({"file": target.name, "sha256": sha256(target)})
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing VGLC Super Mario Bros/Processed directory")
    parser.add_argument("--force", action="store_true", help="Replace a previous fetched dataset directory")
    args = parser.parse_args()

    if RAW_DIR.exists() and any(RAW_DIR.glob("*.txt")) and not args.force:
        print(f"VGLC grids already present in {RAW_DIR}. Use --force to replace them.")
        return 0
    if RAW_DIR.exists() and args.force:
        shutil.rmtree(RAW_DIR)

    # Keep temporary extraction inside the repository. This avoids platform
    # sandbox cleanup issues with a system temporary directory and ensures an
    # interrupted download never pollutes the raw dataset directory.
    interim = ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vglc_fetch_", dir=interim, ignore_cleanup_errors=True) as temp_name:
        temp = Path(temp_name)
        archive_sha256 = None
        if args.source:
            source = args.source.resolve()
            source_url = f"local:{source}"
        else:
            archive = temp / "vglc.zip"
            print(f"Downloading {ARCHIVE_URL}")
            try:
                urllib.request.urlretrieve(ARCHIVE_URL, archive)
            except OSError as exc:
                print(f"Download failed: {exc}", file=sys.stderr)
                print("Retry later or use --source with a local VGLC Processed directory.", file=sys.stderr)
                return 2
            archive_sha256 = sha256(archive)
            with zipfile.ZipFile(archive) as zip_file:
                zip_file.extractall(temp / "unpacked")
            source = find_processed_dir(temp / "unpacked")
            source_url = ARCHIVE_URL

        records = copy_levels(source, RAW_DIR)
    manifest = {
        "dataset": "The Video Game Level Corpus (VGLC), Super Mario Bros / Processed",
        "source_url": source_url,
        "archive_sha256": archive_sha256,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": records,
    }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Fetched {len(records)} VGLC level grids into {RAW_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
