#!/usr/bin/env python
"""Render a reproducible animated project story from data to passed levels.

The GIF deliberately distinguishes the trained VAE from the A* test agent.  It
uses saved dataset metadata, training metrics, VAE-derived playable maps, and
re-evaluated routes; it is not a recording of a commercial-game runtime.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.playability import PlayabilityResult, StepEvent, evaluate_playability  # noqa: E402
from plg.render import render_rows  # noqa: E402


FRAME_SIZE = (1152, 648)
HEADER_HEIGHT = 96
WORLD_TILE_SIZE = 22
WORLD_TILES_WIDE = 44
INK = "#EAF3FF"
MUTED = "#A8B9CF"
PANEL = "#10233B"
PANEL_DARK = "#0B192B"
CYAN = "#48D8E5"
GOLD = "#FFD76B"
SUCCESS = "#70E0A2"
ALERT = "#FF8A65"


@dataclass(frozen=True)
class Playback:
    """A level plus a freshly calculated route used by the animation."""

    name: str
    rows: tuple[str, ...]
    raw_rows: tuple[str, ...] | None
    start_x: int
    report: dict
    result: PlayabilityResult


@dataclass(frozen=True)
class RejectedCandidate:
    """A candidate whose structural or physics check has genuinely failed."""

    name: str
    rows: tuple[str, ...]
    reason: str
    method: str
    focus_x: int
    missing_tiles: tuple[str, ...] = ()


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _base_frame(stage: str, title: str, subtitle: str) -> Image.Image:
    image = Image.new("RGB", FRAME_SIZE, "#081625")
    draw = ImageDraw.Draw(image)
    # A restrained grid makes the presentation feel like a systems simulation
    # while keeping the original code-drawn map tiles prominent.
    for x in range(0, FRAME_SIZE[0], 48):
        draw.line((x, HEADER_HEIGHT, x, FRAME_SIZE[1]), fill="#0B2033", width=1)
    for y in range(HEADER_HEIGHT, FRAME_SIZE[1], 48):
        draw.line((0, y, FRAME_SIZE[0], y), fill="#0B2033", width=1)
    draw.rectangle((0, 0, FRAME_SIZE[0], HEADER_HEIGHT), fill="#0B1D31")
    draw.rectangle((0, HEADER_HEIGHT - 2, FRAME_SIZE[0], HEADER_HEIGHT), fill=CYAN)
    stage_x = (FRAME_SIZE[0] - 146) // 2 if stage == "05 / TEST" else 30
    draw.rounded_rectangle((stage_x, 26, stage_x + 146, 57), radius=15, fill="#16435A", outline="#2D87A7")
    draw.text((stage_x + 16, 34), stage, font=_font(14, True), fill=CYAN)
    draw.text((202, 18), title, font=_font(28, True), fill=INK)
    draw.text((204, 55), subtitle, font=_font(15), fill=MUTED)
    return image


def _panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = PANEL) -> None:
    draw.rounded_rectangle(box, radius=18, fill=fill, outline="#234865", width=2)


def _pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: str, color: str = "#06131F") -> None:
    font = _font(13, True)
    left, top = xy
    bounds = draw.textbbox((left, top), text, font=font)
    draw.rounded_rectangle((left, top, bounds[2] + 18, top + 27), radius=13, fill=fill)
    draw.text((left + 9, top + 6), text, font=font, fill=color)


def _centered_pills(draw: ImageDraw.ImageDraw, y: int, entries: list[tuple[str, str, str]], gap: int = 24) -> None:
    """Draw the short live-play controls as one centered group."""
    font = _font(13, True)
    widths = [draw.textbbox((0, 0), text, font=font)[2] + 18 for text, _, _ in entries]
    x = (FRAME_SIZE[0] - sum(widths) - gap * (len(entries) - 1)) // 2
    for (text, fill, color), width in zip(entries, widths, strict=True):
        _pill(draw, (x, y), text, fill, color)
        x += width + gap


def _paste_preview(frame: Image.Image, rows: tuple[str, ...], box: tuple[int, int, int, int], tile_size: int = 18) -> None:
    preview = render_rows(rows, tile_size=tile_size)
    width, height = box[2] - box[0], box[3] - box[1]
    preview.thumbnail((width, height), Image.Resampling.LANCZOS)
    x = box[0] + (width - preview.width) // 2
    y = box[1] + (height - preview.height) // 2
    frame.paste(preview, (x, y))
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle(box, radius=14, outline="#315A75", width=2)


def _window(rows: tuple[str, ...], focus_x: int, width: int = WORLD_TILES_WIDE) -> tuple[tuple[str, ...], int]:
    level_width = len(rows[0])
    width = min(width, level_width)
    left = min(max(0, focus_x - width // 3), level_width - width)
    return tuple(row[left : left + width] for row in rows), left


def _read_rows(path: Path) -> tuple[str, ...]:
    rows = tuple(line.rstrip("\r\n") for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"Expected a non-empty rectangular grid in {path}")
    return rows


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _metadata_stats(path: Path) -> dict:
    metadata = _read_json(path)
    sources = metadata.get("sources", [])
    counts = metadata.get("window_counts", {})
    return {
        "source_levels": sum(int(source.get("level_count", 0)) for source in sources),
        "source_names": [str(source.get("namespace", "source")).replace("source_1_", "").replace("source_2_", "") for source in sources],
        "source_counts": [int(source.get("level_count", 0)) for source in sources],
        "window_width": int(metadata.get("window_width", 0)),
        "grid_height": int(metadata.get("grid_height", 0)),
        "window_counts": {name: int(value) for name, value in counts.items()},
        "total_windows": sum(int(value) for value in counts.values()),
    }


def _training_metrics(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def _load_playbacks(levels_dir: Path, maximum: int) -> list[Playback]:
    paths = sorted(path for path in levels_dir.glob("playable_*.txt") if not path.stem.endswith("_vae_raw"))
    if len(paths) < 2:
        raise ValueError(f"Need at least two playable_###.txt maps in {levels_dir}; found {len(paths)}")
    playbacks: list[Playback] = []
    for path in paths[:maximum]:
        report_path = path.with_suffix(".json")
        if not report_path.is_file():
            raise FileNotFoundError(f"Missing saved validation report for {path.name}: {report_path}")
        report = _read_json(report_path)
        rows = _read_rows(path)
        result = evaluate_playability(rows, int(report.get("start_x", 2)))
        if not result.playable:
            raise ValueError(f"{path.name} no longer passes the A* validation: {result.reason}")
        raw_path = path.with_name(f"{path.stem}_vae_raw.txt")
        raw_rows = _read_rows(raw_path) if raw_path.is_file() else None
        playbacks.append(Playback(path.stem, rows, raw_rows, int(report.get("start_x", 2)), report, result))
    return playbacks


def _load_rejected_candidates(levels_dir: Path, maximum: int = 2) -> list[RejectedCandidate]:
    """Combine a raw structural rejection with varied tested failure variants."""
    candidates: list[RejectedCandidate] = []
    for path in sorted(levels_dir.glob("playable_*_vae_raw.txt")):
        rows = _read_rows(path)
        result = evaluate_playability(rows, 2)
        if result.playable:
            continue
        candidates.append(
            RejectedCandidate(
                path.stem.replace("_vae_raw", ""),
                rows,
                result.reason,
                "RAW VAE / STRUCTURAL GATE",
                len(rows[0]) // 2,
                result.standards.missing_tiles,
            )
        )
        if len(candidates) == maximum:
            break
    if not candidates:
        raise ValueError(f"No rejected raw VAE candidates were found in {levels_dir}")
    return candidates


def _replace_tiles(rows: tuple[str, ...], replacements: dict[tuple[int, int], str]) -> tuple[str, ...]:
    grid = [list(row) for row in rows]
    for (x, y), tile in replacements.items():
        grid[y][x] = tile
    return tuple("".join(row) for row in grid)


def _stress_failure_candidates(playback: Playback) -> list[RejectedCandidate]:
    """Create distinct, evaluator-checked failure modes from a generated map.

    These are labelled stress variants in the film: they demonstrate that a
    generated map can fail physics even when it initially meets the structural
    token requirements. They are never presented as direct raw-VAE decodes.
    """
    variants: list[tuple[str, str, int, tuple[str, ...]]] = []
    width = len(playback.rows[0])

    # Search rather than assume that VAE-derived terrain leaves a specific
    # flat patch. Every chosen result must retain the structural standard and
    # fail the actual evaluator, so it remains a truthful physics failure.
    for length in (24, 20, 16, 12):
        for start in range(12, width - length - 8):
            enemy_wall = _replace_tiles(playback.rows, {(x, 12): "E" for x in range(start, start + length)})
            enemy_result = evaluate_playability(enemy_wall, playback.start_x)
            if enemy_result.standards.passed and not enemy_result.playable:
                variants.append(("enemy_wall", "STRESS VARIANT / ENEMY WALL", start + length // 2, enemy_wall))
                break
        if variants:
            break

    for length in (24, 20, 16, 12):
        for start in range(12, width - length - 8):
            replacements = {
                (x, y): "-"
                for x in range(start, start + length)
                for y in range(9, 14)
                if playback.rows[y][x] in {"X", "S"}
            }
            wide_void = _replace_tiles(playback.rows, replacements)
            void_result = evaluate_playability(wide_void, playback.start_x)
            if void_result.standards.passed and not void_result.playable:
                variants.append(("wide_void", "STRESS VARIANT / WIDE VOID", start + length // 2, wide_void))
                break
        if len(variants) == 2:
            break
    if len(variants) != 2:
        raise ValueError("Could not derive both structurally valid stress-failure variants from the generated map")
    candidates = []
    for name, method, focus_x, rows in variants:
        result = evaluate_playability(rows, playback.start_x)
        candidates.append(RejectedCandidate(name, rows, result.reason, method, focus_x, result.standards.missing_tiles))
    return candidates


def _source_rows(path: Path | None, fallback: Playback, window_width: int) -> tuple[str, ...]:
    if path is not None:
        return _read_rows(path)
    default = ROOT / "data" / "raw" / "original_platformer_samples" / "sample_001.txt"
    rows = _read_rows(default) if default.is_file() else (fallback.raw_rows or fallback.rows)
    return tuple(row[:window_width] for row in rows)


def _data_frames(source_rows: tuple[str, ...], stats: dict) -> list[Image.Image]:
    frames: list[Image.Image] = []
    source_window = tuple(row[: stats["window_width"]] for row in source_rows)
    split_labels = [f"{name.title()}: {count:,}" for name, count in stats["window_counts"].items()]
    for tick in range(14):
        progress = (tick + 1) / 14
        frame = _base_frame("01 / DATA", "From symbolic training grids", "Source levels are segmented before model training; their provenance and splits stay intact.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (48, 134, 657, 501))
        _paste_preview(frame, source_window, (70, 168, 635, 412), tile_size=18)
        draw.text((74, 432), "Example source grid — first training window", font=_font(16, True), fill=INK)
        draw.text((74, 458), f"{stats['grid_height']} rows × {stats['window_width']} columns · fixed-width categorical tiles", font=_font(14), fill=MUTED)
        _panel(draw, (689, 134, 1104, 501), PANEL_DARK)
        draw.text((720, 169), "TRAINING FEED", font=_font(16, True), fill=CYAN)
        top = 213
        for index, (name, count) in enumerate(zip(stats["source_names"], stats["source_counts"], strict=True)):
            visible = math.floor(count * min(1.0, progress * 1.6))
            draw.text((720, top + index * 57), name.replace("_", " ").title(), font=_font(15, True), fill=INK)
            draw.text((720, top + 23 + index * 57), f"{visible:,} complete source levels", font=_font(14), fill=MUTED)
        draw.line((720, 342, 1069, 342), fill="#2A516C", width=2)
        reveal = math.floor(stats["total_windows"] * progress)
        draw.text((720, 368), f"{reveal:,} / {stats['total_windows']:,} windows", font=_font(24, True), fill=GOLD)
        draw.text((720, 401), "Split without neighboring-window leakage", font=_font(14), fill=MUTED)
        _pill(draw, (720, 437), "  ·  ".join(split_labels), "#B9E8EC", "#123744")
        draw.rounded_rectangle((48, 546, 1104, 578), radius=16, fill="#142C43")
        draw.rounded_rectangle((50, 548, 50 + int(1052 * progress), 576), radius=14, fill=CYAN)
        draw.text((58, 597), "Raw grids → validated tiles → 14×32 training windows", font=_font(17, True), fill=INK)
        frames.append(frame)
    return frames


def _training_frames(metrics: list[dict[str, float]], stats: dict) -> list[Image.Image]:
    frames: list[Image.Image] = []
    best = min(metrics, key=lambda row: row["validation_loss"])
    chart = (72, 184, 732, 501)
    values = [row["validation_loss"] for row in metrics]
    low, high = min(values), max(values)
    span = max(high - low, 0.001)
    for tick in range(18):
        progress = (tick + 1) / 18
        visible = max(2, round(len(metrics) * progress))
        frame = _base_frame("02 / TRAIN", "A VAE learns local level structure", "Categorical reconstruction improves while KL regularisation shapes a sampleable latent space.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (48, 134, 762, 540))
        draw.text((78, 153), "VALIDATION NEGATIVE ELBO", font=_font(15, True), fill=CYAN)
        left, top, right, bottom = chart
        draw.line((left, bottom, right, bottom), fill="#4A6F88", width=2)
        draw.line((left, top, left, bottom), fill="#4A6F88", width=2)
        for guide in range(1, 4):
            y = top + guide * (bottom - top) // 4
            draw.line((left, y, right, y), fill="#1A3951", width=1)
        points = []
        for index, value in enumerate(values[:visible]):
            x = left + round((right - left) * index / max(1, len(values) - 1))
            y = bottom - round((bottom - top) * (value - low) / span)
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=CYAN, width=4)
        for point in points[::max(1, len(points) // 12)]:
            draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=GOLD)
        draw.text((left, bottom + 14), "Epoch 1", font=_font(13), fill=MUTED)
        draw.text((right - 66, bottom + 14), f"Epoch {len(metrics)}", font=_font(13), fill=MUTED)
        draw.text((left + 8, top + 4), f"{high:.3f}", font=_font(13), fill=MUTED)
        draw.text((left + 8, bottom - 20), f"{low:.3f}", font=_font(13), fill=MUTED)
        _panel(draw, (794, 134, 1104, 540), PANEL_DARK)
        draw.text((824, 170), "MODEL SNAPSHOT", font=_font(16, True), fill=CYAN)
        entries = (
            ("Input", f"{stats['grid_height']} × {stats['window_width']} tiles"),
            ("Training windows", f"{stats['window_counts'].get('train', 0):,}"),
            ("Best epoch", f"{int(best['epoch'])}"),
            ("Best validation", f"{best['validation_loss']:.4f}"),
            ("Output", "New categorical tile maps"),
        )
        for index, (label, value) in enumerate(entries):
            y = 215 + index * 56
            draw.text((824, y), label.upper(), font=_font(12, True), fill=MUTED)
            draw.text((824, y + 18), value, font=_font(17, True), fill=INK)
        draw.text((72, 576), "The video reads the recorded metrics; it does not fabricate a training curve.", font=_font(15), fill=MUTED)
        frames.append(frame)
    return frames


def _rejection_frames(candidates: list[RejectedCandidate]) -> list[Image.Image]:
    """Make failed candidate gates visible instead of presenting only wins."""
    frames: list[Image.Image] = []
    for number, candidate in enumerate(candidates, start=1):
        window, _ = _window(candidate.rows, candidate.focus_x)
        missing = " ".join(candidate.missing_tiles) or "unknown requirement"
        for tick in range(10):
            frame = _base_frame(
                "03 / REJECT",
                f"Candidate {number:02d} is not automatically playable",
                "Raw VAE candidates and controlled stress variants use the same checks; a failure does not become a pass by presentation.",
            )
            draw = ImageDraw.Draw(frame)
            _panel(draw, (48, 134, 805, 464))
            _paste_preview(frame, window, (72, 162, 781, 414), tile_size=17)
            draw.text((75, 429), candidate.method, font=_font(15, True), fill=INK)
            _panel(draw, (834, 134, 1104, 464), PANEL_DARK)
            gate = "STANDARDS GATE" if candidate.missing_tiles else "A* PHYSICS CHECK"
            draw.text((864, 172), gate, font=_font(16, True), fill=CYAN)
            draw.text((865, 211), "REJECTED", font=_font(27, True), fill=ALERT)
            if candidate.missing_tiles:
                draw.text((865, 255), "Required tokens", font=_font(15, True), fill=INK)
                draw.text((865, 278), "were not decoded.", font=_font(15, True), fill=INK)
                draw.text((865, 345), "Missing tile aspects:", font=_font(13, True), fill=MUTED)
                draw.text((865, 367), missing, font=_font(16, True), fill=GOLD)
            else:
                draw.text((865, 255), "Structural rules", font=_font(15, True), fill=INK)
                draw.text((865, 278), "pass; physics fails.", font=_font(15, True), fill=INK)
                draw.text((865, 345), "Failure mode:", font=_font(13, True), fill=MUTED)
                draw.text((865, 367), candidate.name.replace("_", " ").upper(), font=_font(16, True), fill=GOLD)
            progress = (tick + 1) / 10
            draw.rounded_rectangle((48, 507, 1104, 540), radius=16, fill="#3A1B24")
            draw.rounded_rectangle((50, 509, 50 + int(1052 * progress), 538), radius=14, fill=ALERT)
            draw.text((48, 574), f"Reason: {candidate.reason}.", font=_font(15), fill=INK)
            source_note = "This is a saved raw VAE decode." if candidate.missing_tiles else "This is a generated stress test checked by the same A* evaluator."
            draw.text((48, 604), source_note, font=_font(14), fill=MUTED)
            frames.append(frame)
    return frames


def _generation_frames(playbacks: list[Playback]) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for index, playback in enumerate(playbacks, start=1):
        raw = playback.raw_rows or playback.rows
        focus = playback.result.path[len(playback.result.path) // 2][0]
        raw_window, _ = _window(raw, focus)
        final_window, _ = _window(playback.rows, focus)
        for tick in range(8):
            blend = tick / 7
            frame = _base_frame("04 / MAPS", f"Map {index:02d}: VAE signal becomes a testable level", "Only after the raw candidate is resolved against the standards can it enter A* testing.")
            draw = ImageDraw.Draw(frame)
            _panel(draw, (48, 134, 1104, 474))
            raw_image = render_rows(raw_window, tile_size=18)
            final_image = render_rows(final_window, tile_size=18)
            image = Image.blend(raw_image, final_image, blend)
            x = (FRAME_SIZE[0] - image.width) // 2
            frame.paste(image, (x, 162))
            draw.rounded_rectangle((x - 2, 160, x + image.width + 2, 160 + image.height + 2), radius=12, outline="#35647E", width=2)
            _pill(draw, (83, 494), "VAE RAW DECODE", "#AEDAE5", "#163B49")
            _pill(draw, (433, 494), "VAE-DERIVED TERRAIN + RESOLVER", GOLD, "#4A3300")
            draw.rounded_rectangle((83, 539, 1069, 567), radius=14, fill="#18354D")
            draw.rounded_rectangle((85, 541, 85 + int(980 * blend), 565), radius=12, fill=GOLD)
            draw.text((83, 591), f"{playback.name} · seed {playback.report.get('seed', 'recorded')} · distinct trained-model decode", font=_font(15), fill=MUTED)
            frames.append(frame)
    return frames


def _draw_actor(draw: ImageDraw.ImageDraw, x: int, y: int, tile_size: int) -> None:
    radius = max(7, tile_size // 3)
    draw.ellipse((x - radius, y - radius - 5, x + radius, y + radius - 5), fill="#72D2FF", outline="#173B69", width=2)
    draw.rectangle((x - radius + 2, y - 3, x + radius - 2, y + radius + 7), fill="#3169BA", outline="#173B69", width=2)
    draw.ellipse((x - 4, y - radius + 1, x, y - radius + 5), fill="#FFFFFF")


def _draw_turret_fire(draw: ImageDraw.ImageDraw, rows: tuple[str, ...], left: int, agent_x: int, phase: int, origin: tuple[int, int], tile_size: int) -> bool:
    ox, oy = origin
    active = False
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            if tile != "B" or not left <= x < left + WORLD_TILES_WIDE or abs(x - agent_x) > 11:
                continue
            active = True
            cannon_x = ox + (x - left) * tile_size + tile_size // 2
            cannon_y = oy + y * tile_size + tile_size // 2
            direction = 1 if agent_x >= x else -1
            end_x = cannon_x + direction * tile_size * 5
            draw.line((cannon_x, cannon_y, end_x, cannon_y), fill=(255, 123, 63, 155), width=5)
            projectile_x = cannon_x + direction * (tile_size + (phase % 5) * tile_size)
            draw.ellipse((projectile_x - 6, cannon_y - 6, projectile_x + 6, cannon_y + 6), fill="#FFF1A8", outline="#F96D42", width=2)
            draw.polygon([(cannon_x, cannon_y - 10), (cannon_x + direction * 16, cannon_y), (cannon_x, cannon_y + 10)], fill="#FFE18A")
    return active


def _action_label(action: str) -> str:
    return action.replace("_", " ").upper()


def _select_playback_indices(
    events: tuple[StepEvent, ...],
    maximum: int,
    path: tuple[tuple[int, int], ...] = (),
    rows: tuple[str, ...] | None = None,
) -> list[int]:
    """Keep meaningful actions and every final-pipe-to-goal movement state."""
    state_count = len(events) + 1
    if state_count <= maximum:
        return list(range(state_count))
    mandatory = {0, state_count - 1}
    for index, event in enumerate(events, start=1):
        if event.action.startswith("jump") or event.opened_perks or event.collected_goal:
            mandatory.add(index)
    tail: set[int] = set()
    if path and rows:
        tail_start = _final_walk_start(path, rows)
        if tail_start is not None:
            tail = set(range(tail_start, min(state_count, len(path))))
            mandatory.update(tail)
    mandatory = sorted(mandatory)
    if len(mandatory) >= maximum:
        if tail and len(tail) < maximum:
            remaining = [index for index in mandatory if index not in tail]
            slots = maximum - len(tail)
            selected = set(tail)
            if slots == 1:
                selected.add(remaining[0])
            elif slots > 1:
                selected.update(remaining[round(index * (len(remaining) - 1) / (slots - 1))] for index in range(slots))
            return sorted(selected)
        return [mandatory[round(index * (len(mandatory) - 1) / (maximum - 1))] for index in range(maximum)]
    selected = set(mandatory)
    for index in range(maximum):
        candidate = round(index * (state_count - 1) / (maximum - 1))
        if candidate in selected or len(selected) >= maximum:
            continue
        selected.add(candidate)
    # Rounding can produce duplicate evenly spaced candidates. Fill any spare
    # slots in chronological order, without ever dropping the final state or a
    # meaningful interaction selected above.
    for candidate in range(state_count):
        if len(selected) >= maximum:
            break
        selected.add(candidate)
    return sorted(selected)


def _final_walk_start(path: tuple[tuple[int, int], ...], rows: tuple[str, ...]) -> int | None:
    """Find where the final pipe clears, leaving only the end-orb walk."""
    last_pipe = max((x for row in rows for x, tile in enumerate(row) if tile == "<"), default=None)
    if last_pipe is None:
        return None
    return next((index for index, (x, _) in enumerate(path) if x >= last_pipe - 2), None)


def _playthrough_frames(playbacks: list[Playback], maximum: int, post_pipe_hold: int) -> list[Image.Image]:
    frames: list[Image.Image] = []
    world_width = WORLD_TILES_WIDE * WORLD_TILE_SIZE
    origin = ((FRAME_SIZE[0] - world_width) // 2, 128)
    for level_index, playback in enumerate(playbacks, start=1):
        result = playback.result
        selected = _select_playback_indices(result.events, maximum, result.path, playback.rows)
        final_walk_start = _final_walk_start(result.path, playback.rows)
        for phase, state_index in enumerate(selected):
            state_x, state_y = result.path[state_index]
            window_rows, left = _window(playback.rows, state_x)
            frame = _base_frame("05 / TEST", f"Map {level_index:02d}", "Route review: movement, jumps, turret fire, and the final walk to the orb remain visible.")
            draw = ImageDraw.Draw(frame, "RGBA")
            world = render_rows(window_rows, tile_size=WORLD_TILE_SIZE)
            frame.paste(world, origin)
            # Show the route completed to this instant.  It is calculated again
            # at render time, so the animation fails rather than claiming a pass
            # if a saved map has become invalid.
            route = [
                (origin[0] + (x - left) * WORLD_TILE_SIZE + WORLD_TILE_SIZE // 2, origin[1] + y * WORLD_TILE_SIZE + WORLD_TILE_SIZE // 2)
                for x, y in result.path[: state_index + 1]
                if left <= x < left + WORLD_TILES_WIDE
            ]
            if len(route) > 1:
                draw.line(route, fill=(69, 216, 229, 160), width=4)
            cannon_active = _draw_turret_fire(draw, playback.rows, left, state_x, phase, origin, WORLD_TILE_SIZE)
            actor_x = origin[0] + (state_x - left) * WORLD_TILE_SIZE + WORLD_TILE_SIZE // 2
            actor_y = origin[1] + state_y * WORLD_TILE_SIZE + WORLD_TILE_SIZE // 2
            _draw_actor(draw, actor_x, actor_y, WORLD_TILE_SIZE)
            draw.rounded_rectangle((origin[0] - 3, origin[1] - 3, origin[0] + world.width + 3, origin[1] + world.height + 3), radius=14, outline="#35647E", width=2)
            event = result.events[state_index - 1] if state_index else None
            _panel(draw, (48, 466, 1104, 556), PANEL_DARK)
            controls = [
                ("A* TEST AGENT", "#9DE6EC", "#113B47"),
                (f"STEP {state_index:03d} / {result.steps:03d}", "#C9D9FF", "#1D3767"),
                (f"ACTION {_action_label(event.action) if event else 'START'}", GOLD, "#4A3300"),
            ]
            if cannon_active:
                controls.append(("TURRET CANNON FIRING", ALERT, "#541D12"))
            elif event and event.opened_perks:
                controls.append((f"CRATE: +{event.opened_perks} SHIELD", SUCCESS, "#103D25"))
            _centered_pills(draw, 490, controls)
            rendered = frame.convert("RGB")
            # Holding each post-pipe state makes the final ground walk visible
            # instead of looking like a jump to the orb.
            hold = post_pipe_hold if final_walk_start is not None and state_index >= final_walk_start else 1
            frames.extend(rendered.copy() for _ in range(hold))
    return frames


def _final_frames(playbacks: list[Playback], checkpoint_epoch: int | None) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for tick in range(14):
        progress = (tick + 1) / 14
        frame = _base_frame("06 / RESULT", "Multiple VAE-derived maps passed", "The evidence includes both rejected raw candidates and independently re-evaluated passing routes.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (48, 138, 421, 554), PANEL_DARK)
        visible = max(1, math.floor(len(playbacks) * progress))
        draw.text((100, 185), "LEVELS PASSED", font=_font(17, True), fill=CYAN)
        draw.text((106, 229), f"{visible}/{len(playbacks)}", font=_font(82, True), fill=SUCCESS)
        draw.text((98, 333), "unique playable maps", font=_font(17), fill=INK)
        draw.text((98, 371), "All final orbs collected", font=_font(16, True), fill=GOLD)
        draw.text((98, 402), "Zero hazard contacts", font=_font(16, True), fill=SUCCESS)
        if checkpoint_epoch is not None:
            draw.text((98, 463), f"VAE checkpoint epoch {checkpoint_epoch}", font=_font(14), fill=MUTED)
        card_height, card_gap = 64, 5
        for index, playback in enumerate(playbacks):
            y = 138 + index * (card_height + card_gap)
            _panel(draw, (465, y, 1104, y + card_height))
            preview, _ = _window(playback.rows, playback.result.path[len(playback.result.path) // 2][0], width=28)
            _paste_preview(frame, preview, (483, y + 7, 770, y + 57), tile_size=9)
            draw.text((797, y + 10), playback.name.upper(), font=_font(15, True), fill=INK)
            draw.text((797, y + 34), f"✓ {playback.result.steps} actions", font=_font(13), fill=SUCCESS)
            draw.text((943, y + 34), f"{playback.result.hazard_contacts} hits", font=_font(13), fill=GOLD)
        draw.text((48, 579), "Training data → VAE → rejected raw candidates → resolved maps → physics-aware A* verification", font=_font(16, True), fill=INK)
        frames.append(frame)
    return frames


def _gif_frames(frames: Iterable[Image.Image]) -> list[Image.Image]:
    return [frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for frame in frames]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels-dir", type=Path, default=ROOT / "artifacts" / "playability" / "levels")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "processed_w32" / "metadata.json")
    parser.add_argument("--metrics", type=Path, default=ROOT / "artifacts" / "vae_w32" / "metrics.csv")
    parser.add_argument("--source-grid", type=Path, help="Optional source grid to show in the data scene")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "playability" / "simulation" / "map_creation_and_testing.gif")
    parser.add_argument("--fps", type=int, default=5, help="GIF playback rate; the slower default makes route review practical")
    parser.add_argument("--max-levels", type=int, default=6, help="Number of independently passed maps to feature")
    parser.add_argument("--rejected-candidates", type=int, default=3, help="Number of real raw VAE failures to show before passed maps")
    parser.add_argument("--frames-per-level", type=int, default=96, help="Maximum animated route frames per map")
    parser.add_argument("--post-pipe-hold", type=int, default=3, help="GIF beats to hold each final-pipe-to-goal state")
    parser.add_argument("--loop", action="store_true", help="Loop the output GIF continuously")
    args = parser.parse_args()
    if args.fps <= 0 or args.max_levels < 2 or args.rejected_candidates <= 0 or args.frames_per_level < 4 or args.post_pipe_hold <= 0:
        parser.error("fps, rejected-candidates, and post-pipe-hold must be positive; max-levels must be at least 2; frames-per-level must be at least 4")
    for path in (args.metadata, args.metrics):
        if not path.is_file():
            parser.error(f"Required input does not exist: {path}")
    if args.source_grid is not None and not args.source_grid.is_file():
        parser.error(f"Source grid does not exist: {args.source_grid}")

    stats = _metadata_stats(args.metadata)
    playbacks = _load_playbacks(args.levels_dir, args.max_levels)
    raw_rejections = _load_rejected_candidates(args.levels_dir, args.rejected_candidates)
    rejected = (raw_rejections[:1] + _stress_failure_candidates(playbacks[0]) + raw_rejections[1:])[: args.rejected_candidates]
    source = _source_rows(args.source_grid, playbacks[0], stats["window_width"])
    metrics = _training_metrics(args.metrics)
    if not metrics:
        raise ValueError(f"No rows found in training metrics: {args.metrics}")
    all_frames = (
        _data_frames(source, stats)
        + _training_frames(metrics, stats)
        + _rejection_frames(rejected)
        + _generation_frames(playbacks)
        + _playthrough_frames(playbacks, args.frames_per_level, args.post_pipe_hold)
        + _final_frames(playbacks, int(playbacks[0].report.get("checkpoint_epoch")) if playbacks[0].report.get("checkpoint_epoch") is not None else None)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # GIF delays are stored in centiseconds.  Choosing an explicit 10 ms value
    # prevents the encoder from silently shortening a nominal frame delay.
    duration = max(10, round(1000 / args.fps / 10) * 10)
    gif_frames = _gif_frames(all_frames)
    save_kwargs = {"save_all": True, "append_images": gif_frames[1:], "duration": duration, "disposal": 2, "optimize": False}
    if args.loop:
        save_kwargs["loop"] = 0
    gif_frames[0].save(args.output, **save_kwargs)
    with Image.open(args.output) as rendered:
        encoded_frame_count = rendered.n_frames
        encoded_duration_ms = 0
        for frame_index in range(encoded_frame_count):
            rendered.seek(frame_index)
            encoded_duration_ms += int(rendered.info.get("duration", duration))
    manifest = {
        "output": str(args.output),
        "format": "animated GIF",
        "requested_fps": args.fps,
        "frame_delay_ms": duration,
        "source_frame_count": len(gif_frames),
        "encoded_frame_count": encoded_frame_count,
        "duration_seconds": round(encoded_duration_ms / 1000, 2),
        "claims": {
            "model": "trained categorical VAE provides raw decoded terrain signal",
            "test_agent": "A* playability evaluator with simplified project physics",
            "pass_definition": "final orb reached and collected with zero hazard contacts",
            "candidate_gate": "raw VAE candidates and evaluator-checked stress variants are shown as rejected, not playable",
            "route_trace": "the selected trace preserves every movement state from the final pipe through final-orb collection",
        },
        "rejected_candidates": [
            {
                "name": candidate.name,
                "method": candidate.method,
                "focus_x": candidate.focus_x,
                "reason": candidate.reason,
                "missing_tiles": list(candidate.missing_tiles),
            }
            for candidate in rejected
        ],
        "levels": [
            {
                "name": playback.name,
                "seed": playback.report.get("seed"),
                "steps": playback.result.steps,
                "explored_states": playback.result.explored_states,
                "hazard_contacts": playback.result.hazard_contacts,
                "crates_opened": playback.result.crates_opened,
                "perks_used": playback.result.perks_used,
                "passed": playback.result.playable,
            }
            for playback in playbacks
        ],
    }
    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Rendered {encoded_frame_count} encoded frame(s) ({manifest['duration_seconds']}s) from {len(gif_frames)} source frames "
        f"for {len(playbacks)} passed map(s): "
        f"{args.output}\nManifest: {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
