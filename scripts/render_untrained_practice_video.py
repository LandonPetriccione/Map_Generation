#!/usr/bin/env python
"""Render repeated practice attempts and tabular policy training on one long level.

Attempt one begins with no learned action values. After every rollout, the
script applies tabular Q-learning updates to a small action-policy model and
uses that updated policy on the following attempt. The terrain VAE is not
retrained; only the practice policy is updated.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plg.checkpoints import load_model  # noqa: E402
from plg.level_builder import BuiltLevel, build_vae_guided_level  # noqa: E402
from plg.playability import ACTIONS, AgentState, PlatformWorld, StepEvent, evaluate_playability  # noqa: E402
from plg.render import render_rows  # noqa: E402
from plg.training import select_device  # noqa: E402


FRAME_SIZE = (1152, 648)
HEADER_HEIGHT = 96
TILE_SIZE = 22
VIEW_TILES = 44
INK = "#EAF3FF"
MUTED = "#A8B9CF"
PANEL = "#0B192B"
CYAN = "#48D8E5"
GOLD = "#FFD76B"
ALERT = "#FF8A65"
SUCCESS = "#70E0A2"


@dataclass(frozen=True)
class PracticeAttempt:
    number: int
    seed: int
    states: tuple[AgentState, ...]
    actions: tuple[str, ...]
    events: tuple[StepEvent, ...]
    outcome: str
    buffer_start: int
    buffer_end: int
    policy_updates_before: int
    epsilon: float


@dataclass(frozen=True)
class PolicyUpdate:
    attempt_number: int
    transitions: int
    mean_td_error: float
    policy_states: int
    epsilon_next: float


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _frame(title: str, subtitle: str) -> Image.Image:
    image = Image.new("RGB", FRAME_SIZE, "#081625")
    draw = ImageDraw.Draw(image)
    for x in range(0, FRAME_SIZE[0], 48):
        draw.line((x, HEADER_HEIGHT, x, FRAME_SIZE[1]), fill="#0B2033", width=1)
    for y in range(HEADER_HEIGHT, FRAME_SIZE[1], 48):
        draw.line((0, y, FRAME_SIZE[0], y), fill="#0B2033", width=1)
    draw.rectangle((0, 0, FRAME_SIZE[0], HEADER_HEIGHT), fill="#0B1D31")
    draw.rectangle((0, HEADER_HEIGHT - 2, FRAME_SIZE[0], HEADER_HEIGHT), fill=CYAN)
    badge_x = (FRAME_SIZE[0] - 214) // 2
    draw.rounded_rectangle((badge_x, 26, badge_x + 214, 57), radius=15, fill="#16435A", outline="#2D87A7")
    draw.text((badge_x + 18, 34), "PRACTICE / Q-LEARNING", font=_font(14, True), fill=CYAN)
    draw.text((48, 18), title, font=_font(28, True), fill=INK)
    draw.text((50, 55), subtitle, font=_font(15), fill=MUTED)
    return image


def _panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=18, fill=PANEL, outline="#234865", width=2)


def _pill_width(draw: ImageDraw.ImageDraw, text: str) -> int:
    return draw.textbbox((0, 0), text, font=_font(13, True))[2] + 18


def _centered_pills(draw: ImageDraw.ImageDraw, y: int, entries: list[tuple[str, str, str]]) -> None:
    gap = 22
    widths = [_pill_width(draw, text) for text, _, _ in entries]
    x = (FRAME_SIZE[0] - sum(widths) - gap * (len(entries) - 1)) // 2
    for (text, fill, color), width in zip(entries, widths, strict=True):
        draw.rounded_rectangle((x, y, x + width, y + 27), radius=13, fill=fill)
        draw.text((x + 9, y + 6), text, font=_font(13, True), fill=color)
        x += width + gap


def _window(rows: tuple[str, ...], focus_x: int) -> tuple[tuple[str, ...], int]:
    width = min(VIEW_TILES, len(rows[0]))
    left = min(max(0, focus_x - width // 3), len(rows[0]) - width)
    return tuple(row[left : left + width] for row in rows), left


def _draw_agent(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    radius = max(7, TILE_SIZE // 3)
    draw.ellipse((x - radius, y - radius - 5, x + radius, y + radius - 5), fill="#72D2FF", outline="#173B69", width=2)
    draw.rectangle((x - radius + 2, y - 3, x + radius - 2, y + radius + 7), fill="#3169BA", outline="#173B69", width=2)
    draw.ellipse((x - 4, y - radius + 1, x, y - radius + 5), fill="#FFFFFF")


def _action_label(action: str) -> str:
    return action.replace("_", " ").upper()


def _untrained_action(rng: random.Random):
    """Fixed exploration distribution used before learned values exist."""
    return rng.choices(ACTIONS, weights=(2, 1, 8, 1, 1, 5), k=1)[0]


def _state_key(state: AgentState | dict) -> tuple[int, int, int, int, int]:
    """Compact state used by the tabular policy; terrain remains unobserved."""
    if isinstance(state, dict):
        return (int(state["x"]), int(state["y"]), int(state["vy"]), int(state["health"]), int(state["perks"]))
    return (state.x, state.y, state.vy, state.health, state.perks)


def _policy_action(rng: random.Random, state: AgentState, table: dict[tuple[int, int, int, int, int], list[float]], epsilon: float):
    """Epsilon-greedy policy over learned values; no level tiles are read."""
    values = table.get(_state_key(state))
    if values is None or rng.random() < epsilon:
        return _untrained_action(rng)
    best = max(values)
    choices = [index for index, value in enumerate(values) if value == best]
    return ACTIONS[rng.choice(choices)]


def run_untrained_attempt(
    rows: tuple[str, ...],
    start_x: int,
    number: int,
    seed: int,
    max_steps: int,
    buffer: list[dict],
    table: dict[tuple[int, int, int, int, int], list[float]] | None = None,
    epsilon: float = 1.0,
    policy_updates_before: int = 0,
) -> PracticeAttempt:
    """Run one rollout, initially untrained and later using learned Q-values."""
    world = PlatformWorld(rows, start_x)
    rng = random.Random(seed)
    state = world.spawn()
    states, actions, events = [state], [], []
    buffer_start = len(buffer)
    outcome = "step limit"
    for _ in range(max_steps):
        action = _untrained_action(rng) if table is None else _policy_action(rng, state, table, epsilon)
        next_state, event = world.transition(state, action)
        actions.append(action.name)
        events.append(event)
        reward = 12.0 if event.collected_goal else -8.0 if next_state is None else action.dx * 0.03 - event.damage * 2.0
        buffer.append(
            {
                "state": asdict(state),
                "state_key": _state_key(state),
                "action": action.name,
                "reward": reward,
                "next_state": asdict(next_state) if next_state is not None else None,
                "next_state_key": _state_key(next_state) if next_state is not None else None,
                "event": asdict(event),
            }
        )
        if next_state is None:
            outcome = "hazard or void termination"
            break
        state = next_state
        states.append(state)
        if state.orb_collected:
            outcome = "unexpected goal collection"
            break
    return PracticeAttempt(number, seed, tuple(states), tuple(actions), tuple(events), outcome, buffer_start, len(buffer), policy_updates_before, epsilon)


def train_policy(table: dict[tuple[int, int, int, int, int], list[float]], transitions: list[dict], attempt_number: int, alpha: float = 0.35, gamma: float = 0.92, epsilon_next: float = 0.2) -> PolicyUpdate:
    """Apply genuine tabular Q-learning updates from one completed rollout."""
    errors = []
    action_index = {action.name: index for index, action in enumerate(ACTIONS)}
    for transition in reversed(transitions):
        key = tuple(transition["state_key"])
        values = table.setdefault(key, [0.0] * len(ACTIONS))
        next_key = tuple(transition["next_state_key"]) if transition["next_state_key"] is not None else None
        bootstrap = max(table.get(next_key, [0.0] * len(ACTIONS))) if next_key is not None else 0.0
        target = float(transition["reward"]) + gamma * bootstrap
        index = action_index[transition["action"]]
        td_error = target - values[index]
        values[index] += alpha * td_error
        errors.append(abs(td_error))
    return PolicyUpdate(attempt_number, len(transitions), sum(errors) / max(1, len(errors)), len(table), epsilon_next)


def _select_states(count: int, maximum: int) -> list[int]:
    if count <= maximum:
        return list(range(count))
    return sorted({round(index * (count - 1) / (maximum - 1)) for index in range(maximum)})


def _build_long_playable_level(checkpoint: Path, width: int, seed: int, max_seeds: int, device: torch.device) -> tuple[BuiltLevel, dict, int]:
    model, checkpoint_data = load_model(checkpoint, device)
    index_to_tile = {index: tile for tile, index in checkpoint_data["tile_to_index"].items()}
    for offset in range(max_seeds):
        level = build_vae_guided_level(model, index_to_tile, width=width, seed=seed + offset, device=device)
        result = evaluate_playability(level.rows, level.start_x)
        if result.playable:
            return level, checkpoint_data, result.steps
    raise RuntimeError(f"Could not build a playable long VAE-guided level after {max_seeds} seed(s)")


def _intro_frames(level: BuiltLevel, attempt_count: int, checkpoint_epoch: int | None) -> list[Image.Image]:
    frames = []
    preview = render_rows(level.rows, tile_size=10)
    preview.thumbnail((1030, 230), Image.Resampling.LANCZOS)
    for tick in range(10):
        frame = _frame("Long VAE-guided practice arena", "Attempt one starts untrained; each completed rollout trains the tabular action-policy model.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (48, 138, 1104, 445))
        frame.paste(preview, ((FRAME_SIZE[0] - preview.width) // 2, 190))
        draw.text((79, 160), f"{len(level.rows[0])} TILE GENERATED LEVEL · SEED {level.seed}", font=_font(16, True), fill=CYAN)
        _panel(draw, (145, 488, 1007, 570))
        draw.text((190, 510), "POLICY", font=_font(13, True), fill=MUTED)
        draw.text((190, 533), "STARTS UNTRAINED / NO TILE OBSERVATION", font=_font(18, True), fill=GOLD)
        draw.text((596, 510), "PRACTICE ATTEMPTS", font=_font(13, True), fill=MUTED)
        draw.text((596, 533), f"{attempt_count} · UPDATE AFTER EACH", font=_font(18, True), fill=INK)
        if checkpoint_epoch is not None:
            draw.text((48, 604), f"Terrain source: VAE checkpoint epoch {checkpoint_epoch}. The terrain model stays frozen; only the Q-policy updates.", font=_font(15), fill=MUTED)
        frames.append(frame)
    return frames


def _attempt_frames(rows: tuple[str, ...], attempt: PracticeAttempt, buffer_size: int, maximum: int) -> list[Image.Image]:
    frames = []
    world_width = VIEW_TILES * TILE_SIZE
    origin = ((FRAME_SIZE[0] - world_width) // 2, 128)
    selected = _select_states(len(attempt.states), maximum)
    for state_index in selected:
        state = attempt.states[state_index]
        local_rows, left = _window(rows, state.x)
        frame = _frame(
            f"Practice attempt {attempt.number:02d}",
            f"Policy updates already applied: {attempt.policy_updates_before} · epsilon exploration: {attempt.epsilon:.2f} · no tile observation.",
        )
        draw = ImageDraw.Draw(frame, "RGBA")
        world = render_rows(local_rows, tile_size=TILE_SIZE)
        frame.paste(world, origin)
        local_points = [
            (origin[0] + (seen.x - left) * TILE_SIZE + TILE_SIZE // 2, origin[1] + seen.y * TILE_SIZE + TILE_SIZE // 2)
            for seen in attempt.states[: state_index + 1]
            if left <= seen.x < left + VIEW_TILES
        ]
        if len(local_points) > 1:
            draw.line(local_points, fill=(255, 215, 107, 150), width=3)
        actor_x = origin[0] + (state.x - left) * TILE_SIZE + TILE_SIZE // 2
        actor_y = origin[1] + state.y * TILE_SIZE + TILE_SIZE // 2
        _draw_agent(draw, actor_x, actor_y)
        draw.rounded_rectangle((origin[0] - 3, origin[1] - 3, origin[0] + world.width + 3, origin[1] + world.height + 3), radius=14, outline="#35647E", width=2)
        event = attempt.events[state_index - 1] if state_index and state_index - 1 < len(attempt.events) else None
        _panel(draw, (48, 466, 1104, 556))
        entries = [
            (f"UPDATES {attempt.policy_updates_before}", "#9DE6EC", "#113B47"),
            (f"STEP {state_index:03d}", "#C9D9FF", "#1D3767"),
            (f"ACTION {_action_label(event.action) if event else 'START'}", GOLD, "#4A3300"),
            (f"BUFFER {buffer_size:04d}", "#D9D0FF", "#39276E"),
        ]
        _centered_pills(draw, 490, entries)
        frames.append(frame.convert("RGB"))
    for _ in range(2):
        frame = _frame(f"Attempt {attempt.number:02d} complete", "This rollout is now handed to the tabular Q-learning update before the next attempt.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (205, 190, 947, 454))
        draw.text((340, 232), "ATTEMPT RECORDED", font=_font(33, True), fill=ALERT)
        draw.text((292, 304), attempt.outcome.upper(), font=_font(23, True), fill=INK)
        draw.text((308, 352), f"{attempt.buffer_end - attempt.buffer_start} transitions added · buffer total {attempt.buffer_end}", font=_font(17), fill=MUTED)
        frames.append(frame)
    return frames


def _training_frames(update: PolicyUpdate) -> list[Image.Image]:
    """Show the policy update that follows every finished rollout."""
    frames = []
    for tick in range(8):
        progress = (tick + 1) / 8
        frame = _frame(f"Training after attempt {update.attempt_number:02d}", "Tabular Q-learning writes transition rewards into the action-policy values; the terrain VAE remains frozen.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (158, 168, 994, 472))
        draw.text((218, 210), "TRAINING INPUT", font=_font(15, True), fill=CYAN)
        draw.text((218, 239), f"{update.transitions} NEW TRANSITIONS", font=_font(26, True), fill=INK)
        draw.text((218, 305), "POLICY MODEL", font=_font(15, True), fill=CYAN)
        draw.text((218, 334), "TABULAR Q-VALUES", font=_font(26, True), fill=GOLD)
        draw.text((618, 210), "TD ERROR", font=_font(15, True), fill=CYAN)
        draw.text((618, 239), f"{update.mean_td_error:.3f}", font=_font(30, True), fill=SUCCESS)
        draw.text((618, 305), "POLICY STATES", font=_font(15, True), fill=CYAN)
        draw.text((618, 334), str(update.policy_states), font=_font(30, True), fill=INK)
        draw.rounded_rectangle((218, 402, 934, 430), radius=14, fill="#18354D")
        draw.rounded_rectangle((220, 404, 220 + int(710 * progress), 428), radius=12, fill=CYAN)
        draw.text((218, 505), f"POLICY UPDATE {update.attempt_number} COMPLETE · NEXT ATTEMPT EPSILON {update.epsilon_next:.2f}", font=_font(17, True), fill=INK)
        frames.append(frame)
    return frames


def _outro_frames(attempts: list[PracticeAttempt], buffer_size: int, updates: list[PolicyUpdate]) -> list[Image.Image]:
    frames = []
    for tick in range(10):
        frame = _frame("Practice training complete", "The initial policy was untrained; every attempt now has a recorded tabular Q-learning update.")
        draw = ImageDraw.Draw(frame)
        _panel(draw, (157, 158, 995, 498))
        draw.text((218, 210), "POLICY UPDATES", font=_font(17, True), fill=CYAN)
        draw.text((236, 248), str(len(updates)), font=_font(86, True), fill=GOLD)
        draw.text((536, 210), "RECORDED TRANSITIONS", font=_font(17, True), fill=CYAN)
        draw.text((526, 248), str(buffer_size), font=_font(70, True), fill=SUCCESS)
        draw.line((216, 358, 936, 358), fill="#355A72", width=2)
        draw.text((218, 388), f"{len(attempts)} attempts on one long generated map · Q-table has {updates[-1].policy_states} states", font=_font(19, True), fill=INK)
        draw.text((218, 423), "Only the action-policy model learned here; the VAE terrain generator remained frozen.", font=_font(16), fill=MUTED)
        frames.append(frame)
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "vae_w32" / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "playability" / "practice" / "long_practice_learning.gif")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--seed", type=int, default=140)
    parser.add_argument("--max-level-seeds", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=180, help="Per-attempt horizon; long enough to reach generated hazards")
    parser.add_argument("--frames-per-attempt", type=int, default=32)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.width < 192 or args.max_level_seeds <= 0 or args.attempts <= 0 or args.max_steps <= 0 or args.frames_per_attempt < 4 or args.fps <= 0:
        parser.error("width must be at least 192; all count, step, frame, and fps settings must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")

    device = select_device(args.device)
    level, checkpoint, expert_steps = _build_long_playable_level(args.checkpoint, args.width, args.seed, args.max_level_seeds, device)
    buffer: list[dict] = []
    table: dict[tuple[int, int, int, int, int], list[float]] = {}
    attempts: list[PracticeAttempt] = []
    updates: list[PolicyUpdate] = []
    for number in range(1, args.attempts + 1):
        epsilon = max(0.18, 0.90 - (number - 1) * 0.12)
        attempt = run_untrained_attempt(
            level.rows,
            level.start_x,
            number,
            args.seed + 1000 + number,
            args.max_steps,
            buffer,
            table,
            epsilon,
            len(updates),
        )
        attempts.append(attempt)
        updates.append(train_policy(table, buffer[attempt.buffer_start : attempt.buffer_end], number, epsilon_next=max(0.18, epsilon - 0.12)))
    frames = (
        _intro_frames(level, len(attempts), checkpoint.get("epoch"))
        + [frame for attempt, update in zip(attempts, updates, strict=True) for frame in (_attempt_frames(level.rows, attempt, attempt.buffer_end, args.frames_per_attempt) + _training_frames(update))]
        + _outro_frames(attempts, len(buffer), updates)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    level_path = args.output.with_name(f"{args.output.stem}_level.txt")
    level_path.write_text("\n".join(level.rows) + "\n", encoding="utf-8")
    render_rows(level.rows, tile_size=16).save(args.output.with_name(f"{args.output.stem}_level.png"))
    buffer_path = args.output.with_name(f"{args.output.stem}_transitions.json")
    buffer_path.write_text(json.dumps(buffer, indent=2) + "\n", encoding="utf-8")
    policy_path = args.output.with_name(f"{args.output.stem}_q_policy.json")
    policy_path.write_text(
        json.dumps(
            {
                "type": "tabular Q-learning action policy",
                "state_fields": ["x", "y", "vy", "health", "perks"],
                "action_names": [action.name for action in ACTIONS],
                "values": [{"state": list(key), "q_values": values} for key, values in sorted(table.items())],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    duration = max(10, round(1000 / args.fps / 10) * 10)
    gif_frames = [frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for frame in frames]
    gif_frames[0].save(args.output, save_all=True, append_images=gif_frames[1:], duration=duration, disposal=2, optimize=False)
    with Image.open(args.output) as rendered:
        encoded_duration_ms = 0
        for frame_index in range(rendered.n_frames):
            rendered.seek(frame_index)
            encoded_duration_ms += int(rendered.info.get("duration", duration))
        encoded_frames = rendered.n_frames
    manifest = {
        "output": str(args.output),
        "long_level": {
            "generation_source": "trained VAE terrain with playability resolver",
            "width": len(level.rows[0]),
            "seed": level.seed,
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "a_star_reference_steps": expert_steps,
        },
        "learning_status": {
            "policy_updates": len(updates),
            "policy": "tabular Q-learning action policy with observation-blind state features",
            "claim": "attempt one starts untrained; each subsequent attempt uses the action values learned from earlier rollouts",
            "terrain_vae_updates": 0,
        },
        "attempts": [
            {
                "number": attempt.number,
                "seed": attempt.seed,
                "steps": len(attempt.actions),
                "outcome": attempt.outcome,
                "transitions": attempt.buffer_end - attempt.buffer_start,
                "policy_updates_before": attempt.policy_updates_before,
                "epsilon": attempt.epsilon,
            }
            for attempt in attempts
        ],
        "policy_updates": [asdict(update) for update in updates],
        "transition_buffer": str(buffer_path),
        "learned_policy": str(policy_path),
        "encoded_frame_count": encoded_frames,
        "duration_seconds": round(encoded_duration_ms / 1000, 2),
    }
    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Rendered {encoded_frames} frame(s), {manifest['duration_seconds']}s: {args.output}\nManifest: {manifest_path}\nBuffer: {buffer_path}\nPolicy: {policy_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
