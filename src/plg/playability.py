"""A compact grid-platform physics model and A* playability evaluator.

It intentionally models only the project tile language, not a commercial game
engine. The evaluator gives the project a repeatable definition of a pass: an
agent must survive hazards, reach the final orb, and collect it.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from typing import NamedTuple

from plg.standards import StandardReport, validate_standard_level


SOLID_TILES = frozenset("XS?Q<>[]B")
CRATE_TILES = frozenset("?Q")
TURRET_RANGE = 2


class Action(NamedTuple):
    name: str
    dx: int
    jump: bool


ACTIONS = (
    Action("wait", 0, False),
    Action("left", -1, False),
    Action("right", 1, False),
    Action("jump", 0, True),
    Action("jump_left", -1, True),
    Action("jump_right", 1, True),
)


@dataclass(frozen=True)
class AgentState:
    x: int
    y: int
    vy: int
    health: int
    perks: int
    opened_crates: int
    orb_collected: bool


@dataclass(frozen=True)
class StepEvent:
    action: str
    opened_perks: int = 0
    shield_used: int = 0
    damage: int = 0
    collected_goal: bool = False


@dataclass(frozen=True)
class PlayabilityResult:
    playable: bool
    reason: str
    standards: StandardReport
    steps: int
    explored_states: int
    final_health: int
    perks_used: int
    hazard_contacts: int
    crates_opened: int
    path: tuple[tuple[int, int], ...]
    actions: tuple[str, ...]
    events: tuple[StepEvent, ...]


class PlatformWorld:
    def __init__(self, rows: tuple[str, ...] | list[str], start_x: int = 1) -> None:
        self.rows = tuple(rows)
        self.height = len(rows)
        self.width = len(rows[0])
        self.start_x = min(max(0, start_x), self.width - 1)
        self.crates = {(x, y): index for index, (x, y) in enumerate((x, y) for y, row in enumerate(rows) for x, tile in enumerate(row) if tile in CRATE_TILES)}
        self.turrets = tuple((x, y) for y, row in enumerate(rows) for x, tile in enumerate(row) if tile == "B")
        self.goal = self._find_goal()

    def _find_goal(self) -> tuple[int, int] | None:
        orbs = [(x, y) for y, row in enumerate(self.rows) for x, tile in enumerate(row) if tile == "o"]
        return max(orbs, default=None)

    def tile(self, x: int, y: int) -> str:
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return "X"
        return self.rows[y][x]

    def solid(self, x: int, y: int) -> bool:
        return self.tile(x, y) in SOLID_TILES

    def spawn(self) -> AgentState:
        for x in range(self.start_x, min(self.start_x + 8, self.width)):
            for y in range(self.height - 2, -1, -1):
                if not self.solid(x, y) and self.solid(x, y + 1):
                    return AgentState(x, y, 0, health=2, perks=0, opened_crates=0, orb_collected=False)
        raise ValueError("could not find a grounded spawn cell")

    def _hazard_count(self, x: int, y: int) -> int:
        enemy = self.tile(x, y) == "E"
        # A turret occupies a solid tile. Its projectile lane covers a short
        # horizontal zone at ground level; a properly timed jump clears both
        # the body and its two-tile firing range.
        turret_lane = any(abs(x - tx) <= TURRET_RANGE and y >= ty - 2 for tx, ty in self.turrets)
        return int(enemy) + int(turret_lane)

    def transition(self, state: AgentState, action: Action) -> tuple[AgentState | None, StepEvent]:
        grounded = self.solid(state.x, state.y + 1)
        vy = -3 if action.jump and grounded else state.vy
        x = state.x + action.dx
        if self.solid(x, state.y):
            x = state.x
        y, opened, perks, opened_perks = state.y, state.opened_crates, state.perks, 0
        if vy:
            direction = -1 if vy < 0 else 1
            for _ in range(abs(vy)):
                next_y = y + direction
                if self.solid(x, next_y):
                    if direction < 0 and (x, next_y) in self.crates:
                        bit = 1 << self.crates[(x, next_y)]
                        if not opened & bit:
                            reward = 4 if self.tile(x, next_y) == "Q" else 1
                            opened |= bit
                            perks += reward
                            opened_perks += reward
                    vy = 0
                    break
                y = next_y
        if y >= self.height - 1:
            return None, StepEvent(action.name, opened_perks=opened_perks, damage=2)
        if not self.solid(x, y + 1):
            vy = min(vy + 1, 3)
        elif vy > 0:
            vy = 0

        danger = self._hazard_count(x, y)
        shield_used = min(perks, danger)
        perks -= shield_used
        damage = danger - shield_used
        health = state.health - damage
        if health <= 0:
            return None, StepEvent(action.name, opened_perks, shield_used, damage)
        collected_goal = self.goal == (x, y)
        return AgentState(x, y, vy, health, perks, opened, state.orb_collected or collected_goal), StepEvent(action.name, opened_perks, shield_used, damage, collected_goal)


def _state_key(state: AgentState) -> tuple[int, int, int, int, int, int, bool]:
    return (state.x, state.y, state.vy, state.health, state.perks, state.opened_crates, state.orb_collected)


def evaluate_playability(rows: tuple[str, ...] | list[str], start_x: int = 1, max_states: int = 120_000) -> PlayabilityResult:
    """Use A* to decide whether the final orb is reachable under project physics."""
    standards = validate_standard_level(rows)
    if not standards.passed:
        return PlayabilityResult(False, "level does not meet structural standards", standards, 0, 0, 0, 0, 0, 0, (), (), ())
    world = PlatformWorld(rows, start_x)
    if world.goal is None:
        return PlayabilityResult(False, "missing end orb", standards, 0, 0, 0, 0, 0, 0, (), (), ())
    start = world.spawn()
    # Search lexicographically: avoiding any enemy/turret contact matters more
    # than taking the shortest route.  This prevents the agent from treating a
    # shield or spare health as permission to run through a hazard.
    frontier: list[tuple[int, float, int, int, AgentState]] = []
    serial = count()
    heappush(frontier, (0, 0.0, 0, next(serial), start))
    came_from: dict[tuple[int, int, int, int, int, int, bool], tuple[AgentState, StepEvent]] = {}
    costs = {_state_key(start): (0, 0)}
    goal_state: AgentState | None = None
    explored = 0
    while frontier and explored < max_states:
        hazard_contacts, _, steps, _, state = heappop(frontier)
        if (hazard_contacts, steps) != costs.get(_state_key(state)):
            continue
        explored += 1
        if state.orb_collected:
            goal_state = state
            break
        for action in ACTIONS:
            next_state, event = world.transition(state, action)
            if next_state is None:
                continue
            key = _state_key(next_state)
            next_cost = (hazard_contacts + event.shield_used + event.damage, steps + 1)
            if next_cost >= costs.get(key, (float("inf"), float("inf"))):
                continue
            costs[key] = next_cost
            came_from[key] = (state, event)
            heuristic = max(0, world.goal[0] - next_state.x) / 2
            heappush(frontier, (next_cost[0], next_cost[1] + heuristic, next_cost[1], next(serial), next_state))
    if goal_state is None:
        return PlayabilityResult(False, "A* could not reach the end orb", standards, 0, explored, 0, 0, 0, 0, (), (), ())

    states, events = [goal_state], []
    cursor = goal_state
    while _state_key(cursor) != _state_key(start):
        parent, event = came_from[_state_key(cursor)]
        events.append(event)
        states.append(parent)
        cursor = parent
    states.reverse()
    events.reverse()
    contacts = sum(event.shield_used + event.damage for event in events)
    return PlayabilityResult(
        contacts == 0,
        "agent reached the end orb without taking a hazard hit" if contacts == 0 else "agent reached the end orb but contacted a hazard",
        standards,
        len(events),
        explored,
        goal_state.health,
        sum(event.shield_used for event in events),
        contacts,
        sum(event.opened_perks > 0 for event in events),
        tuple((state.x, state.y) for state in states),
        tuple(event.action for event in events),
        tuple(events),
    )
