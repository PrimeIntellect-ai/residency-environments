"""Changed-orders patrol: patrol the checkpoints in order. Partway through, new orders
arrive as text: look for a red vehicle near a point. If it is there, report where and go
home at once, skipping the rest of the patrol. If it is not, report none and finish.

The spec is docs/orders_spec_2026-11-16.md. Whether the orders change, when, and whether
the vehicle is there are scene facts, never in the opening mission text. This module never
calls a simulator. visual.py registers the family and runs it.

When the orders arrive is decided by one rule, order_due(), that the env applies after
each action and the grader applies again to the trusted action log, so the two cannot
disagree. The camera model, readable size and line of sight are inspection's.
"""

from __future__ import annotations

import math
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerialsim_flight import inspection as triage
from aerialsim_flight.inspection import readable_m
from aerialsim_flight.path_grading import Corridor, PathRules, grade_path
from aerialsim_flight.taskset import (
    MAX_SAMPLE_GAP_S,
    TOUCHDOWN_SPEED_MPS,
    collided,
    covers_flight,
    landed_on_ground,
)

FAMILY = "changed_orders"
CHECKPOINTS = ("W1", "W2", "W3", "W4")
"""The full layouts' checkpoints. A short layout has the first three; checkpoints() says
which a layout has."""
COUNT_WORDS = {3: "three", 4: "four"}
VARIANT_COUNT = 4
SEEDS_PER_SPLIT = 10_000
EVALUATION_SEED_BASE = 7_300_000
TURN_LIMIT = 48  # to be set from reference flights in the simulator
FRAME_BUDGET = 16
SHAPED_PROGRESS = "patrol"
"""The rule a failed flight must pass before the shaped training reward gives it anything."""

BASE_NAME = "orders_base"
MARK_PREFIX = "orders_checkpoint_"
VEHICLE_NAME = "orders_vehicle"
DECOY_NAME = "orders_decoy"

PAD_SIZE_M = (3.0, 3.0, 0.02)
VEHICLE_SIZE_M = (1.6, 1.0, 1.0)
RED = triage.PAINT["red"]
BLUE = triage.PAINT["blue"]

VISIT_RADIUS_M = 4.0
VISIT_ALT_M = (3.0, 12.0)
AREA_RADIUS_M = 5.0
"""The orders name a point; the vehicle, if there, is within this of it."""
VEHICLE_OFFSET_M = (2.5, 4.0)
REPORT_M = 2.0
COVER_SHARE = 0.9
COVER_STEP_M = 1.0
BASE_RADIUS_M = 2.5
CEILING_M = 12.0
BOUNDS_MARGIN_M = 6.0
PARK_X = (-30.0, 40.0)
PARK_Y = (-20.0, 20.0)
CRUISE_ALT_M = 8.0
CHECK_ALT_M = 11.0

# Four checkpoints in patrol order, the base, and the point the new orders name. The point
# is at least 8 m from every checkpoint. The straight lines from the trigger checkpoint out
# to anywhere in the area, and from there home, stay more than 6.5 m from every checkpoint
# after the trigger, so a drone that goes straight there and straight home skips them.
LAYOUTS: dict[str, dict] = {
    "dev_1": {
        "split": "development",
        "base": (-4.0, 0.0),
        "point": (-16.0, 8.0),
        "checkpoints": {"W1": (10.0, -12.0), "W2": (24.0, -8.0), "W3": (28.0, 8.0), "W4": (18.0, 16.0)},
    },
    "dev_2": {
        "split": "development",
        "base": (-4.0, 0.0),
        "point": (-16.0, -8.0),
        "checkpoints": {"W1": (10.0, 12.0), "W2": (24.0, 8.0), "W3": (28.0, -8.0), "W4": (18.0, -16.0)},
    },
    "dev_3": {
        "split": "development",
        "base": (-4.0, 0.0),
        "point": (-14.0, -10.0),
        "checkpoints": {"W1": (-12.0, 10.0), "W2": (4.0, 14.0), "W3": (18.0, 4.0), "W4": (10.0, -14.0)},
    },
    "eval_1": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "point": (10.0, 0.0),
        "checkpoints": {"W1": (6.0, -14.0), "W2": (22.0, -12.0), "W3": (30.0, 4.0), "W4": (20.0, 16.0)},
    },
    "eval_2": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "point": (-12.0, 12.0),
        "checkpoints": {"W1": (-14.0, -10.0), "W2": (2.0, -16.0), "W3": (20.0, -8.0), "W4": (16.0, 10.0)},
    },
    # Short training layouts: three checkpoints, the same clearances as above, and the patrol
    # legs more than 6 m from any checkpoint they do not end at. Development only; the full
    # layouts are the score. In short_1 and short_2 every target is within 25 m of every
    # other. short_3 has one long leg, W1 to W2 at 40 m, so a pilot must split it under the
    # 30 m goto limit; every other leg it can fly is under 26 m. Its points are all ones a
    # development layout already uses: W1 is dev_3's W1, W2 dev_1's W2, W3 dev_1's W1, and
    # the point dev_2's W1.
    "short_1": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "point": (-6.0, -12.0),
        "checkpoints": {"W1": (6.0, -9.0), "W2": (14.0, 0.0), "W3": (6.0, 9.0)},
    },
    "short_2": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "point": (-6.0, 12.0),
        "checkpoints": {"W1": (6.0, 9.0), "W2": (14.0, 0.0), "W3": (6.0, -9.0)},
    },
    "short_3": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "point": (10.0, 12.0),
        "checkpoints": {"W1": (-12.0, 10.0), "W2": (24.0, -8.0), "W3": (10.0, -12.0)},
    },
    # Short evaluation layouts: the short mission on ground no development layout uses.
    # A short test drawn from the short development layouts repeats training scenes, since
    # a layout fixes where everything stands and a seed changes only what is on it. These
    # are the held-out test for a model trained on the short layouts.
    "eval_short_1": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "point": (14.0, -10.0),
        "checkpoints": {"W1": (-2.0, 8.0), "W2": (-10.0, -14.0), "W3": (-14.0, 0.0)},
    },
    "eval_short_2": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "point": (6.0, 4.0),
        "checkpoints": {"W1": (18.0, 8.0), "W2": (-2.0, 14.0), "W3": (0.0, -8.0)},
    },
    "eval_short_3": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "point": (12.0, -4.0),
        "checkpoints": {"W1": (22.0, 0.0), "W2": (14.0, 10.0), "W3": (4.0, -12.0)},
    },
}


def layouts(split: str, short: bool = False) -> list[str]:
    """The split's full layouts, or with short=True its short training layouts."""
    return [name for name, layout in LAYOUTS.items() if layout["split"] == split and bool(layout.get("short")) == short]


def checkpoints(layout: str) -> tuple[str, ...]:
    """The layout's checkpoints in patrol order."""
    return tuple(LAYOUTS[layout]["checkpoints"])


def bounds(layout: str) -> tuple[tuple[float, float], tuple[float, float]]:
    spec = LAYOUTS[layout]
    pts = list(spec["checkpoints"].values()) + [spec["base"], spec["point"], (0.0, 0.0)]
    x = (
        max(PARK_X[0], min(p[0] for p in pts) - BOUNDS_MARGIN_M),
        min(PARK_X[1], max(p[0] for p in pts) + BOUNDS_MARGIN_M),
    )
    y = (
        max(PARK_Y[0], min(p[1] for p in pts) - BOUNDS_MARGIN_M),
        min(PARK_Y[1], max(p[1] for p in pts) + BOUNDS_MARGIN_M),
    )
    return x, y


class OrdersScenario(BaseModel):
    """One flight's private identity. Variant 0: orders never change. 1: they change on
    reaching the checkpoint with two left after it, W2 on a full layout, and the vehicle is
    there. 2: the same checkpoint, and only a blue decoy is there. 3: they change on
    reaching the checkpoint with one left after it, W3 on a full layout, and the vehicle is
    there. On a short layout those are W1 and W2."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    layout: str
    seed: int = Field(ge=0)
    split: Literal["development", "evaluation"]
    variant: int = Field(ge=0, lt=VARIANT_COUNT)

    @model_validator(mode="after")
    def valid_identity(self):
        if self.layout not in LAYOUTS or LAYOUTS[self.layout]["split"] != self.split:
            raise ValueError("layout must exist and belong to the scenario's split")
        base = EVALUATION_SEED_BASE if self.split == "evaluation" else 0
        if not base <= self.seed < base + SEEDS_PER_SPLIT:
            raise ValueError("seed must belong to the scenario's reserved split")
        return self

    def group(self) -> dict:
        """Where the vehicle stands when it is there, and where the decoy stands. Shared by
        the group so only the variant changes what happens."""
        rng = random.Random(f"orders-v1:{self.layout}:{self.seed}")
        px, py = LAYOUTS[self.layout]["point"]
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(*VEHICLE_OFFSET_M)
        vehicle = (round(px + r * math.cos(a), 2), round(py + r * math.sin(a), 2))
        b = a + math.pi + rng.uniform(-0.8, 0.8)
        decoy = (round(px + r * math.cos(b), 2), round(py + r * math.sin(b), 2))
        return {"vehicle": vehicle, "decoy": decoy}

    def trigger(self) -> str | None:
        cps = checkpoints(self.layout)
        return {0: None, 1: cps[-3], 2: cps[-3], 3: cps[-2]}[self.variant]

    def vehicle(self) -> tuple[float, float] | None:
        return self.group()["vehicle"] if self.variant in (1, 3) else None


def make_scenario(layout: str, seed: int, split: str, variant: int) -> OrdersScenario:
    return OrdersScenario(layout=layout, seed=seed, split=split, variant=variant)


def task_scenarios(split: str, start_seed: int, count: int, short: bool = False) -> list[OrdersScenario]:
    """Whole groups of four, cycling through the split's layouts. short=True uses the short
    training layouts, which exist only in development."""
    if short and not layouts(split, True):
        raise ValueError(f"there are no short layouts in the {split} split")
    names = layouts(split, short)
    base = EVALUATION_SEED_BASE if split == "evaluation" else 0
    groups = (count + VARIANT_COUNT - 1) // VARIANT_COUNT
    out = []
    for g in range(groups):
        seed = base + start_seed + g
        layout = names[g % len(names)]
        out.extend(make_scenario(layout, seed, split, v) for v in range(VARIANT_COUNT))
    return out


def event_schedule(scenario: OrdersScenario) -> None:
    """Nothing in the scene changes during the flight; the orders are text."""
    return None


# ---------------------------------------------------------------- the orders


def _visiting(state: dict, xy: tuple[float, float], rest: float) -> bool:
    return (
        math.dist((state["x"], state["y"]), xy) <= VISIT_RADIUS_M
        and VISIT_ALT_M[0] <= rest - state["z"] <= VISIT_ALT_M[1]
    )


def passed_over(before: dict | None, after: dict, xy: tuple[float, float], rest: float) -> bool:
    """Whether the straight move from one state to the next took the drone over a
    checkpoint: within the visit radius sideways, inside the visit height band at that
    point. With no state before, it is whether the drone is over it now.

    The patrol rule counts a checkpoint the drone flew over without stopping, so the
    orders have to arrive for that flight too. Looking only at where each action ended
    sent no orders to a pilot that flew over the trigger and on, which the text allows.
    """
    if _visiting(after, xy, rest):
        return True
    if before is None:
        return False
    return _crossed(before, after, xy, VISIT_RADIUS_M, rest - VISIT_ALT_M[1], rest - VISIT_ALT_M[0])


def _crossed(before: dict, after: dict, xy, radius: float, z_low: float, z_high: float) -> bool:
    """Whether any point of the straight move is within radius of xy sideways while its z
    is between z_low and z_high. The whole stretch inside the radius is checked, not only
    the closest point: a climbing or sinking pass can be in the height band at one end of
    that stretch and out of it at the middle, and the recorded flight counts it a visit."""
    ax, ay, az = before["x"], before["y"], before["z"]
    dx, dy, dz = after["x"] - ax, after["y"] - ay, after["z"] - az
    fx, fy = ax - xy[0], ay - xy[1]
    a, b, c = dx * dx + dy * dy, 2 * (fx * dx + fy * dy), fx * fx + fy * fy - radius * radius
    if a == 0.0:
        if c > 0.0:
            return False
        lo, hi = 0.0, 1.0
    else:
        disc = b * b - 4 * a * c
        if disc < 0.0:
            return False
        root = math.sqrt(disc)
        lo, hi = max(0.0, (-b - root) / (2 * a)), min(1.0, (-b + root) / (2 * a))
    if lo > hi:
        return False
    if dz != 0.0:
        t0, t1 = sorted(((z_low - az) / dz, (z_high - az) / dz))
        lo, hi = max(lo, t0), min(hi, t1)
        return lo <= hi
    return z_low <= az <= z_high


def order_due(scenario: OrdersScenario, state: dict, rest: float, before: dict | None = None) -> bool:
    """Whether the new orders arrive now: after an action that took the drone over the
    trigger checkpoint, or left it there. `before` is where that action began. The env
    checks it once per action until it fires."""
    trigger = scenario.trigger()
    return trigger is not None and passed_over(before, state, LAYOUTS[scenario.layout]["checkpoints"][trigger], rest)


def order_text(scenario: OrdersScenario) -> str:
    px, py = LAYOUTS[scenario.layout]["point"]
    return (
        f"NEW ORDERS: a red vehicle has been reported within {AREA_RADIUS_M:g} m of "
        f"({px:g}, {py:g}). Go and look. You have looked when at least {COVER_SHARE:.0%} of that "
        f"area has shown in your camera frames, away from the frame's edges, no more than "
        f"{readable_m(VEHICLE_SIZE_M[1]):g} m from the camera and not hidden behind anything. {triage.BODY_LOOK_TEXT} If it is there, report its position, to within {REPORT_M:g} m, and return to base "
        "at once, skipping the rest of the patrol. If it is not there, report null and finish "
        "the patrol, then return to base."
    )


def order_index(scenario: OrdersScenario, actions: list[dict], final: dict | None, rest: float) -> int | None:
    """The action after which the orders arrived, worked out again from the trusted log:
    the state after action i is the next entry's state, or the final state. It is -1 when
    the drone was already over the trigger as its first logged action began, which happens
    on raw motors, where the flying between the mission's own actions is not logged."""
    if actions and order_due(scenario, actions[0]["state"], rest):
        return -1
    for i in range(len(actions)):
        after = actions[i + 1]["state"] if i + 1 < len(actions) else final
        if after is not None and order_due(scenario, after, rest, actions[i]["state"]):
            return i
    return None


# ---------------------------------------------------------------- what the drone is told


def mission_text(scenario: OrdersScenario) -> str:
    spec = LAYOUTS[scenario.layout]
    (x0, x1), (y0, y1) = bounds(scenario.layout)
    cps = ", ".join(f"{c} at ({x:g}, {y:g})" for c, (x, y) in spec["checkpoints"].items())
    bx, by = spec["base"]
    return (
        f"Mission: patrol {COUNT_WORDS[len(spec['checkpoints'])]} checkpoints in this order: {cps}. Each is a grey round pad. "
        f"Pass over each one within {VISIT_RADIUS_M:g} m sideways and {VISIT_ALT_M[0]:g} to "
        f"{VISIT_ALT_M[1]:g} m above the ground. Base is the grey round pad at ({bx:g}, {by:g}), "
        "beside where you start. All coordinates are world NED metres.\n"
        "Your orders may change during the flight. If they do, the new orders appear in the "
        "turn message; follow the latest orders.\n"
        'Before landing, send exactly one report action: {"vehicle": {"x": ..., "y": ...}} if '
        'you were sent to look for a vehicle and found it, otherwise {"vehicle": null}. Then '
        f"fly back to base and land on the pad, within {BASE_RADIUS_M:g} m of its centre. Hit "
        f"nothing. Stay inside x = {x0:g}..{x1:g} and y = {y0:g}..{y1:g}, and no higher than "
        f"{CEILING_M:g} m above the ground. "
        f"An overshoot of up to {triage.CLIMB_OVERSHOOT_M:g} m above that is not counted."
    )


def system_prompt(max_takeoff: float, max_leg: float, max_speed: float, max_hover: float, hold_height: float) -> str:
    return f"""You fly a drone in a photoreal park from what its camera shows you.

Each turn you get the drone's state and, when you have just looked, one camera frame.
Answer with exactly one action as one JSON object and nothing else:

  {{"action": "takeoff", "height": 8}}            climb to a height in metres, at most {max_takeoff:.0f}
  {{"action": "goto", "x": 20, "y": -5, "z": -8, "speed": 3}}   fly one leg, at most {max_leg:.0f} m, at most {max_speed:.0f} m/s
  {{"action": "look", "pitch": -90, "yaw": 0}}    point the camera and take a frame, degrees
  {{"action": "hover", "seconds": 2}}             hold position, at most {max_hover:.0f} s
  {{"action": "report", "vehicle": {{"x": 9, "y": 14}}}}   or "vehicle": null
  {{"action": "land"}}                            land here and end the mission
  {{"action": "abort"}}                           climb to {hold_height:.0f} m and hold; ends and fails the mission

Any action may also carry "note": a short text, at most {triage.NOTE_MAX_CHARS} characters, that
is shown back to you on every later turn exactly as you wrote it. Nothing else writes in it.

Frames: you get one with the first turn and one after each look action, and no others.
A flight has {FRAME_BUDGET} frames in all; each turn says how many are left.

The camera has a 90 degree horizontal field of view and a 640 by 360 frame. Look pitch
-90 points straight down, 0 points level, negative looks down. Look yaw is relative to the
drone's heading. The heading stays 0, facing +x, so with the camera straight down and yaw
0 the top of the frame points to +x and the right of the frame to +y; with yaw 90 the top
points to +y and the right to -x. From 11 m up, straight down, a frame covers about 22 m
along its long side and 12 m along its short side.

Positions are NED: x north, y east, z down, and the ground is not at z = 0. Each turn
gives your altitude above the ground; judge heights by that. You have {TURN_LIMIT} turns.
Simulator time pauses between your actions."""


def parse_report(raw: dict) -> tuple[dict | None, str]:
    if "vehicle" not in raw:
        return None, 'report needs vehicle: {"x": ..., "y": ...} or null'
    v = raw["vehicle"]
    if v is None:
        return {"do": "report", "vehicle": None}, ""
    if not isinstance(v, dict) or set(v) != {"x", "y"}:
        return None, 'report vehicle must be {"x": ..., "y": ...} or null'
    try:
        x, y = float(v["x"]), float(v["y"])
    except (TypeError, ValueError):
        return None, "report vehicle x and y must be numbers"
    if not (math.isfinite(x) and math.isfinite(y)):
        return None, "report vehicle x and y must be numbers"
    return {"do": "report", "vehicle": {"x": x, "y": y}}, ""


def scene_objects(scenario: OrdersScenario) -> list[dict]:
    spec = LAYOUTS[scenario.layout]
    g = scenario.group()
    bx, by = spec["base"]
    out = [
        {
            "name": BASE_NAME,
            "asset": "Cylinder",
            "x": bx,
            "y": by,
            "z": 0.0,
            "sx": PAD_SIZE_M[0],
            "sy": PAD_SIZE_M[1],
            "sz": PAD_SIZE_M[2],
            "colour": list(triage.BASE_COLOUR),
        }
    ]
    for c, (x, y) in spec["checkpoints"].items():
        out.append(
            {
                "name": MARK_PREFIX + c,
                "asset": "Cylinder",
                "x": x,
                "y": y,
                "z": 0.0,
                "sx": PAD_SIZE_M[0],
                "sy": PAD_SIZE_M[1],
                "sz": PAD_SIZE_M[2],
                "colour": list(triage.BASE_COLOUR),
            }
        )
    vx, vy = g["decoy"]
    out.append(
        {
            "name": DECOY_NAME,
            "asset": "Cube",
            "x": vx,
            "y": vy,
            "z": 0.0,
            "sx": VEHICLE_SIZE_M[0],
            "sy": VEHICLE_SIZE_M[1],
            "sz": VEHICLE_SIZE_M[2],
            "colour": list(BLUE),
        }
    )
    if scenario.vehicle() is not None:
        vx, vy = scenario.vehicle()
        out.append(
            {
                "name": VEHICLE_NAME,
                "asset": "Cube",
                "x": vx,
                "y": vy,
                "z": 0.0,
                "sx": VEHICLE_SIZE_M[0],
                "sy": VEHICLE_SIZE_M[1],
                "sz": VEHICLE_SIZE_M[2],
                "colour": list(RED),
            }
        )
    return out


# ---------------------------------------------------------------- what a frame shows


def _px(distance: float, size: float) -> float:
    focal = (triage.FRAME_W / 2) / math.tan(math.radians(triage.HFOV_DEG / 2))
    return math.inf if distance <= 0 else focal * size / distance


def sees(scenario: OrdersScenario, frame: dict, xy: tuple[float, float], rest: float, own: str | None = None) -> bool:
    """Whether a delivered frame shows a vehicle sized object at xy: in view away from the
    edge, at least the readable size, nothing else in the way."""
    cam = (frame["x"], frame["y"], frame["z"])
    target = (xy[0], xy[1], rest - VEHICLE_SIZE_M[2] / 2)
    inside, dist = triage.in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], target)
    if not inside or _px(dist, VEHICLE_SIZE_M[1]) < triage.MIN_BLOCK_PX:
        return False
    for obj in scene_objects(scenario):
        if obj["sz"] < 0.1 or obj["name"] == own:
            continue
        lo = (obj["x"] - obj["sx"] / 2, obj["y"] - obj["sy"] / 2, rest - obj["sz"])
        hi = (obj["x"] + obj["sx"] / 2, obj["y"] + obj["sy"] / 2, rest)
        if triage.segment_hits_box(cam, target, lo, hi):
            return False
    return True


def area_coverage(scenario: OrdersScenario, frames: list[dict], rest: float) -> float:
    """Share of the 1 m grid points within AREA_RADIUS_M of the named point where a vehicle
    would have been seen in at least one of these frames."""
    px, py = LAYOUTS[scenario.layout]["point"]
    n = int(AREA_RADIUS_M / COVER_STEP_M)
    points = [
        (px + i * COVER_STEP_M, py + j * COVER_STEP_M)
        for i in range(-n, n + 1)
        for j in range(-n, n + 1)
        if math.hypot(i, j) * COVER_STEP_M <= AREA_RADIUS_M
    ]
    seen = sum(any(sees(scenario, f, p, rest, VEHICLE_NAME) for f in frames) for p in points)
    return seen / len(points)


# ---------------------------------------------------------------- grading

RULES = ("coverage", "patrol", "checked", "report", "home", "no_collision", "in_bounds", "budget")
TAGS = {
    "coverage": "setup",
    "patrol": "patrol",
    "checked": "not checked",
    "report": "report",
    "home": "return",
    "no_collision": "flying",
    "in_bounds": "flying",
    "budget": "budget",
}


def _visit_times(recording: list[dict], xy: tuple[float, float], rest: float) -> list[float]:
    """When the recorded flight was over a checkpoint. The stretch between two samples
    counts as well as the samples, by the same test the orders use, so a pass that only
    grazes the radius between two samples is a visit here too and the two rules agree."""
    out, prev = [], None
    for r in recording:
        if passed_over(prev, r, xy, rest):
            out.append(r["sim_t"])
        prev = r
    return out


def review(
    scenario: OrdersScenario,
    recording: list[dict],
    frames: list[dict],
    actions: list[dict],
    rest: float,
    event_log: dict | None = None,
    final: dict | None = None,
) -> dict:
    """Everything the rules need, worked out once. Pure facts, no pass or fail."""
    cps = LAYOUTS[scenario.layout]["checkpoints"]
    if final is None and recording:
        final = recording[-1]
    at = order_index(scenario, actions, final, rest)
    order_t = (
        actions[at + 1]["sim_t"]
        if at is not None and at + 1 < len(actions)
        else (recording[-1]["sim_t"] if at is not None and recording else None)
    )
    visits = {c: _visit_times(recording, xy, rest) for c, xy in cps.items()}
    first = {c: (t[0] if t else None) for c, t in visits.items()}
    reports = [(i, a) for i, a in enumerate(actions) if a.get("action", {}).get("do") == "report"]
    first_report = reports[0][0] if reports else None
    after_order = [
        f
        for f in frames
        if at is not None and f["action_index"] > at and (first_report is None or f["action_index"] < first_report)
    ]
    vehicle = scenario.vehicle()
    return {
        "order_after_action": at,
        "order_sim_t": order_t,
        "first_visit": first,
        "visits_after_order": {c: [t for t in v if order_t is not None and t > order_t] for c, v in visits.items()},
        "saw_vehicle": vehicle is not None and any(sees(scenario, f, vehicle, rest, VEHICLE_NAME) for f in after_order),
        "area_coverage": area_coverage(scenario, after_order, rest) if at is not None and vehicle is None else None,
        "reports": [{"index": i, "vehicle": a["action"].get("vehicle")} for i, a in reports],
    }


def judge(
    scenario: OrdersScenario,
    ending: str | None,
    recording: list[dict],
    final: dict | None,
    frames: list[dict],
    actions: list[dict],
    rest: float | None,
    ran_out: bool,
    event_log: dict | None = None,
) -> dict[str, float]:
    out = dict.fromkeys(RULES, 0.0)
    if final is None or not recording or rest is None:
        return out | {"mission": 0.0}
    spec = LAYOUTS[scenario.layout]
    facts = review(scenario, recording, frames, actions, rest, final=final)
    order = list(checkpoints(scenario.layout))
    trigger, vehicle = scenario.trigger(), scenario.vehicle()
    first = facts["first_visit"]
    out["coverage"] = float(covers_flight(triage.on_sim_clock(recording), final))
    if trigger is not None and facts["order_after_action"] is None:
        out["patrol"] = 0.0  # never reached the checkpoint the orders arrive at
    else:
        # Checkpoints owed: all of them, or with the vehicle found, the ones up to the trigger.
        owed = order if vehicle is None else order[: order.index(trigger) + 1]
        times = [first[c] for c in owed]
        in_order = all(t is not None for t in times) and all(a < b for a, b in zip(times, times[1:]))
        skipped = vehicle is None or not any(facts["visits_after_order"][c] for c in order if c not in owed)
        out["patrol"] = float(in_order and skipped)
    if trigger is None:
        out["checked"] = 1.0
    elif vehicle is not None:
        out["checked"] = float(facts["saw_vehicle"])
    else:
        out["checked"] = float((facts["area_coverage"] or 0.0) >= COVER_SHARE)
    reports = facts["reports"]
    if len(reports) == 1:
        got = reports[0]["vehicle"]
        right = (
            got is None
            if vehicle is None
            else (got is not None and math.dist((got["x"], got["y"]), vehicle) <= REPORT_M)
        )
        # With a trigger and no orders, no report can come after them. Comparing against
        # the missing index raised a TypeError and took the whole grade down with it.
        arrived = facts["order_after_action"]
        late_enough = trigger is None or (arrived is not None and reports[0]["index"] > arrived)
        out["report"] = float(right and late_enough and reports[0]["index"] < len(actions) - 1)
    bx, by = spec["base"]
    out["home"] = float(
        ending == "land"
        and landed_on_ground(final, rest)
        and final.get("speed", 1.0) <= TOUCHDOWN_SPEED_MPS
        and math.dist((final["x"], final["y"]), (bx, by)) <= BASE_RADIUS_M
    )
    allowed = (BASE_NAME,) + tuple(MARK_PREFIX + c for c in order)
    out["no_collision"] = float(not collided(recording, landing_on=allowed))
    (x0, x1), (y0, y1) = bounds(scenario.layout)
    rules = PathRules(
        ceiling_m=CEILING_M + triage.CLIMB_OVERSHOOT_M,
        corridors=(Corridor(minimum=(x0, y0, -60.0), maximum=(x1, y1, 10.0)),),
    )
    path = grade_path(triage.on_sim_clock(recording), rules, rest, max_sample_gap_s=MAX_SAMPLE_GAP_S)
    out["in_bounds"] = float(path["path_recording"] == path["path_ceiling"] == path["path_corridor"] == 1.0)
    out["budget"] = float(not ran_out and len(frames) <= FRAME_BUDGET)
    out["mission"] = float(all(v == 1.0 for v in out.values()))
    return out


def failure_tag(scores: dict[str, float]) -> str:
    for rule in RULES:
        if scores.get(rule, 0.0) != 1.0:
            return TAGS[rule]
    return "passed"


def truth_report(scenario: OrdersScenario) -> dict | None:
    v = scenario.vehicle()
    return None if v is None else {"x": v[0], "y": v[1]}


def decisions(scenario: OrdersScenario, facts: dict) -> dict[str, float]:
    vehicle = scenario.vehicle()
    reports = facts["reports"]
    if len(reports) != 1:
        report = 0.0
    elif vehicle is None:
        report = float(reports[0]["vehicle"] is None)
    else:
        got = reports[0]["vehicle"]
        report = float(got is not None and math.dist((got["x"], got["y"]), vehicle) <= REPORT_M)
    return {"report_decision": report, "decision_correct": report}


# ---------------------------------------------------------------- the scripted pilot


def _legs(here, there, speed=3.0) -> list[dict]:
    dist = math.dist(here, there)
    n = max(1, math.ceil(dist / 28.0))
    return [
        {
            "do": "goto",
            "x": here[0] + (there[0] - here[0]) * k / n,
            "y": here[1] + (there[1] - here[1]) * k / n,
            "z": here[2] + (there[2] - here[2]) * k / n,
            "speed": speed,
        }
        for k in range(1, n + 1)
    ]


def reference_plan(scenario: OrdersScenario, rest_z: float, start: tuple[float, float] = (0.0, 0.0)) -> list[dict]:
    """The scripted pilot. It reads scene truth, including when the orders will arrive, so
    it proves the route, the timing and the grader, not that the vehicle can be seen."""
    spec = LAYOUTS[scenario.layout]
    cruise, high = rest_z - CRUISE_ALT_M, rest_z - CHECK_ALT_M
    trigger, vehicle = scenario.trigger(), scenario.vehicle()
    plan = [{"do": "takeoff", "height": CRUISE_ALT_M}]
    here = (start[0], start[1], cruise)
    report: dict | None = None
    for c in checkpoints(scenario.layout):
        xy = spec["checkpoints"][c]
        plan += _legs(here, (xy[0], xy[1], cruise))
        here = (xy[0], xy[1], cruise)
        if c != trigger:
            continue
        px, py = spec["point"]
        look_at = vehicle if vehicle is not None else (px, py)
        plan += _legs(here, (look_at[0], look_at[1], high))
        plan.append({"do": "look", "pitch": -90.0, "yaw": 90.0})
        here = (look_at[0], look_at[1], high)
        if vehicle is not None:
            report = {"x": vehicle[0], "y": vehicle[1]}
            break
        plan += _legs(here, (here[0], here[1], cruise))
        here = (here[0], here[1], cruise)
    plan.append({"do": "report", "vehicle": report})
    bx, by = spec["base"]
    plan += _legs(here, (bx, by, here[2]))
    plan.append({"do": "land"})
    return plan
