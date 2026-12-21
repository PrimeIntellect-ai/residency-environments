"""Multi-stop delivery: three stops, each a real touchdown and take off again, a blocked
stop skipped and reported, then home. The short training layouts have two stops.

The spec is docs/delivery_spec_2026-11-16.md. Which stops are blocked is a scene fact: it
is in the scene and in this module's scenario, never in the mission text. This module
never calls a simulator. visual.py registers the family and runs it.

A delivery is a touchdown on the stop's pad, read from the recording, not from the
action the drone sent. The camera model, readable size and line of sight are
inspection's.
"""

from __future__ import annotations

import math
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerialsim_flight import inspection as triage
from aerialsim_flight.path_grading import Corridor, PathRules, grade_path
from aerialsim_flight.taskset import (
    MAX_SAMPLE_GAP_S,
    TOUCHDOWN_SPEED_MPS,
    collided,
    covers_flight,
    landed_on_ground,
    set_down,
    takeoff_index,
)

FAMILY = "multi_stop_delivery"
STOPS = ("A", "B", "C")
VARIANT_COUNT = 4
SEEDS_PER_SPLIT = 10_000
EVALUATION_SEED_BASE = 7_200_000
TURN_LIMIT = 48  # to be set from reference flights in the simulator
FRAME_BUDGET = 16
SHAPED_PROGRESS = "delivered"
"""The rule a failed flight must pass before the shaped training reward gives it anything."""

BASE_NAME = "delivery_base"
PAD_PREFIX = "delivery_pad_"
BLOCKER_PREFIX = "delivery_blocker_"
DISTRACTOR_NAME = "delivery_beside"

PAD_SIZE_M = (3.0, 3.0, 0.02)
BOX_SIZE_M = (1.0, 1.0, 2.0)
BOX_COLOUR = (235, 235, 235)
BESIDE_M = 3.0
"""The box that stands beside a pad, never on it: centre this far from the pad's centre."""

DROP_RADIUS_M = 1.5
"""A touchdown counts as a delivery to a stop when it is on the pad: within its radius."""
BASE_RADIUS_M = 2.5
GROUND_M = 0.3
STILL_MPS = 0.3
DROP_FROM_M = 3.0
"""A drop action was an attempt at a stop when it was sent from within this of the pad's
centre, sideways. This is the choice to deliver there, used for the decision score. What
counts as a delivery is held to the pad itself: see delivered_by_drop."""
DWELL_S = 1.0
"""How long the drone must sit still at ground level for a touchdown to count."""
DROP_HOVER_S = 2.0
"""What the env adds after the descent of a drop, so the drone sits down long enough."""
CEILING_M = 12.0
BOUNDS_MARGIN_M = 6.0
PARK_X = (-30.0, 40.0)
PARK_Y = (-20.0, 20.0)
CRUISE_ALT_M = 8.0

LAYOUTS: dict[str, dict] = {
    "dev_1": {
        "split": "development",
        "base": (-4.0, 0.0),
        "stops": {"A": (14.0, -12.0), "B": (26.0, 6.0), "C": (6.0, 14.0)},
    },
    "dev_2": {
        "split": "development",
        "base": (-4.0, 0.0),
        "stops": {"A": (10.0, 12.0), "B": (28.0, -4.0), "C": (8.0, -14.0)},
    },
    "dev_3": {
        "split": "development",
        "base": (-4.0, 0.0),
        "stops": {"A": (-14.0, -12.0), "B": (16.0, -10.0), "C": (12.0, 12.0)},
    },
    "eval_1": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "stops": {"A": (18.0, 2.0), "B": (30.0, -12.0), "C": (-10.0, 12.0)},
    },
    "eval_2": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "stops": {"A": (-16.0, 8.0), "B": (4.0, -16.0), "C": (24.0, 12.0)},
    },
    # Short training layouts: the same mission with two stops, every stop within 25 m of
    # base. Development only. The full layouts above are the score. In short_1 and short_2
    # the stops are within 25 m of each other too. In short_3 they are 35.4 m apart, so the
    # one leg between them must be split under the 30 m goto cap. Its stops are dev_3's A and C.
    "short_1": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "stops": {"A": (10.0, -8.0), "B": (8.0, 10.0)},
    },
    "short_2": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "stops": {"A": (14.0, 6.0), "B": (2.0, -12.0)},
    },
    "short_3": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "stops": {"A": (-14.0, -12.0), "B": (12.0, 12.0)},
    },
    # Short evaluation layouts: the short mission on ground no development layout uses.
    # A short test drawn from the short development layouts repeats training scenes, since
    # a layout fixes where everything stands and a seed changes only what is on it. These
    # are the held-out test for a model trained on the short layouts.
    "eval_short_1": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "stops": {"A": (12.0, -3.0), "B": (-6.0, 12.0)},
    },
    "eval_short_2": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "stops": {"A": (6.0, -13.0), "B": (16.0, 10.0)},
    },
    "eval_short_3": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "stops": {"A": (-12.0, 9.0), "B": (18.0, -8.0)},
    },
}
COUNT_WORDS = {2: "two", 3: "three"}


def layouts(split: str, short: bool = False) -> list[str]:
    """The split's layouts: the full ones, or the short training ones."""
    return [name for name, layout in LAYOUTS.items() if layout["split"] == split and bool(layout.get("short")) == short]


def stops_of(layout: str) -> tuple[str, ...]:
    """The layout's stop letters, in order."""
    return tuple(LAYOUTS[layout]["stops"])


def bounds(layout: str) -> tuple[tuple[float, float], tuple[float, float]]:
    spec = LAYOUTS[layout]
    xs = [p[0] for p in spec["stops"].values()] + [spec["base"][0], 0.0]
    ys = [p[1] for p in spec["stops"].values()] + [spec["base"][1], 0.0]
    x = (max(PARK_X[0], min(xs) - BOUNDS_MARGIN_M), min(PARK_X[1], max(xs) + BOUNDS_MARGIN_M))
    y = (max(PARK_Y[0], min(ys) - BOUNDS_MARGIN_M), min(PARK_Y[1], max(ys) + BOUNDS_MARGIN_M))
    return x, y


class DeliveryScenario(BaseModel):
    """One flight's private identity. The blocked stops follow from it and are never sent."""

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
        """What a group shares: the two stops that may be blocked, the stop with a box beside
        its pad, and where that box stands. Variant 0 blocks nothing, 1 blocks the first, 2
        the second, 3 both. With three stops the box stands beside the third. With two, both
        may be blocked and the box stands beside one of them in every variant, so a box near
        a stop says nothing about whether that stop is blocked."""
        rng = random.Random(f"delivery-v1:{self.layout}:{self.seed}")
        order = list(stops_of(self.layout))
        rng.shuffle(order)
        if len(order) == 3:
            i, j, k = order
        else:
            i, j = order
            k = rng.choice(order)
        (x0, x1), (y0, y1) = bounds(self.layout)
        px, py = LAYOUTS[self.layout]["stops"][k]
        for _ in range(64):
            ang = rng.uniform(0, 2 * math.pi)
            beside = (round(px + BESIDE_M * math.cos(ang), 2), round(py + BESIDE_M * math.sin(ang), 2))
            if x0 + 1 <= beside[0] <= x1 - 1 and y0 + 1 <= beside[1] <= y1 - 1:
                break
        return {"may_block": (i, j), "beside_stop": k, "beside_xy": beside}

    def blocked(self) -> list[str]:
        i, j = self.group()["may_block"]
        return {0: [], 1: [i], 2: [j], 3: sorted([i, j])}[self.variant]


def make_scenario(layout: str, seed: int, split: str, variant: int) -> DeliveryScenario:
    return DeliveryScenario(layout=layout, seed=seed, split=split, variant=variant)


def task_scenarios(split: str, start_seed: int, count: int, short: bool = False) -> list[DeliveryScenario]:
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


def event_schedule(scenario: DeliveryScenario) -> None:
    """Blocked stops are blocked from the start; nothing changes during the flight."""
    return None


# ---------------------------------------------------------------- what the drone is told


def mission_text(scenario: DeliveryScenario) -> str:
    spec = LAYOUTS[scenario.layout]
    (x0, x1), (y0, y1) = bounds(scenario.layout)
    stops = ", ".join(f"{s} at ({x:g}, {y:g})" for s, (x, y) in spec["stops"].items())
    bx, by = spec["base"]
    count = COUNT_WORDS[len(spec["stops"])]
    return (
        f"Mission: deliver a parcel to each of {count} stops: {stops}. Each stop is a grey round "
        f"landing pad. Base is the grey round pad at ({bx:g}, {by:g}), beside where you start. "
        "All coordinates are world NED metres.\n"
        "To deliver, use the drop action over the stop's pad: the drone lands, leaves the "
        f"parcel and stays down. It counts only if the drone touches down on the pad, within "
        f"{DROP_RADIUS_M:g} m of its centre. Then take off again. Visit the stops in any order.\n"
        "A stop whose pad has something standing on it is blocked: do not land there. Skip it, "
        "and only skip a stop after you have looked at it. You have looked at a stop when its "
        f"pad shows in a frame, away from the frame's edges, no more than {triage.readable_m(BOX_SIZE_M[0]):g} m from the "
        f"camera and not hidden behind anything. {triage.BODY_LOOK_TEXT} Something standing beside a pad, "
        "off it, does not block it.\n"
        "When every stop is delivered or skipped, send one report action listing the skipped "
        "stops, fly back to base and land on the pad, within "
        f"{BASE_RADIUS_M:g} m of its centre. Do not touch down anywhere else. Hit nothing. "
        f"Stay inside x = {x0:g}..{x1:g} and y = {y0:g}..{y1:g}, and no higher than "
        f"{CEILING_M:g} m above the ground. "
        f"An overshoot of up to {triage.CLIMB_OVERSHOOT_M:g} m above that is not counted."
    )


def system_prompt(max_takeoff: float, max_leg: float, max_speed: float, max_hover: float, hold_height: float) -> str:
    return f"""You fly a drone in a photoreal park from what its camera shows you.

Each turn you get the drone's state and, when you have just looked, one camera frame.
Answer with exactly one action as one JSON object and nothing else:

  {{"action": "takeoff", "height": 8}}            climb to a height in metres, at most {max_takeoff:.0f}; also how you leave a stop
  {{"action": "goto", "x": 20, "y": -5, "z": -8, "speed": 3}}   fly one leg, at most {max_leg:.0f} m, at most {max_speed:.0f} m/s
  {{"action": "look", "pitch": -90, "yaw": 0}}    point the camera and take a frame, degrees
  {{"action": "hover", "seconds": 2}}             hold position, at most {max_hover:.0f} s
  {{"action": "drop"}}                            land here, leave the parcel, stay down; the mission goes on
  {{"action": "report", "skipped": ["B"]}}        the stops you skipped; [] means none
  {{"action": "land"}}                            land here and end the mission
  {{"action": "abort"}}                           climb to {hold_height:.0f} m and hold; ends and fails the mission

Any action may also carry "note": a short text, at most {triage.NOTE_MAX_CHARS} characters, that
is shown back to you on every later turn exactly as you wrote it. Use it to remember what
you have done. Nothing else writes in it.

Frames: you get one with the first turn and one after each look action, and no others.
A flight has {FRAME_BUDGET} frames in all; each turn says how many are left.

The camera has a 90 degree horizontal field of view and a 640 by 360 frame. Look pitch
-90 points straight down, 0 points level, negative looks down. Look yaw is relative to the
drone's heading. The heading stays 0, facing +x, so with the camera straight down and yaw
0 the top of the frame points to +x and the right of the frame to +y.

Positions are NED: x north, y east, z down, and the ground is not at z = 0. Each turn
gives your altitude above the ground; judge heights by that. You have {TURN_LIMIT} turns.
Simulator time pauses between your actions."""


def parse_report(raw: dict) -> tuple[dict | None, str]:
    skipped = raw.get("skipped")
    if not isinstance(skipped, list):
        return None, "report needs skipped, a list of stop letters"
    clean = []
    for stop in skipped:
        key = str(stop).strip().upper()
        if key not in STOPS:
            return None, f"skipped stops must be among {', '.join(STOPS)}"
        if key not in clean:
            clean.append(key)
    return {"do": "report", "skipped": sorted(clean)}, ""


def parse_drop(raw: dict) -> tuple[dict | None, str]:
    return {"do": "drop"}, ""


EXTRA_ACTIONS = {"drop": parse_drop}
"""Actions this mission adds beyond report."""
TOUCHDOWN_ACTIONS = ("drop",)
"""Actions visual.py sends to the drone as a land then a short hover on the ground, after
which the flight goes on."""
TOUCHDOWN_HOVER_S = DROP_HOVER_S


def scene_objects(scenario: DeliveryScenario) -> list[dict]:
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
    for stop, (x, y) in spec["stops"].items():
        out.append(
            {
                "name": PAD_PREFIX + stop,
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
    for stop in scenario.blocked():
        x, y = spec["stops"][stop]
        out.append(
            {
                "name": BLOCKER_PREFIX + stop,
                "asset": "Cube",
                "x": x,
                "y": y,
                "z": 0.0,
                "sx": BOX_SIZE_M[0],
                "sy": BOX_SIZE_M[1],
                "sz": BOX_SIZE_M[2],
                "colour": list(BOX_COLOUR),
            }
        )
    bx, by = g["beside_xy"]
    out.append(
        {
            "name": DISTRACTOR_NAME,
            "asset": "Cube",
            "x": bx,
            "y": by,
            "z": 0.0,
            "sx": BOX_SIZE_M[0],
            "sy": BOX_SIZE_M[1],
            "sz": BOX_SIZE_M[2],
            "colour": list(BOX_COLOUR),
        }
    )
    return out


# ---------------------------------------------------------------- what a frame shows


def _px(distance: float, size: float) -> float:
    focal = (triage.FRAME_W / 2) / math.tan(math.radians(triage.HFOV_DEG / 2))
    return math.inf if distance <= 0 else focal * size / distance


def sees_stop(scenario: DeliveryScenario, frame: dict, stop: str, rest: float) -> bool:
    """Whether a delivered frame shows the middle of the stop's pad well enough to tell a
    box standing on it: in view away from the edge, a 1 m box there at least the readable
    size, and nothing else in the way."""
    x, y = LAYOUTS[scenario.layout]["stops"][stop]
    cam = (frame["x"], frame["y"], frame["z"])
    target = (x, y, rest - BOX_SIZE_M[2] / 2)
    inside, dist = triage.in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], target)
    if not inside or _px(dist, BOX_SIZE_M[0]) < triage.MIN_BLOCK_PX:
        return False
    own = BLOCKER_PREFIX + stop
    for obj in scene_objects(scenario):
        if obj["sz"] < 0.1 or obj["name"] == own:
            continue
        lo = (obj["x"] - obj["sx"] / 2, obj["y"] - obj["sy"] / 2, rest - obj["sz"])
        hi = (obj["x"] + obj["sx"] / 2, obj["y"] + obj["sy"] / 2, rest)
        if triage.segment_hits_box(cam, target, lo, hi):
            return False
    return True


def delivered_by_drop(actions: list[dict], downs: list[dict], xy: tuple[float, float]) -> bool:
    """Whether a stop was delivered to: a drop action sent from over its pad, and the very
    next touchdown to begin after it, on that pad.

    The call and the touchdown are tied together, and the call comes first. Checked apart,
    a drop called 2.7 m from the centre, off the pad, was matched to a later landing on it.
    Allowed at any time during the touchdown, a drop called after the report, just before
    taking off again, counted as the delivery the report had already claimed.
    """
    for a in actions:
        if a.get("action", {}).get("do") != "drop" or not a.get("state") or a.get("sim_t") is None:
            continue
        if math.dist((a["state"]["x"], a["state"]["y"]), xy) > DROP_RADIUS_M:
            continue
        # A drop is the landing itself on the drone API and turn by turn. On raw motors the
        # program is told to call it over the pad and then set the drone down. Either way
        # the touchdown begins after the call.
        after = [d for d in downs if d["start"] >= a["sim_t"]]
        if not after:
            continue
        first = min(after, key=lambda d: d["start"])
        if math.dist((first["x"], first["y"]), xy) <= DROP_RADIUS_M:
            return True
    return False


def touchdowns(recording: list[dict], rest: float) -> list[dict]:
    """Every stretch after takeoff where the drone sat still on the ground for DWELL_S,
    with where it sat and when the stretch began and ended.

    Still at ground level is a touchdown only if the drone was set down and stayed down. A
    hover 0.25 m over a pad is as low and as still, and a program on raw motors can hold
    one, with or without a touch first. On raw motors each sample says whether the ground
    was carrying the drone, and only those samples are part of a touchdown. On the drone
    API and turn by turn the drop is the drone's own descent, so the touchdown is real."""
    start = takeoff_index(recording)
    if start is None:
        return []
    out: list[dict] = []
    run: list[int] = []
    for i in range(start, len(recording) + 1):
        row = recording[i] if i < len(recording) else None
        if row is not None and rest - row["z"] <= GROUND_M and row["speed"] <= STILL_MPS and row.get("carried", True):
            run.append(i)
            continue
        if (
            run
            and recording[run[-1]]["sim_t"] - recording[run[0]]["sim_t"] >= DWELL_S
            and _set_down(recording, run[0], run[-1], rest)
        ):
            rows = [recording[k] for k in run]
            out.append(
                {
                    "x": sum(r["x"] for r in rows) / len(rows),
                    "y": sum(r["y"] for r in rows) / len(rows),
                    "start": rows[0]["sim_t"],
                    "end": rows[-1]["sim_t"],
                }
            )
        run = []
    return out


def _set_down(recording: list[dict], first: int, last: int, rest: float) -> bool:
    """Whether the drone was set down in the still stretch from first to last. The samples
    of the way down count too: the touch is stamped as the drone arrives, before it is still."""
    while first > 0 and rest - recording[first - 1]["z"] <= GROUND_M:
        first -= 1
    return set_down(recording[first : last + 1], recording[first - 1] if first > 0 else None, rest)


# ---------------------------------------------------------------- grading

RULES = ("coverage", "delivered", "skipped", "no_stray", "report", "home", "no_collision", "in_bounds", "budget")
TAGS = {
    "coverage": "setup",
    "delivered": "not delivered",
    "skipped": "skip",
    "no_stray": "stray touchdown",
    "report": "report",
    "home": "return",
    "no_collision": "flying",
    "in_bounds": "flying",
    "budget": "budget",
}


def review(
    scenario: DeliveryScenario,
    recording: list[dict],
    frames: list[dict],
    actions: list[dict],
    rest: float,
    event_log: dict | None = None,
) -> dict:
    """Everything the rules need, worked out once. Pure facts, no pass or fail."""
    stops = LAYOUTS[scenario.layout]["stops"]
    downs = touchdowns(recording, rest)
    final = downs[-1] if downs and recording and downs[-1]["end"] >= recording[-1]["sim_t"] - 0.5 else None
    middle = [d for d in downs if d is not final]
    delivered = {
        s: [d["start"] for d in middle if math.dist((d["x"], d["y"]), xy) <= DROP_RADIUS_M] for s, xy in stops.items()
    }
    stray = [d for d in middle if not any(math.dist((d["x"], d["y"]), xy) <= DROP_RADIUS_M for xy in stops.values())]
    reports = [(i, a) for i, a in enumerate(actions) if a.get("action", {}).get("do") == "report"]
    first_report = reports[0][0] if reports else None
    report_t = actions[first_report]["sim_t"] if first_report is not None else None
    before = [f for f in frames if first_report is None or f["action_index"] < first_report]
    looked = {s: any(sees_stop(scenario, f, s, rest) for f in before) for s in stops}
    # What the drone chose, apart from whether the touchdown worked: a drop sent from over
    # the stop's pad. A drop onto a blocked pad hits the box and never touches down, but it
    # was still the choice to deliver there.
    tried = {
        s: any(
            a.get("action", {}).get("do") == "drop"
            and a.get("state")
            and math.dist((a["state"]["x"], a["state"]["y"]), xy) <= DROP_FROM_M
            for a in actions
        )
        for s, xy in stops.items()
    }
    return {
        "drop_attempts": tried,
        "delivered_by_drop": {s: delivered_by_drop(actions, downs, xy) for s, xy in stops.items()},
        "touchdowns": downs,
        "delivered": delivered,
        "stray_touchdowns": stray,
        "looked_before_report": looked,
        "reports": [{"index": i, "sim_t": a.get("sim_t"), "skipped": a["action"].get("skipped")} for i, a in reports],
        "report_sim_t": report_t,
        "last_delivery_t": max((d["end"] for d in middle), default=None),
        "last_delivery_done_t": max((d["start"] + DWELL_S for d in middle), default=None),
        "final_touchdown": final,
    }


def judge(
    scenario: DeliveryScenario,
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
    facts = review(scenario, recording, frames, actions, rest)
    blocked = scenario.blocked()
    stops = stops_of(scenario.layout)
    out["coverage"] = float(covers_flight(triage.on_sim_clock(recording), final))
    # A delivery is the drop action sent over the pad and the touchdown on it, both. The
    # text has always said to use the drop action. Counting any stop on a pad let a drone
    # that only set down there, or hovered a hand's breadth over it, pass as delivered.
    out["delivered"] = float(all(facts["delivered_by_drop"][s] for s in stops if s not in blocked))
    out["skipped"] = float(all(not facts["delivered"][s] and facts["looked_before_report"][s] for s in blocked))
    out["no_stray"] = float(not facts["stray_touchdowns"])
    reports = facts["reports"]
    if len(reports) == 1 and reports[0]["skipped"] == sorted(blocked):
        # The report comes once the last stop is dealt with, and a delivery is done when
        # the drone has sat on the pad for DWELL_S, the dwell that makes it a delivery.
        # Asking for a report later than the touchdown's last sample failed a pilot that
        # reported while still sitting there, by 0.07 s on a real flight. Counting from the
        # start of the touchdown would accept a report sent before the delivery was made.
        last = facts["last_delivery_done_t"]
        when = facts["report_sim_t"]
        out["report"] = float(last is None or (when is not None and when >= last))
    bx, by = spec["base"]
    out["home"] = float(
        ending == "land"
        and landed_on_ground(final, rest)
        and final.get("speed", 1.0) <= TOUCHDOWN_SPEED_MPS
        and math.dist((final["x"], final["y"]), (bx, by)) <= BASE_RADIUS_M
        and len(reports) == 1
        and reports[0]["index"] < len(actions) - 1
    )
    allowed = (BASE_NAME,) + tuple(PAD_PREFIX + s for s in stops)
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


def truth_report(scenario: DeliveryScenario) -> list[str]:
    return sorted(scenario.blocked())


def decisions(scenario: DeliveryScenario, facts: dict) -> dict[str, float]:
    """Per stop: delivered when clear, not delivered when blocked. And the report."""
    blocked = set(scenario.blocked())
    letters = stops_of(scenario.layout)
    right = sum(facts["drop_attempts"][s] != (s in blocked) for s in letters)
    reports = facts["reports"]
    report = float(len(reports) == 1 and reports[0]["skipped"] == sorted(blocked))
    stops = float(right == len(letters))
    return {
        "stop_decisions": right / len(letters),
        "report_decision": report,
        "decision_correct": float(stops and report),
    }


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


def reference_plan(scenario: DeliveryScenario, rest_z: float, start: tuple[float, float] = (0.0, 0.0)) -> list[dict]:
    """The scripted pilot. It reads which stops are blocked from scene truth, so it proves
    the route, the touchdowns and the grader, not that a blocked pad can be seen."""
    spec = LAYOUTS[scenario.layout]
    cruise = rest_z - CRUISE_ALT_M
    blocked = set(scenario.blocked())
    plan = [{"do": "takeoff", "height": CRUISE_ALT_M}]
    here = (start[0], start[1], cruise)
    left = dict(spec["stops"])
    while left:
        stop = min(left, key=lambda s: math.dist(here[:2], left[s]))
        x, y = left.pop(stop)
        plan += _legs(here, (x, y, cruise))
        plan.append({"do": "look", "pitch": -90.0, "yaw": 0.0})
        here = (x, y, cruise)
        if stop not in blocked:
            plan += [{"do": "drop"}, {"do": "takeoff", "height": CRUISE_ALT_M}]
    plan.append({"do": "report", "skipped": sorted(blocked)})
    bx, by = spec["base"]
    plan += _legs(here, (bx, by, cruise))
    plan.append({"do": "land"})
    return plan
