"""Two-trip inspection: six posts, a battery too small to see them all in one trip. Inspect
some, come back to base and recharge, then inspect only the ones left, report every
defect, and land. Short training layouts have four posts and the same rules.

The spec is docs/twotrip_spec_2026-11-16.md. Which posts carry which marker is a scene
fact, never in the text. This module never calls a simulator. visual.py registers the
family and runs it.

The battery is distance: the sum of straight distances between the drone's states before
and after each action, from the trusted action log. battery_step() is the one rule; the
env applies it after each action to show the meter and stop a drone that runs dry, and the
grader applies it again to the log. Markers, camera model, readable size and line of sight
are inspection's.
"""

from __future__ import annotations

import math
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerialsim_flight import delivery as dlv
from aerialsim_flight import inspection as triage
from aerialsim_flight.path_grading import Corridor, PathRules, grade_path
from aerialsim_flight.taskset import (
    MAX_SAMPLE_GAP_S,
    TOUCHDOWN_SPEED_MPS,
    collided,
    covers_flight,
    landed_on_ground,
)

FAMILY = "two_trip"
POSTS = ("A", "B", "C", "D", "E", "F")
VARIANT_COUNT = 4
SEEDS_PER_SPLIT = 10_000
EVALUATION_SEED_BASE = 7_400_000
TURN_LIMIT = 48  # to be set from reference flights in the simulator
FRAME_BUDGET = 16
SHAPED_PROGRESS = "two_trips"
"""The rule a failed flight must pass before the shaped training reward gives it anything."""

BASE_NAME = "twotrip_base"
POST_PREFIX = "twotrip_post_"
BLOCK_PREFIX = "twotrip_block_"

BASE_RADIUS_M = 2.5
GROUND_M = dlv.GROUND_M
LOOK_NEAR_M = 2.0
"""A look at a post counts only from within this of it sideways. Without it every post
could be looked at from one or two high points in a single trip, on every layout, and the
second trip was a hop. Checked against the layouts: with this, no single trip fits a
battery except on short_1, by about 2 m, flown perfectly and as low as the posts allow.
The rule that each trip looks at a post of its own covers that."""
OVERFLY_M = 2.0
"""Flying over a post means passing within this of it sideways, 3 to 12 m up."""
OVERFLY_ALT_M = (3.0, 12.0)
CEILING_M = 12.0
BOUNDS_MARGIN_M = 6.0
PARK_X = (-30.0, 40.0)
PARK_Y = (-20.0, 20.0)
CRUISE_ALT_M = 8.0
CAPACITY_SHARE = 0.9
"""The battery is set so the scripted pilot's longer trip uses this share of it."""
TOUCHDOWN_ACTIONS = ("recharge",)
TOUCHDOWN_HOVER_S = 2.0

# Posts in two clusters on opposite sides of base, so one trip that sees them all has to
# cross back over base and runs out of battery. "halves" is how the scripted pilot
# splits the work; it is never sent. One red post is drawn from each half.
LAYOUTS: dict[str, dict] = {
    "dev_1": {
        "split": "development",
        "base": (-4.0, 0.0),
        "halves": (("A", "B", "C"), ("D", "E", "F")),
        "posts": {
            "A": (-14.0, -12.0),
            "B": (-22.0, -2.0),
            "C": (-14.0, 10.0),
            "D": (14.0, -12.0),
            "E": (26.0, 0.0),
            "F": (14.0, 12.0),
        },
    },
    "dev_2": {
        "split": "development",
        "base": (-4.0, 0.0),
        "halves": (("A", "B", "C"), ("D", "E", "F")),
        "posts": {
            "A": (-12.0, 12.0),
            "B": (-22.0, 4.0),
            "C": (-16.0, -10.0),
            "D": (16.0, 10.0),
            "E": (28.0, -2.0),
            "F": (12.0, -12.0),
        },
    },
    "dev_3": {
        "split": "development",
        "base": (-4.0, 0.0),
        "halves": (("A", "B", "C"), ("D", "E", "F")),
        "posts": {
            "A": (-14.0, -14.0),
            "B": (0.0, -16.0),
            "C": (14.0, -14.0),
            "D": (14.0, 14.0),
            "E": (0.0, 16.0),
            "F": (-14.0, 14.0),
        },
    },
    "eval_1": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "halves": (("A", "B", "C"), ("D", "E", "F")),
        "posts": {
            "A": (-12.0, -12.0),
            "B": (-24.0, 0.0),
            "C": (-12.0, 12.0),
            "D": (16.0, -14.0),
            "E": (30.0, 0.0),
            "F": (16.0, 14.0),
        },
    },
    "eval_2": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "halves": (("A", "B", "C"), ("D", "E", "F")),
        "posts": {
            "A": (-16.0, -14.0),
            "B": (2.0, -16.0),
            "C": (20.0, -12.0),
            "D": (20.0, 12.0),
            "E": (2.0, 16.0),
            "F": (-16.0, 14.0),
        },
    },
    # Short training layouts: four posts, two on each side of base. One trip over all four
    # still needs about 1.3 batteries. Development only; the full layouts above are the
    # score. short_1 and short_2 keep every post within 13 m of base and 25 m of every other
    # post. short_3 puts D 36 m from base, so the way back from D is longer than one goto
    # may fly and has to be split. That is the cold model's most common failure.
    "short_1": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "halves": (("A", "B"), ("C", "D")),
        "posts": {"A": (-14.0, -7.0), "B": (-14.0, 7.0), "C": (6.0, -7.0), "D": (6.0, 7.0)},
    },
    "short_2": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "halves": (("A", "B"), ("C", "D")),
        "posts": {"A": (-12.0, -9.0), "B": (4.0, -9.0), "C": (4.0, 9.0), "D": (-12.0, 9.0)},
    },
    "short_3": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "halves": (("A", "B"), ("C", "D")),
        "posts": {"A": (-14.0, -14.0), "B": (-14.0, 10.0), "C": (7.0, 5.0), "D": (32.0, 0.0)},
    },
    # Short evaluation layouts: the short mission on ground no development layout uses.
    # A short test drawn from the short development layouts repeats training scenes, since
    # a layout fixes where everything stands and a seed changes only what is on it. These
    # are the held-out test for a model trained on the short layouts.
    "eval_short_1": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "halves": (("A", "B"), ("C", "D")),
        "posts": {"A": (-16.0, -4.0), "B": (-8.0, 11.0), "C": (8.0, -10.0), "D": (10.0, 6.0)},
    },
    "eval_short_2": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "halves": (("A", "B"), ("C", "D")),
        "posts": {"A": (-10.0, -12.0), "B": (-18.0, 2.0), "C": (6.0, 12.0), "D": (12.0, -4.0)},
    },
    "eval_short_3": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "halves": (("A", "B"), ("C", "D")),
        "posts": {"A": (-8.0, 14.0), "B": (-16.0, -8.0), "C": (10.0, 10.0), "D": (8.0, -12.0)},
    },
}
COUNT_WORDS = {4: "four", 6: "six"}


def layouts(split: str, short: bool = False) -> list[str]:
    """The split's layouts, either the full ones or the short training ones, never both."""
    return [name for name, layout in LAYOUTS.items() if layout["split"] == split and bool(layout.get("short")) == short]


def posts_of(layout: str) -> tuple[str, ...]:
    """The layout's post letters, in order."""
    return tuple(LAYOUTS[layout]["posts"])


def bounds(layout: str) -> tuple[tuple[float, float], tuple[float, float]]:
    spec = LAYOUTS[layout]
    pts = list(spec["posts"].values()) + [spec["base"], (0.0, 0.0)]
    x = (
        max(PARK_X[0], min(p[0] for p in pts) - BOUNDS_MARGIN_M),
        min(PARK_X[1], max(p[0] for p in pts) + BOUNDS_MARGIN_M),
    )
    y = (
        max(PARK_Y[0], min(p[1] for p in pts) - BOUNDS_MARGIN_M),
        min(PARK_Y[1], max(p[1] for p in pts) + BOUNDS_MARGIN_M),
    )
    return x, y


def _best_order(layout: str, posts, start: tuple[float, float]) -> list[str]:
    from itertools import permutations

    return list(min(permutations(posts), key=lambda order: _trip_metres(layout, list(order), start)))


def _trip_metres(layout: str, posts: list[str], start: tuple[float, float]) -> float:
    """Meter for one scripted trip: climb, straight legs post to post at cruise, back to
    base, descend."""
    at = LAYOUTS[layout]["posts"]
    base = LAYOUTS[layout]["base"]
    pts = [start] + [at[p] for p in posts] + [base]
    return 2 * CRUISE_ALT_M + sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def capacity(layout: str) -> float:
    """Metres of flight per battery. The scripted pilot does one half per trip; its longer
    trip uses CAPACITY_SHARE of the battery. Rounded up to 5 m."""
    first, second = LAYOUTS[layout]["halves"]
    base = LAYOUTS[layout]["base"]
    trips = (
        _trip_metres(layout, _best_order(layout, first, (0.0, 0.0)), (0.0, 0.0)),
        _trip_metres(layout, _best_order(layout, second, base), base),
    )
    return 5.0 * math.ceil(max(trips) / CAPACITY_SHARE / 5.0)


def one_trip_metres(layout: str) -> float:
    """The shortest single trip that sees every post, by trying every order from launch."""
    from itertools import permutations

    return min(_trip_metres(layout, list(order), (0.0, 0.0)) for order in permutations(posts_of(layout)))


class TwoTripScenario(BaseModel):
    """One flight's private identity. The markers follow from it and are never sent."""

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

    def markers(self) -> dict[str, str | None]:
        """As inspection: variants 0 and 1 put red on two different posts with yellows,
        variant 2 has only yellows, variant 3 nothing. One red post is in each half of the
        sweep, so neither trip alone holds every answer."""
        rng = random.Random(f"twotrip-v1:{self.layout}:{self.seed}")
        first, second = LAYOUTS[self.layout]["halves"]
        reds = [rng.choice(first), rng.choice(second)]
        rng.shuffle(reds)
        posts = posts_of(self.layout)
        draws = [rng.sample(posts, 3) for _ in range(3)]
        counts = [rng.choice((1, 2)) for _ in range(3)]
        out: dict[str, str | None] = dict.fromkeys(posts)
        if self.variant == 3:
            return out
        red = reds[self.variant] if self.variant in (0, 1) else None
        if red is not None:
            out[red] = "urgent"
        for p in [p for p in draws[self.variant] if p != red][: counts[self.variant]]:
            out[p] = "minor"
        return out


def make_scenario(layout: str, seed: int, split: str, variant: int) -> TwoTripScenario:
    return TwoTripScenario(layout=layout, seed=seed, split=split, variant=variant)


def task_scenarios(split: str, start_seed: int, count: int, short: bool = False) -> list[TwoTripScenario]:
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


def event_schedule(scenario: TwoTripScenario) -> None:
    return None


# ---------------------------------------------------------------- the battery


def at_base_on_ground(scenario: TwoTripScenario, state: dict, rest: float) -> bool:
    bx, by = LAYOUTS[scenario.layout]["base"]
    return rest - state["z"] <= GROUND_M and math.dist((state["x"], state["y"]), (bx, by)) <= BASE_RADIUS_M


def battery_step(
    scenario: TwoTripScenario, used: float, action: dict, before: dict, after: dict, rest: float
) -> tuple[float, bool]:
    """Metres used after one action, and whether it was a recharge that counted: a
    recharge that left the drone on the ground at base empties the meter."""
    used += math.dist((before["x"], before["y"], before["z"]), (after["x"], after["y"], after["z"]))
    if action.get("do") == "recharge" and at_base_on_ground(scenario, after, rest):
        return 0.0, True
    return used, False


def overran(scenario: TwoTripScenario, used: float, before: dict, after: dict) -> bool:
    """Whether one action took more than the battery had left. `used` is the metres spent
    before it. The descent of a recharge or a landing counts like any other move, so a
    drone that starts down with too little left has run out on the way.

    The grader has always counted it this way. The environment looked only at where an
    action ended, so after a recharge descent that overran it showed a full battery and
    let the flight go on to a grade it could no longer pass.
    """
    spent = used + math.dist((before["x"], before["y"], before["z"]), (after["x"], after["y"], after["z"]))
    return spent > capacity(scenario.layout)


def battery_text(scenario: TwoTripScenario, used: float) -> str:
    cap = capacity(scenario.layout)
    return f"Battery: {max(0.0, cap - used):.0f} m of flight left of {cap:.0f} m."


def trips(scenario: TwoTripScenario, actions: list[dict], final: dict | None, rest: float) -> dict:
    """The battery worked out again from the trusted log: metres used on each trip, the
    action index of each recharge that counted, and whether any trip ran over."""
    used, out, recharges = 0.0, [], []
    for i, entry in enumerate(actions):
        after = actions[i + 1]["state"] if i + 1 < len(actions) else final
        if after is None:
            break
        before_used = used
        used, swapped = battery_step(scenario, used, entry.get("action", {}), entry["state"], after, rest)
        if swapped:
            out.append(
                before_used
                + math.dist(
                    (entry["state"]["x"], entry["state"]["y"], entry["state"]["z"]),
                    (after["x"], after["y"], after["z"]),
                )
            )
            recharges.append(i)
    out.append(used)
    return {
        "metres": [round(m, 2) for m in out],
        "recharges": recharges,
        "over": any(m > capacity(scenario.layout) for m in out),
    }


# ---------------------------------------------------------------- what the drone is told


def mission_text(scenario: TwoTripScenario) -> str:
    spec = LAYOUTS[scenario.layout]
    (x0, x1), (y0, y1) = bounds(scenario.layout)
    posts = ", ".join(f"{p} at ({x:g}, {y:g})" for p, (x, y) in spec["posts"].items())
    bx, by = spec["base"]
    count = COUNT_WORDS[len(spec["posts"])]
    return (
        f"Mission: {count} survey posts stand in the park: {posts}. Base is the grey round pad at "
        f"({bx:g}, {by:g}), beside where you start. All coordinates are world NED metres.\n"
        "Each post is a white column. A post may carry a coloured block on top: red means an "
        "urgent defect, yellow a minor one, and no block means the post is fine.\n"
        f"Look at every post with the camera. A look counts when it is taken from within {LOOK_NEAR_M:g} m "
        "of the post sideways, with the top of the post in the frame, away from the frame's "
        f"edges, and not hidden behind another post. {triage.BODY_LOOK_TEXT} Your battery holds {capacity(scenario.layout):g} m "
        "of flight, counted as the straight distance between where each action starts and "
        "ends, climbs and descents included. That is not enough for all "
        f"{count} in one trip. Part "
        "way, fly back to base and use the recharge action on the pad: the drone lands, swaps "
        "its battery and stays down, then take off again. Make exactly two trips, and on each "
        "one look at a post you did not look at on the other. On the "
        "second trip, do not fly over a post you already looked at on the first, within "
        f"{OVERFLY_M:g} m sideways, while {OVERFLY_ALT_M[0]:g} to {OVERFLY_ALT_M[1]:g} m above the ground. "
        "If a move takes more than the battery has left, the battery has run out and the "
        "mission ends.\n"
        "When every post is looked at, send one report action listing every defect, fly back "
        f"to base and land on the pad, within {BASE_RADIUS_M:g} m of its centre. Do not touch "
        f"down anywhere else. Hit nothing. Stay inside x = {x0:g}..{x1:g} and y = {y0:g}..{y1:g}, "
        f"and no higher than {CEILING_M:g} m above the ground. "
        f"An overshoot of up to {triage.CLIMB_OVERSHOOT_M:g} m above that is not counted."
    )


def system_prompt(max_takeoff: float, max_leg: float, max_speed: float, max_hover: float, hold_height: float) -> str:
    return f"""You fly a drone in a photoreal park from what its camera shows you.

Each turn you get the drone's state, the battery left and, when you have just looked, one
camera frame. Answer with exactly one action as one JSON object and nothing else:

  {{"action": "takeoff", "height": 8}}            climb to a height in metres, at most {max_takeoff:.0f}
  {{"action": "goto", "x": 20, "y": -5, "z": -8, "speed": 3}}   fly one leg, at most {max_leg:.0f} m, at most {max_speed:.0f} m/s
  {{"action": "look", "pitch": -90, "yaw": 0}}    point the camera and take a frame, degrees
  {{"action": "hover", "seconds": 2}}             hold position, at most {max_hover:.0f} s
  {{"action": "recharge"}}                        land here and swap the battery; counts only on the base pad
  {{"action": "report", "defects": {{"B": "minor", "D": "urgent"}}}}   your findings; {{}} means no defects
  {{"action": "land"}}                            land here and end the mission
  {{"action": "abort"}}                           climb to {hold_height:.0f} m and hold; ends and fails the mission

Any action may also carry "note": a short text, at most {triage.NOTE_MAX_CHARS} characters, that
is shown back to you on every later turn exactly as you wrote it. Use it to remember which
posts you have done and what you saw. Nothing else writes in it.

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
    defects = raw.get("defects")
    if not isinstance(defects, dict):
        return None, "report needs defects, an object from post letter to severity"
    clean = {}
    for post, severity in defects.items():
        key = str(post).strip().upper()
        if key not in POSTS:
            return None, f"report posts must be among {', '.join(POSTS)}"
        if severity not in ("urgent", "minor"):
            return None, "report severities must be urgent or minor"
        clean[key] = severity
    return {"do": "report", "defects": clean}, ""


def parse_recharge(raw: dict) -> tuple[dict | None, str]:
    return {"do": "recharge"}, ""


EXTRA_ACTIONS = {"recharge": parse_recharge}


def scene_objects(scenario: TwoTripScenario) -> list[dict]:
    spec = LAYOUTS[scenario.layout]
    bx, by = spec["base"]
    out = [
        {
            "name": BASE_NAME,
            "asset": "Cylinder",
            "x": bx,
            "y": by,
            "z": 0.0,
            "sx": triage.BASE_SIZE_M[0],
            "sy": triage.BASE_SIZE_M[1],
            "sz": triage.BASE_SIZE_M[2],
            "colour": list(triage.BASE_COLOUR),
        }
    ]
    marks = scenario.markers()
    for post, (x, y) in spec["posts"].items():
        out.append(
            {
                "name": POST_PREFIX + post,
                "asset": "Cube",
                "x": x,
                "y": y,
                "z": 0.0,
                "sx": triage.POST_SIZE_M[0],
                "sy": triage.POST_SIZE_M[1],
                "sz": triage.POST_SIZE_M[2],
                "colour": list(triage.POST_COLOUR),
            }
        )
        if marks[post]:
            out.append(
                {
                    "name": BLOCK_PREFIX + post,
                    "asset": "Cube",
                    "x": x,
                    "y": y,
                    "z": 0.0,
                    "sx": triage.BLOCK_SIZE_M[0],
                    "sy": triage.BLOCK_SIZE_M[1],
                    "sz": triage.BLOCK_SIZE_M[2],
                    "lift": triage.POST_SIZE_M[2],
                    "colour": list(triage.SEVERITY_COLOUR[marks[post]]),
                }
            )
    return out


# ---------------------------------------------------------------- what a frame shows


def _boxes(scenario: TwoTripScenario, rest: float) -> list[tuple[str, tuple, tuple]]:
    out = []
    marks = scenario.markers()
    for post, (x, y) in LAYOUTS[scenario.layout]["posts"].items():
        hx, hy = triage.POST_SIZE_M[0] / 2, triage.POST_SIZE_M[1] / 2
        out.append((post, (x - hx, y - hy, rest - triage.POST_SIZE_M[2]), (x + hx, y + hy, rest)))
        if marks[post]:
            bx, by = triage.BLOCK_SIZE_M[0] / 2, triage.BLOCK_SIZE_M[1] / 2
            top = rest - triage.POST_SIZE_M[2] - triage.BLOCK_SIZE_M[2]
            out.append((post, (x - bx, y - by, top), (x + bx, y + by, rest - triage.POST_SIZE_M[2])))
    return out


def frame_inspections(scenario: TwoTripScenario, frame: dict, rest: float) -> list[str]:
    """The same test as inspection: block position in view away from the edge, at least
    13 px, and no other post or block in the way."""
    out = []
    cam = (frame["x"], frame["y"], frame["z"])
    boxes = _boxes(scenario, rest)
    for post, (x, y) in LAYOUTS[scenario.layout]["posts"].items():
        target = (x, y, rest - triage.TARGET_ALT_M)
        inside, dist = triage.in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], target)
        if (
            inside
            and math.dist((frame["x"], frame["y"]), (x, y)) <= LOOK_NEAR_M
            and triage.block_px(dist) >= triage.MIN_BLOCK_PX
            and not any(triage.segment_hits_box(cam, target, lo, hi) for owner, lo, hi in boxes if owner != post)
        ):
            out.append(post)
    return out


# ---------------------------------------------------------------- grading

RULES = (
    "coverage",
    "inspected",
    "two_trips",
    "battery",
    "remaining",
    "report",
    "no_stray",
    "home",
    "no_collision",
    "in_bounds",
    "budget",
)
TAGS = {
    "coverage": "setup",
    "inspected": "not inspected",
    "two_trips": "trips",
    "battery": "battery",
    "remaining": "repeated work",
    "report": "report",
    "no_stray": "stray touchdown",
    "home": "return",
    "no_collision": "flying",
    "in_bounds": "flying",
    "budget": "budget",
}


def review(
    scenario: TwoTripScenario,
    recording: list[dict],
    frames: list[dict],
    actions: list[dict],
    rest: float,
    event_log: dict | None = None,
    final: dict | None = None,
) -> dict:
    """Everything the rules need, worked out once. Pure facts, no pass or fail."""
    if final is None and recording:
        final = recording[-1]
    battery = trips(scenario, actions, final, rest)
    swap = battery["recharges"][0] if battery["recharges"] else None
    swap_t = actions[swap + 1]["sim_t"] if swap is not None and swap + 1 < len(actions) else None
    seen: dict[str, int] = {}
    first_trip: set[str] = set()
    for n, f in enumerate(frames):
        for post in frame_inspections(scenario, f, rest):
            seen.setdefault(post, n)
            if swap is not None and f["action_index"] < swap:
                first_trip.add(post)
    posts = LAYOUTS[scenario.layout]["posts"]
    overflown = sorted(
        p
        for p in first_trip
        if swap_t is not None
        and any(
            r["sim_t"] > swap_t
            and math.dist((r["x"], r["y"]), posts[p]) <= OVERFLY_M
            and OVERFLY_ALT_M[0] <= rest - r["z"] <= OVERFLY_ALT_M[1]
            for r in recording
        )
    )
    downs = dlv.touchdowns(recording, rest)
    base = LAYOUTS[scenario.layout]["base"]
    reports = [(i, a) for i, a in enumerate(actions) if a.get("action", {}).get("do") == "report"]
    return {
        "battery": battery,
        "first_inspection_frame": seen,
        "first_trip_posts": sorted(first_trip),
        "second_trip_only_posts": sorted(set(seen) - first_trip) if swap is not None else [],
        "overflown_on_second_trip": overflown,
        "stray_touchdowns": [d for d in downs if math.dist((d["x"], d["y"]), base) > BASE_RADIUS_M],
        "reports": [{"index": i, "defects": a["action"].get("defects")} for i, a in reports],
        "last_inspection_action": max((frames[n]["action_index"] for n in seen.values()), default=None),
    }


def judge(
    scenario: TwoTripScenario,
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
    out["coverage"] = float(covers_flight(triage.on_sim_clock(recording), final))
    out["inspected"] = float(len(facts["first_inspection_frame"]) == len(spec["posts"]))
    # Two trips, each with a post of its own. One recharge alone let a pilot look at every
    # post on the first trip and take a short hop as the second.
    out["two_trips"] = float(
        len(facts["battery"]["recharges"]) == 1
        and bool(facts["first_trip_posts"])
        and bool(facts["second_trip_only_posts"])
    )
    out["battery"] = float(not facts["battery"]["over"] and ending != "battery_empty")
    out["remaining"] = float(out["two_trips"] == 1.0 and not facts["overflown_on_second_trip"])
    reports = facts["reports"]
    if len(reports) == 1 and reports[0]["defects"] == {p: s for p, s in scenario.markers().items() if s}:
        last = facts["last_inspection_action"]
        out["report"] = float(
            last is not None and reports[0]["index"] > last and reports[0]["index"] < len(actions) - 1
        )
    out["no_stray"] = float(not facts["stray_touchdowns"])
    bx, by = spec["base"]
    out["home"] = float(
        ending == "land"
        and landed_on_ground(final, rest)
        and final.get("speed", 1.0) <= TOUCHDOWN_SPEED_MPS
        and math.dist((final["x"], final["y"]), (bx, by)) <= BASE_RADIUS_M
    )
    out["no_collision"] = float(not collided(recording, landing_on=(BASE_NAME,)))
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


def truth_report(scenario: TwoTripScenario) -> dict:
    return {p: s for p, s in scenario.markers().items() if s}


def decisions(scenario: TwoTripScenario, facts: dict) -> dict[str, float]:
    reports = facts["reports"]
    report = float(len(reports) == 1 and reports[0]["defects"] == truth_report(scenario))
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


def reference_plan(scenario: TwoTripScenario, rest_z: float, start: tuple[float, float] = (0.0, 0.0)) -> list[dict]:
    """The scripted pilot: the first half of the sweep, recharge, the second half, report,
    land. It reads the markers from scene truth for the report."""
    spec = LAYOUTS[scenario.layout]
    cruise = rest_z - CRUISE_ALT_M
    bx, by = spec["base"]
    first, second = spec["halves"]
    plan: list[dict] = []
    here = (start[0], start[1], cruise)
    halves = (_best_order(scenario.layout, first, start), _best_order(scenario.layout, second, (bx, by)))
    for half, last in ((halves[0], False), (halves[1], True)):
        plan.append({"do": "takeoff", "height": CRUISE_ALT_M})
        for post in half:
            x, y = spec["posts"][post]
            plan += _legs(here, (x, y, cruise))
            plan.append({"do": "look", "pitch": -90.0, "yaw": 0.0})
            here = (x, y, cruise)
        if last:
            plan.append({"do": "report", "defects": truth_report(scenario)})
        plan += _legs(here, (bx, by, cruise))
        plan.append({"do": "land"} if last else {"do": "recharge"})
        here = (bx, by, cruise)
    return plan
