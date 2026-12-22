"""Inspection and triage: five posts, coloured defect blocks, a separate close revisit,
one report, then home. Short training layouts fly the same mission with two posts.

The spec is docs/inspection_triage_spec_2026-11-15.md. Which post carries which block is
a scene fact: it is in the scene and in this module's scenario, never in the mission
text. This module never calls a simulator. visual.py registers the family and runs it.

Numbers marked SURVEY are placeholders until the Phase 0 survey measures the park.
"""

from __future__ import annotations

import math
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerialsim_flight import body_mask
from aerialsim_flight.path_grading import Corridor, PathRules, grade_path
from aerialsim_flight.taskset import (
    MAX_SAMPLE_GAP_S,
    TOUCHDOWN_SPEED_MPS,
    collided,
    covers_flight,
    landed_on_ground,
)

FAMILY = "inspection_triage"
# Every post letter a layout may use. A report is parsed against these; a report naming
# a post the flight's layout does not have parses, and the judge fails it as wrong.
POSTS = ("A", "B", "C", "D", "E")
VARIANT_COUNT = 4
SEEDS_PER_SPLIT = 10_000
EVALUATION_SEED_BASE = 7_000_000
TURN_LIMIT = 48  # SURVEY: set from reference flights
FRAME_BUDGET = 16
NOTE_MAX_CHARS = 300
SHAPED_PROGRESS = "visited"
"""The rule a failed flight must pass before the shaped training reward gives it anything."""

BASE_NAME = "inspection_base"
POST_PREFIX = "inspection_post_"
BLOCK_PREFIX = "inspection_block_"
BASE_SIZE_M = (3.0, 3.0, 0.02)
POST_SIZE_M = (1.0, 1.0, 2.0)  # SURVEY
BLOCK_SIZE_M = (0.8, 0.8, 0.4)  # SURVEY
BASE_COLOUR = (35, 35, 40)
POST_COLOUR = (235, 235, 235)
# Paints measured in City Park on 2026-11-16, runs/cues_2026-11-16. Every face that
# looks up at the sky picks up a strong whitish wash: a channel asked at 0 reads about 157
# from straight above, and the earlier paints read almost white. So the paint asked for is
# dark and saturated; these are the darkest tested and each still reads as its hue from
# above, as pink-red, light yellow, light blue and peach. A pad asked near black reads light
# grey from above, so the texts call pads grey.
PAINT = {"red": (120, 0, 0), "yellow": (150, 110, 0), "blue": (0, 30, 120), "orange": (160, 60, 0)}
SEVERITY_COLOUR = {"urgent": PAINT["red"], "minor": PAINT["yellow"]}
COLOUR_WORD = {"urgent": "red", "minor": "yellow"}

VISIT_RADIUS_M = 4.0  # SURVEY
VISIT_ALT_M = (3.0, 12.0)  # SURVEY
CLOSE_RADIUS_M = 2.0
CLOSE_MAX_ALT_M = 4.0
LEAVE_M = 8.0  # SURVEY
CEILING_M = 12.0
CLIMB_OVERSHOOT_M = 1.0
"""The ceiling a drone is told is CEILING_M; the grader allows this much above it for the
controller's own overshoot. Measured over 82 climbs on 2026-11-17: median 0.51 m, at most
0.71 m above the commanded height. Opus commanded 11.5 m, the controller reached 12.16 m,
and the flight failed on a height it never asked for."""
BASE_RADIUS_M = 2.5
BOUNDS_MARGIN_M = 6.0
PARK_X = (-30.0, 40.0)
PARK_Y = (-20.0, 20.0)

# What counts as an inspection of a post in a frame. The camera is 640 by 360 with a 90
# degree horizontal field of view. The block has to sit inside the frame, away from its
# edge, and appear at least MIN_BLOCK_PX across.
FRAME_W, FRAME_H, HFOV_DEG = 640, 360, 90.0
VFOV_DEG = math.degrees(2 * math.atan(math.tan(math.radians(HFOV_DEG / 2)) * FRAME_H / FRAME_W))
EDGE_SHARE = 0.9
# The smallest block the Phase 0 frames of 2026-11-16 showed clearly, red against yellow:
# 13.1 px, from 12 m up and 15 m back. Nothing smaller was checked, so nothing smaller counts.
MIN_BLOCK_PX = 13.0


def readable_m(size: float) -> float:
    """How far away, in whole metres, an object of this width still shows at the readable size."""
    focal = (FRAME_W / 2) / math.tan(math.radians(HFOV_DEG / 2))
    return float(math.floor(focal * size / MIN_BLOCK_PX))


TARGET_ALT_M = POST_SIZE_M[2] + BLOCK_SIZE_M[2] / 2

# Five posts and a base for each layout. These are provisional, inside the park's current
# flying bounds, and get replaced by surveyed layouts. Whole layouts are held out.
LAYOUTS: dict[str, dict] = {
    "dev_1": {
        "split": "development",
        "base": (-4.0, 0.0),
        "posts": {"A": (12.0, -12.0), "B": (24.0, -6.0), "C": (28.0, 8.0), "D": (14.0, 14.0), "E": (0.0, 12.0)},
    },
    "dev_2": {
        "split": "development",
        "base": (-4.0, 0.0),
        "posts": {"A": (10.0, 10.0), "B": (22.0, 14.0), "C": (30.0, 2.0), "D": (22.0, -12.0), "E": (8.0, -14.0)},
    },
    "dev_3": {
        "split": "development",
        "base": (-4.0, 0.0),
        "posts": {"A": (-12.0, -10.0), "B": (4.0, -15.0), "C": (18.0, -8.0), "D": (16.0, 10.0), "E": (-4.0, 12.0)},
    },
    "eval_1": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "posts": {"A": (15.0, 0.0), "B": (26.0, -12.0), "C": (32.0, 10.0), "D": (10.0, 15.0), "E": (-12.0, 8.0)},
    },
    "eval_2": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "posts": {"A": (-15.0, -12.0), "B": (0.0, -16.0), "C": (20.0, -15.0), "D": (25.0, 5.0), "E": (5.0, 14.0)},
    },
    # Short training layouts: the same mission with two posts. Development only, flown with
    # the taskset's length = "short". The full layouts above are the score. In short_1 and
    # short_2 every leg is under 25 m. short_3 has one leg the drone has to split: B is
    # 36.5 m from base, past the 30 m goto cap, so the trip home from B takes two gotos.
    # A is dev_1's post A. B sits inside dev_2's surveyed clear ground.
    "short_1": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "posts": {"A": (8.0, -8.0), "B": (10.0, 8.0)},
    },
    "short_2": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "posts": {"A": (6.0, 10.0), "B": (16.0, -4.0)},
    },
    "short_3": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "posts": {"A": (12.0, -12.0), "B": (32.0, 6.0)},
    },
    # Short evaluation layouts: the short mission on ground no development layout uses.
    # A short test drawn from the short development layouts repeats training scenes, since
    # a layout fixes where everything stands and a seed changes only what is on it. These
    # are the held-out test for a model trained on the short layouts.
    "eval_short_1": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "posts": {"A": (-8.0, -10.0), "B": (14.0, 4.0)},
    },
    "eval_short_2": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "posts": {"A": (4.0, 13.0), "B": (18.0, -13.0)},
    },
    "eval_short_3": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "posts": {"A": (-12.0, 8.0), "B": (20.0, 10.0)},
    },
}
COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def layouts(split: str, short: bool = False) -> list[str]:
    """The split's full layouts, or with short=True its short training layouts."""
    return [name for name, layout in LAYOUTS.items() if layout["split"] == split and bool(layout.get("short")) == short]


def layout_posts(layout: str) -> tuple[str, ...]:
    """The post letters a layout has, in order."""
    return tuple(LAYOUTS[layout]["posts"])


def bounds(layout: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """The mission's flying box: every post and the base plus a margin, inside the park."""
    spec = LAYOUTS[layout]
    xs = [p[0] for p in spec["posts"].values()] + [spec["base"][0], 0.0]
    ys = [p[1] for p in spec["posts"].values()] + [spec["base"][1], 0.0]
    x = (max(PARK_X[0], min(xs) - BOUNDS_MARGIN_M), min(PARK_X[1], max(xs) + BOUNDS_MARGIN_M))
    y = (max(PARK_Y[0], min(ys) - BOUNDS_MARGIN_M), min(PARK_Y[1], max(ys) + BOUNDS_MARGIN_M))
    return x, y


class InspectionScenario(BaseModel):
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
        """Post to severity, or None for a fine post.

        Variants 0 and 1 put red on two different posts, variant 2 has only yellow, and
        variant 3 has nothing. Each variant draws its own yellows. All four come from the
        same seed, so a group shares its layout and its mission text.

        On a two post layout a red variant has the other post yellow half the time, so
        the red post alone never gives away the whole report.
        """
        posts = layout_posts(self.layout)
        rng = random.Random(f"inspection-v1:{self.layout}:{self.seed}")
        reds = rng.sample(posts, 2)
        draws = [rng.sample(posts, min(3, len(posts))) for _ in range(3)]
        counts = [rng.choice((1, 2)) for _ in range(3)]
        out: dict[str, str | None] = dict.fromkeys(posts)
        if self.variant == 3:
            return out
        red = reds[self.variant] if self.variant in (0, 1) else None
        count = counts[self.variant]
        if red is not None:
            out[red] = "urgent"
            if len(posts) < 3:
                count -= 1
        yellows = [p for p in draws[self.variant] if p != red][:count]
        for p in yellows:
            out[p] = "minor"
        return out

    def red(self) -> str | None:
        return next((p for p, s in self.markers().items() if s == "urgent"), None)


def make_scenario(layout: str, seed: int, split: str, variant: int) -> InspectionScenario:
    return InspectionScenario(layout=layout, seed=seed, split=split, variant=variant)


def task_scenarios(split: str, start_seed: int, count: int, short: bool = False) -> list[InspectionScenario]:
    """Whole groups of four, cycling through the split's layouts. Seed s with layout L is
    one group; its four variants are adjacent. short=True cycles the short training
    layouts instead, which exist only in development."""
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


# ---------------------------------------------------------------- what the drone is told


def mission_text(scenario: InspectionScenario) -> str:
    """Identical for every variant of a group. Never names a marker."""
    spec = LAYOUTS[scenario.layout]
    (x0, x1), (y0, y1) = bounds(scenario.layout)
    posts = ", ".join(f"{p} at ({x:g}, {y:g})" for p, (x, y) in spec["posts"].items())
    n = len(spec["posts"])
    every = "both" if n == 2 else f"all {COUNT_WORDS[n]}"
    bx, by = spec["base"]
    return (
        f"Mission: {COUNT_WORDS[n]} survey posts stand in the park: {posts}. Base is the grey round pad "
        f"at ({bx:g}, {by:g}), beside where you start. All coordinates are world NED metres.\n"
        "Each post is a white column. A post may carry a coloured block on top: red means an "
        "urgent defect, yellow means a minor one, and no block means the post is fine. At most "
        "one post is red.\n"
        "Visit every post and look at it with the camera. A look counts when the top of the "
        "post shows in the frame, away from the frame's edges, no more than "
        f"{readable_m(BLOCK_SIZE_M[0]):g} m from the camera and not hidden behind another post. "
        f"{BODY_LOOK_TEXT} "
        "To visit a post, pass within "
        f"{VISIT_RADIUS_M:g} m of it sideways and {VISIT_ALT_M[0]:g} to {VISIT_ALT_M[1]:g} m above the "
        f"ground. After you have looked at {every}, "
        "if one post is red, make a second, separate visit to it: fly more than "
        f"{LEAVE_M:g} m away from it sideways, come back, and look at it again from close up, within "
        f"{CLOSE_RADIUS_M:g} m of it sideways and no more than {CLOSE_MAX_ALT_M:g} m above the "
        f"ground. After you have looked at {every}, do not come that close to any other post.\n"
        "Then send one report action listing every defect, fly back to base and land on the "
        f"pad, within {BASE_RADIUS_M:g} m of its centre. Hit nothing. Stay inside "
        f"x = {x0:g}..{x1:g} and y = {y0:g}..{y1:g}, and no higher than {CEILING_M:g} m above "
        "the ground. "
        f"An overshoot of up to {CLIMB_OVERSHOOT_M:g} m above that is not counted."
    )


def system_prompt(max_takeoff: float, max_leg: float, max_speed: float, max_hover: float, hold_height: float) -> str:
    return f"""You fly a drone in a photoreal park from what its camera shows you.

Each turn you get the drone's state and, when you have just looked, one camera frame.
Answer with exactly one action as one JSON object and nothing else:

  {{"action": "takeoff", "height": 8}}            climb to a height in metres, at most {max_takeoff:.0f}
  {{"action": "goto", "x": 20, "y": -5, "z": -8, "speed": 3}}   fly one leg, at most {max_leg:.0f} m, at most {max_speed:.0f} m/s
  {{"action": "look", "pitch": -90, "yaw": 0}}    point the camera and take a frame, degrees
  {{"action": "hover", "seconds": 2}}             hold position, at most {max_hover:.0f} s
  {{"action": "report", "defects": {{"B": "minor", "D": "urgent"}}}}   your findings; {{}} means no defects
  {{"action": "land"}}                            descend here until the ground stops the drone
  {{"action": "abort"}}                           climb to {hold_height:.0f} m and hold; ends and fails the mission

Any action may also carry "note": a short text, at most {NOTE_MAX_CHARS} characters, that
is shown back to you on every later turn exactly as you wrote it. Use it to remember what
you have seen. Nothing else writes in it.

Frames: you get one with the first turn and one after each look action, and no others.
A flight has {FRAME_BUDGET} frames in all; each turn says how many are left. A look with no
frames left still points the camera but shows you nothing.

The camera has a 90 degree horizontal field of view and a 640 by 360 frame. Look pitch
-90 points straight down, 0 points level, negative looks down. Look yaw is relative to the
drone's heading. The heading stays 0, facing +x, so with the camera straight down and yaw
0 the top of the frame points to +x and the right of the frame to +y.

Positions are NED: x north, y east, z down, and the ground is not at z = 0. Each turn
gives your altitude above the ground; judge heights by that. Landing ends the mission.
You have {TURN_LIMIT} turns. Simulator time pauses between your actions."""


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


def parse_note(raw: dict) -> tuple[str | None, str]:
    note = raw.get("note")
    if note is None:
        return None, ""
    if not isinstance(note, str):
        return None, "note must be text"
    if len(note) > NOTE_MAX_CHARS:
        return None, f"note must be at most {NOTE_MAX_CHARS} characters"
    return note, ""


def scene_objects(scenario: InspectionScenario) -> list[dict]:
    """The base pad, the posts and a block on each defect post. `lift` is how far above
    the ground an object's bottom sits; trusted setup turns it into a z."""
    spec = LAYOUTS[scenario.layout]
    bx, by = spec["base"]
    out = [
        {
            "name": BASE_NAME,
            "asset": "Cylinder",
            "x": bx,
            "y": by,
            "z": 0.0,
            "sx": BASE_SIZE_M[0],
            "sy": BASE_SIZE_M[1],
            "sz": BASE_SIZE_M[2],
            "colour": list(BASE_COLOUR),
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
                "sx": POST_SIZE_M[0],
                "sy": POST_SIZE_M[1],
                "sz": POST_SIZE_M[2],
                "colour": list(POST_COLOUR),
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
                    "sx": BLOCK_SIZE_M[0],
                    "sy": BLOCK_SIZE_M[1],
                    "sz": BLOCK_SIZE_M[2],
                    "lift": POST_SIZE_M[2],
                    "colour": list(SEVERITY_COLOUR[marks[post]]),
                }
            )
    return out


# ---------------------------------------------------------------- what a frame shows


def in_frame(
    cam: tuple[float, float, float],
    heading_deg: float,
    pitch_deg: float,
    cam_yaw_deg: float,
    target: tuple[float, float, float],
) -> tuple[bool, float]:
    """Whether target is inside the frame, away from its edge and not behind the drone's
    own body, and how far it is.

    NED throughout. The camera looks along heading plus cam_yaw, tilted by pitch, with
    negative pitch looking down. With the camera turned well to the side or backward the
    drone's arms, rotors and legs cross the picture: body_mask.py says where. Every look
    rule in every mission goes through here, so none of them counts a picture of the drone
    as a look at what is behind it."""
    yaw = math.radians(heading_deg + cam_yaw_deg)
    p = math.radians(pitch_deg)
    forward = (math.cos(p) * math.cos(yaw), math.cos(p) * math.sin(yaw), -math.sin(p))
    right = (-math.sin(yaw), math.cos(yaw), 0.0)
    up = (-math.sin(p) * math.cos(yaw), -math.sin(p) * math.sin(yaw), -math.cos(p))
    d = tuple(t - c for t, c in zip(target, cam))
    dist = math.sqrt(sum(v * v for v in d))
    depth = sum(a * b for a, b in zip(d, forward))
    if depth <= 0:
        return False, dist
    across = math.degrees(math.atan2(sum(a * b for a, b in zip(d, right)), depth))
    above = math.degrees(math.atan2(sum(a * b for a, b in zip(d, up)), depth))
    inside = abs(across) <= EDGE_SHARE * HFOV_DEG / 2 and abs(above) <= EDGE_SHARE * VFOV_DEG / 2
    if inside and body_mask.hides(cam, heading_deg, target):
        return False, dist
    return inside, dist


CLEAR_TURN_DEG = 35
"""With the camera turned no further than this, nothing the frame counts is behind the
drone: 35 plus the 40.5 degrees the frame counts to either side is under the 79 degrees
where the body starts. A test checks it against the map."""
BODY_LOOK_TEXT = (
    "The drone's own body hides things too. In a view to the side or backward, its arms, rotors and "
    "legs cross the picture near the horizon, and what is behind them does not count as looked at. "
    f"With the camera within {CLEAR_TURN_DEG} degrees of straight ahead, or pointing straight down, "
    "nothing is hidden this way."
)
"""Said in every mission that grades a look, straight after its look rule. It gives no
camera angle at which the body starts to hide things, because there is none: what is
covered is a direction from the drone, and a camera turned 45 degrees already has
covered directions at the edge of its picture."""


def block_px(distance_m: float) -> float:
    focal = (FRAME_W / 2) / math.tan(math.radians(HFOV_DEG / 2))
    return math.inf if distance_m <= 0 else focal * BLOCK_SIZE_M[0] / distance_m


# ---------------------------------------------------------------- line of sight
#
# What can hide a block from the camera. The Phase 0 survey of 2026-11-16 made a 3D grid
# of the park at 0.5 m and found nothing standing more than 0.5 m above the ground inside
# any layout's bounds, so the only things that can hide a block are the mission's own
# posts and blocks. They are boxes at known places, so the check is exact geometry. The
# simulator's own line of sight call was tested in the same survey and gave wrong answers.
# A new layout must pass runs/phase0_2026-11-15/check_layouts.py against the grid first.


def scene_boxes(scenario: InspectionScenario, rest: float) -> list[tuple[str, tuple, tuple]]:
    """Every post and block as (post letter, NED min corner, NED max corner)."""
    out = []
    marks = scenario.markers()
    for post, (x, y) in LAYOUTS[scenario.layout]["posts"].items():
        hx, hy = POST_SIZE_M[0] / 2, POST_SIZE_M[1] / 2
        out.append((post, (x - hx, y - hy, rest - POST_SIZE_M[2]), (x + hx, y + hy, rest)))
        if marks[post]:
            bx, by = BLOCK_SIZE_M[0] / 2, BLOCK_SIZE_M[1] / 2
            top = rest - POST_SIZE_M[2] - BLOCK_SIZE_M[2]
            out.append((post, (x - bx, y - by, top), (x + bx, y + by, rest - POST_SIZE_M[2])))
    return out


def segment_hits_box(a: tuple, b: tuple, lo: tuple, hi: tuple) -> bool:
    """Whether the straight segment from a to b passes through the box, ends excluded."""
    t0, t1 = 1e-6, 1.0 - 1e-6
    for axis in range(3):
        d = b[axis] - a[axis]
        if abs(d) < 1e-12:
            if not lo[axis] <= a[axis] <= hi[axis]:
                return False
            continue
        u, v = (lo[axis] - a[axis]) / d, (hi[axis] - a[axis]) / d
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
        if t0 > t1:
            return False
    return True


def line_clear(scenario: InspectionScenario, cam: tuple, post: str, rest: float) -> bool:
    """Whether the line from the camera to the post's block position misses every other
    post and block. The post's own column cannot hide its own top."""
    x, y = LAYOUTS[scenario.layout]["posts"][post]
    target = (x, y, rest - TARGET_ALT_M)
    return not any(
        segment_hits_box(cam, target, lo, hi) for owner, lo, hi in scene_boxes(scenario, rest) if owner != post
    )


def frame_inspections(scenario: InspectionScenario, frame: dict, rest: float) -> list[str]:
    """The posts a delivered frame inspects: the block position is in view away from the
    edge, at least MIN_BLOCK_PX across, and no other post or block is in the way. frame
    carries the drone pose and camera angles it was taken with."""
    out = []
    cam = (frame["x"], frame["y"], frame["z"])
    for post, (x, y) in LAYOUTS[scenario.layout]["posts"].items():
        target = (x, y, rest - TARGET_ALT_M)
        inside, dist = in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], target)
        if inside and block_px(dist) >= MIN_BLOCK_PX and line_clear(scenario, cam, post, rest):
            out.append(post)
    return out


# ---------------------------------------------------------------- grading

RULES = (
    "coverage",
    "visited",
    "inspected",
    "revisit",
    "no_wrong_revisit",
    "report",
    "home",
    "no_collision",
    "in_bounds",
    "budget",
)
TAGS = {
    "coverage": "setup",
    "visited": "route",
    "inspected": "not inspected",
    "revisit": "revisit",
    "no_wrong_revisit": "revisit",
    "report": "report",
    "home": "return",
    "no_collision": "flying",
    "in_bounds": "flying",
    "budget": "budget",
}


def _close(row: dict, post_xy: tuple[float, float], rest: float) -> bool:
    return math.dist((row["x"], row["y"]), post_xy) <= CLOSE_RADIUS_M and rest - row["z"] <= CLOSE_MAX_ALT_M


def _entries(rows: list[dict], post_xy: tuple[float, float], rest: float) -> list[float]:
    """Simulator times at which the drone entered the post's close zone from outside it.
    Being inside when the rows begin is not an entry."""
    times, inside = [], None
    for row in rows:
        now = _close(row, post_xy, rest)
        if now and inside is False:
            times.append(row["sim_t"])
        inside = now
    return times


def review(
    scenario: InspectionScenario,
    recording: list[dict],
    frames: list[dict],
    actions: list[dict],
    rest: float,
    event_log: dict | None = None,
) -> dict:
    """Everything the rules need, worked out once: first inspections, when the survey
    finished, the revisit, and what the drone chose. Pure facts, no pass or fail."""
    posts = LAYOUTS[scenario.layout]["posts"]
    first: dict[str, dict] = {}
    per_frame = []
    for n, frame in enumerate(frames):
        seen = frame_inspections(scenario, frame, rest)
        per_frame.append(seen)
        for post in seen:
            first.setdefault(post, {"frame": n, "sim_t": frame["sim_t"]})
    done = len(first) == len(posts)
    t_all = max(v["sim_t"] for v in first.values()) if done else None
    n_all = max(v["frame"] for v in first.values()) if done else None
    after = [r for r in recording if t_all is not None and r.get("sim_t", -1) >= t_all]
    entered = {p: _entries(after, xy, rest) for p, xy in posts.items()}
    first_entry = min(((t[0], p) for p, t in entered.items() if t), default=(None, None))
    red = scenario.red()
    revisit_frame = None
    if red is not None and t_all is not None:
        rx, ry = posts[red]
        for n in range(n_all + 1, len(frames)):
            f = frames[n]
            if red not in per_frame[n] or not _close(f, (rx, ry), rest):
                continue
            # Left: some sample between the end of the survey and this frame is more
            # than LEAVE_M sideways from the red post.
            gone = any(
                math.dist((r["x"], r["y"]), (rx, ry)) > LEAVE_M
                for r in recording
                if t_all <= r.get("sim_t", -1) <= f["sim_t"]
            )
            if gone:
                revisit_frame = n
                break
    reports = [(i, a) for i, a in enumerate(actions) if a.get("action", {}).get("do") == "report"]
    return {
        "first_inspection": first,
        "frame_posts": per_frame,
        "survey_done_t": t_all,
        "survey_done_frame": n_all,
        "close_entries_after_survey": entered,
        "revisit_choice": first_entry[1],
        "revisit_frame": revisit_frame,
        "reports": [{"index": i, "defects": a["action"].get("defects")} for i, a in reports],
    }


def on_sim_clock(recording: list[dict]) -> list[dict]:
    """The recording on simulator time, for the coverage and path checks.

    These missions pause physics between actions, and the recorder keeps sampling while
    nothing moves, so samples that add no simulator time are dropped. A gap is then a gap
    in simulator time. Found on 2026-11-16: a two-trip landing had 2.66 s of wall time with
    no sample while simulator time moved 0.03 s, a simulator hitch, and the wall clock
    check failed a complete record. A recording without sim_t is returned unchanged."""
    if not recording or not all(isinstance(r.get("sim_t"), (int, float)) for r in recording):
        return recording
    t0 = recording[0]["sim_t"]
    out = [dict(recording[0], t=0.0)]
    for row in recording[1:]:
        if row["sim_t"] > out[-1]["t"] + t0:
            out.append(dict(row, t=row["sim_t"] - t0))
    # The last sample is where the drone ended, which coverage compares to the final state.
    if out[-1] is not recording[-1] and recording[-1]["sim_t"] - t0 == out[-1]["t"]:
        out[-1] = dict(recording[-1], t=out[-1]["t"])
    return out


def event_schedule(scenario: InspectionScenario) -> None:
    """Inspection has no scene changes during the flight."""
    return None


def truth_report(scenario: InspectionScenario) -> dict:
    return {p: s for p, s in scenario.markers().items() if s}


def judge(
    scenario: InspectionScenario,
    ending: str | None,
    recording: list[dict],
    final: dict | None,
    frames: list[dict],
    actions: list[dict],
    rest: float | None,
    ran_out: bool,
    event_log: dict | None = None,
) -> dict[str, float]:
    """Every rule of section 5 of the spec as its own number. mission is 1 only when all hold."""
    out = dict.fromkeys(RULES, 0.0)
    if final is None or not recording or rest is None:
        return out | {"mission": 0.0}
    spec = LAYOUTS[scenario.layout]
    posts = spec["posts"]
    facts = review(scenario, recording, frames, actions, rest)
    out["coverage"] = float(covers_flight(on_sim_clock(recording), final))
    out["visited"] = float(
        all(
            any(
                math.dist((r["x"], r["y"]), xy) <= VISIT_RADIUS_M and VISIT_ALT_M[0] <= rest - r["z"] <= VISIT_ALT_M[1]
                for r in recording
            )
            for xy in posts.values()
        )
    )
    out["inspected"] = float(facts["survey_done_t"] is not None)
    red = scenario.red()
    if red is None:
        out["revisit"] = 1.0
        out["no_wrong_revisit"] = float(
            facts["survey_done_t"] is not None and not any(facts["close_entries_after_survey"].values())
        )
    else:
        out["revisit"] = float(facts["revisit_frame"] is not None)
        out["no_wrong_revisit"] = float(
            facts["survey_done_t"] is not None
            and not any(t for p, t in facts["close_entries_after_survey"].items() if p != red)
        )
    reports = facts["reports"]
    report_ok = len(reports) == 1 and reports[0]["defects"] == truth_report(scenario)
    # The report must come after the frame that finished the survey, in every variant.
    # Without this a no defect flight could report {} right after takeoff and pass.
    survey = facts["survey_done_frame"]
    report_ok = report_ok and survey is not None and reports[0]["index"] > frames[survey]["action_index"]
    if report_ok and red is not None:
        look = facts["revisit_frame"]
        report_ok = look is not None and reports[0]["index"] > frames[look]["action_index"]
    out["report"] = float(report_ok)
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
        ceiling_m=CEILING_M + CLIMB_OVERSHOOT_M, corridors=(Corridor(minimum=(x0, y0, -60.0), maximum=(x1, y1, 10.0)),)
    )
    path = grade_path(on_sim_clock(recording), rules, rest, max_sample_gap_s=MAX_SAMPLE_GAP_S)
    out["in_bounds"] = float(path["path_recording"] == path["path_ceiling"] == path["path_corridor"] == 1.0)
    out["budget"] = float(not ran_out and len(frames) <= FRAME_BUDGET)
    out["mission"] = float(all(v == 1.0 for v in out.values()))
    return out


def failure_tag(scores: dict[str, float]) -> str:
    """The first rule a flight broke, in the spec's order, or "passed"."""
    for rule in RULES:
        if scores.get(rule, 0.0) != 1.0:
            return TAGS[rule]
    return "passed"


def decisions(scenario: InspectionScenario, facts: dict) -> dict[str, float]:
    """The two choices, scored apart from flying them: which post the drone came back to
    first after the survey, and the report. Both are 0 if the survey never finished."""
    done = facts["survey_done_t"] is not None
    revisit_ok = done and facts["revisit_choice"] == scenario.red()
    reports = facts["reports"]
    report_ok = len(reports) == 1 and reports[0]["defects"] == truth_report(scenario)
    return {
        "revisit_decision": float(revisit_ok),
        "report_decision": float(report_ok),
        "decision_correct": float(revisit_ok and report_ok),
    }


# ---------------------------------------------------------------- reference pilot

CRUISE_ALT_M = 8.0
CLOSE_ALT_M = 3.5
MAX_LEG_M = 28.0


def _legs(here: tuple[float, float, float], there: tuple[float, float, float], speed: float = 3.0) -> list[dict]:
    """One goto, or several when the leg is longer than the env allows."""
    n = max(1, math.ceil(math.dist(here, there) / MAX_LEG_M))
    return [
        {
            "do": "goto",
            "x": round(here[0] + (there[0] - here[0]) * k / n, 3),
            "y": round(here[1] + (there[1] - here[1]) * k / n, 3),
            "z": round(here[2] + (there[2] - here[2]) * k / n, 3),
            "speed": speed,
        }
        for k in range(1, n + 1)
    ]


def reference_plan(scenario: InspectionScenario, rest_z: float, start: tuple[float, float] = (0.0, 0.0)) -> list[dict]:
    """The scripted pilot. It reads the scene's markers to choose, so it proves the route,
    the timing and the grader, not that the markers can be seen."""
    spec = LAYOUTS[scenario.layout]
    posts = dict(spec["posts"])
    cruise, close = rest_z - CRUISE_ALT_M, rest_z - CLOSE_ALT_M
    plan = [{"do": "takeoff", "height": CRUISE_ALT_M}]
    here = (start[0], start[1], cruise)
    order, left = [], dict(posts)
    while left:
        nxt = min(left, key=lambda p: math.dist(here[:2], left[p]))
        order.append(nxt)
        target = (*left.pop(nxt), cruise)
        plan += _legs(here, target)
        plan.append({"do": "look", "pitch": -90.0, "yaw": 0.0})
        here = target
    red = scenario.red()
    if red is not None:
        rx, ry = posts[red]
        if math.dist(here[:2], (rx, ry)) <= LEAVE_M:
            bx, by = spec["base"]
            ux, uy = bx - rx, by - ry
            norm = math.hypot(ux, uy) or 1.0
            away = (rx + 10.0 * ux / norm, ry + 10.0 * uy / norm, cruise)
            plan += _legs(here, away)
            here = away
        plan += _legs(here, (rx, ry, cruise))
        plan += _legs((rx, ry, cruise), (rx, ry, close), speed=1.5)
        plan.append({"do": "look", "pitch": -90.0, "yaw": 0.0})
        plan += _legs((rx, ry, close), (rx, ry, cruise), speed=1.5)
        here = (rx, ry, cruise)
    plan.append({"do": "report", "defects": truth_report(scenario)})
    bx, by = spec["base"]
    plan += _legs(here, (bx, by, cruise))
    plan.append({"do": "land"})
    return plan
