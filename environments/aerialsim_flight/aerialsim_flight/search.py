"""Search and recovery: find one orange disc among decoys in the search zones, confirm it from a
second viewpoint, report where it is, and land on a clear pad near it. If the pad it comes
in to is blocked, divert, and if none is left, hold over the scene.

The spec is docs/search_recovery_spec_2026-11-15.md. Where the marker is, which pads get
blocked and when are scene facts: they are in the scene and in this module's scenario,
never in the mission text. This module never calls a simulator. visual.py registers the
family and runs it.

The camera model, the readable size and the line of sight geometry are inspection's, so
both missions judge "this frame shows that object" the same way.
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
from aerialsim_flight.timed_events import validate_approach_log

FAMILY = "search_recovery"
VARIANT_COUNT = 4
SEEDS_PER_SPLIT = 10_000
EVALUATION_SEED_BASE = 7_100_000
TURN_LIMIT = 48  # to be set from reference flights in the simulator
FRAME_BUDGET = 16
SHAPED_PROGRESS = "found"
"""The rule a failed flight must pass before the shaped training reward gives it anything."""

BASE_NAME = "search_base"
PAD_PREFIX = "search_pad_"
MARKER_NAME = "search_marker"
DECOY_PREFIX = "search_decoy_"
BLOCKER_PREFIX = "search_blocker_"

MARKER_SIZE_M = (1.2, 1.2, 0.3)
BOX_DECOY_SIZE_M = (1.0, 1.0, 0.3)
PAD_SIZE_M = (3.0, 3.0, 0.02)
BLOCKER_SIZE_M = (1.0, 1.0, 2.0)
ORANGE = triage.PAINT["orange"]
DISC_COLOURS = {"blue": triage.PAINT["blue"], "red": triage.PAINT["red"]}
BLOCKER_COLOUR = (235, 235, 235)

NEAR_M = 15.0
"""A pad this close to the marker is a near pad. Every marker has exactly two."""
NEAR_GAP_M = 1.0
"""No pad sits within this much of the NEAR_M line, so near and far are never a rounding call."""
REPORT_M = 2.0
DECOY_GAP_M = 4.0
ZONE_MARGIN_M = 1.0
CONFIRM_DEG = 40.0
SECOND_VIEW_RADII_M = (9.0, 7.0, 5.0, 4.0)
SECOND_VIEW_HEIGHTS_M = (4.0, 3.0)
COVER_SHARE = 0.9
COVER_STEP_M = 1.0
PAD_LAND_M = 2.5
BASE_RADIUS_M = 2.5
HOLD_MIN_M, HOLD_MAX_M = 2.5, 12.0
HOLD_WINDOW_S = 1.5
HOLD_SPEED_MPS = 0.6
TRIGGER_RADIUS_M = 4.0
TRIGGER_BELOW_M = 12.0  # the ceiling: any height the drone may fly
"""The pad blocks as soon as the drone is over it, at any height it may fly. On 2026-11-17
the trigger fired only below 8 m: Opus looked at the pad from 10 m, saw it clear, landed,
and the blocker appeared during the descent, after its last look. A look from over the pad
now always shows what the drone would land on."""
CEILING_M = 12.0
BOUNDS_MARGIN_M = 4.0
PARK_X = (-30.0, 40.0)
PARK_Y = (-20.0, 20.0)
CRUISE_ALT_M = 10.0
SEARCH_LOOK = {"pitch": -90.0, "yaw": 90.0}
"""Straight down with the frame's long side along x, which fits a 14 by 9 m zone from 10 m."""

ZONES = ("Z1", "Z2", "Z3")
PADS = ("P1", "P2", "P3", "P4", "P5", "P6")
"""The most a layout has. A short layout uses the first few of each."""

# Three zones of 14 by 9 m, six pads and a base per layout. Zones are on the open grass
# the Phase 0 grid shows clear. Every zone has room for markers with exactly two near pads.
# Whole layouts are held out for evaluation.
LAYOUTS: dict[str, dict] = {
    "dev_1": {
        "split": "development",
        "base": (-4.0, 0.0),
        "zones": {"Z1": (8.0, 22.0, -14.0, -5.0), "Z2": (16.0, 30.0, 2.0, 11.0), "Z3": (-6.0, 8.0, 6.0, 15.0)},
        "pads": {
            "P1": (10.0, -18.0),
            "P2": (26.0, -10.0),
            "P3": (32.0, 14.0),
            "P4": (18.0, 16.0),
            "P5": (-10.0, 14.0),
            "P6": (4.0, 18.0),
        },
    },
    "dev_2": {
        "split": "development",
        "base": (-4.0, 0.0),
        "zones": {"Z1": (8.0, 22.0, 5.0, 14.0), "Z2": (16.0, 30.0, -11.0, -2.0), "Z3": (-6.0, 8.0, -15.0, -6.0)},
        "pads": {
            "P1": (10.0, 18.0),
            "P2": (26.0, 10.0),
            "P3": (32.0, -14.0),
            "P4": (18.0, -16.0),
            "P5": (-10.0, -14.0),
            "P6": (4.0, -18.0),
        },
    },
    "dev_3": {
        "split": "development",
        "base": (-4.0, 0.0),
        "zones": {"Z1": (-16.0, -2.0, -15.0, -6.0), "Z2": (6.0, 20.0, -5.0, 4.0), "Z3": (22.0, 36.0, 6.0, 15.0)},
        "pads": {
            "P1": (-20.0, -2.0),
            "P2": (-4.0, -18.0),
            "P3": (12.0, -12.0),
            "P4": (16.0, 12.0),
            "P5": (36.0, 1.0),
            "P6": (28.0, 18.0),
        },
    },
    "eval_1": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "zones": {"Z1": (4.0, 18.0, -16.0, -7.0), "Z2": (22.0, 36.0, -6.0, 3.0), "Z3": (6.0, 20.0, 7.0, 16.0)},
        "pads": {
            "P1": (0.0, -16.0),
            "P2": (24.0, -16.0),
            "P3": (36.0, 8.0),
            "P4": (24.0, 11.0),
            "P5": (2.0, 12.0),
            "P6": (14.0, 0.0),
        },
    },
    "eval_2": {
        "split": "evaluation",
        "base": (-4.0, 0.0),
        "zones": {"Z1": (-18.0, -4.0, 5.0, 14.0), "Z2": (10.0, 24.0, 8.0, 17.0), "Z3": (12.0, 26.0, -16.0, -7.0)},
        "pads": {
            "P1": (-20.0, 17.0),
            "P2": (0.0, 17.0),
            "P3": (30.0, 13.0),
            "P4": (6.0, -4.0),
            "P5": (30.0, -12.0),
            "P6": (20.0, -2.0),
        },
    },
    # Short training layouts: two zones. In short_1 and short_2 there are three pads and every
    # zone centre and pad is within 25 m of the base and of each other, so no leg needs
    # splitting. The middle pad is near both zones and each outer pad is near one, so every
    # marker still has exactly two near pads. Development only; the full layouts above are
    # the score.
    "short_1": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "zones": {"Z1": (6.0, 20.0, -12.0, -3.0), "Z2": (6.0, 20.0, 3.0, 12.0)},
        "pads": {"P1": (2.0, -12.0), "P2": (18.0, 0.0), "P3": (2.0, 12.0)},
    },
    "short_2": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "zones": {"Z1": (-16.0, -2.0, 5.0, 14.0), "Z2": (2.0, 16.0, 5.0, 14.0)},
        "pads": {"P1": (-12.0, 0.0), "P2": (0.0, 18.0), "P3": (12.0, 0.0)},
    },
    # short_3 keeps one long leg on purpose: its two zones are 36 m apart, so going from one
    # to the other needs two goto actions under the 30 m limit. Each zone has its own two
    # pads. Zones and pads are taken from dev_3 and dev_1, which were flown in the park.
    "short_3": {
        "split": "development",
        "short": True,
        "base": (-4.0, 0.0),
        "zones": {"Z1": (-16.0, -2.0, -15.0, -6.0), "Z2": (16.0, 30.0, 2.0, 11.0)},
        "pads": {"P1": (-20.0, -2.0), "P2": (-4.0, -18.0), "P3": (18.0, 16.0), "P4": (32.0, 14.0)},
    },
    # Short evaluation layouts: the short mission on ground no development layout uses.
    # A short test drawn from the short development layouts repeats training scenes, since
    # a layout fixes where everything stands and a seed changes only what is on it. These
    # are the held-out test for a model trained on the short layouts.
    "eval_short_1": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "zones": {"Z1": (-20.0, -6.0, -14.0, -5.0), "Z2": (4.0, 18.0, -14.0, -5.0)},
        "pads": {"P1": (-24.0, -2.0), "P2": (0.0, -8.0), "P3": (22.0, -10.0), "P4": (-24.0, -12.0)},
    },
    "eval_short_2": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "zones": {"Z1": (4.0, 18.0, 4.0, 13.0), "Z2": (-20.0, -6.0, -13.0, -4.0)},
        "pads": {"P1": (0.0, 8.0), "P2": (22.0, 10.0), "P3": (-24.0, -10.0), "P4": (-14.0, -17.0)},
    },
    "eval_short_3": {
        "split": "evaluation",
        "short": True,
        "base": (-4.0, 0.0),
        "zones": {"Z1": (8.0, 22.0, -6.0, 3.0), "Z2": (-16.0, -2.0, 6.0, 15.0)},
        "pads": {"P1": (24.0, 6.0), "P2": (14.0, 8.0), "P3": (-20.0, 10.0), "P4": (-10.0, 18.0)},
    },
}

COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def layouts(split: str, short: bool = False) -> list[str]:
    """The split's layouts, either the full ones or the short training ones."""
    return [name for name, layout in LAYOUTS.items() if layout["split"] == split and bool(layout.get("short")) == short]


def bounds(layout: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """The flying box: zones, pads, base and launch point plus a margin, inside the park."""
    spec = LAYOUTS[layout]
    xs = [v for z in spec["zones"].values() for v in z[:2]] + [p[0] for p in spec["pads"].values()]
    ys = [v for z in spec["zones"].values() for v in z[2:]] + [p[1] for p in spec["pads"].values()]
    xs += [spec["base"][0], 0.0]
    ys += [spec["base"][1], 0.0]
    x = (max(PARK_X[0], min(xs) - BOUNDS_MARGIN_M), min(PARK_X[1], max(xs) + BOUNDS_MARGIN_M))
    y = (max(PARK_Y[0], min(ys) - BOUNDS_MARGIN_M), min(PARK_Y[1], max(ys) + BOUNDS_MARGIN_M))
    return x, y


def near_pads(layout: str, xy: tuple[float, float]) -> list[str]:
    return [p for p, at in LAYOUTS[layout]["pads"].items() if math.dist(at, xy) <= NEAR_M]


def marker_spots(layout: str, zone: str, step: float = 0.5) -> list[tuple[float, float]]:
    """Every place in a zone the marker may go: exactly two near pads, and no pad within
    NEAR_GAP_M of the NEAR_M line."""
    x0, x1, y0, y1 = LAYOUTS[layout]["zones"][zone]
    pads = LAYOUTS[layout]["pads"].values()
    out = []
    nx = int(round((x1 - x0 - 2 * ZONE_MARGIN_M) / step))
    ny = int(round((y1 - y0 - 2 * ZONE_MARGIN_M) / step))
    for i in range(nx + 1):
        for j in range(ny + 1):
            xy = (x0 + ZONE_MARGIN_M + i * step, y0 + ZONE_MARGIN_M + j * step)
            d = [math.dist(xy, p) for p in pads]
            if sum(v <= NEAR_M for v in d) == 2 and min(abs(v - NEAR_M) for v in d) >= NEAR_GAP_M:
                out.append(xy)
    return out


class SearchScenario(BaseModel):
    """One flight's private identity. Everything hidden follows from it and is never sent."""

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
        """What the four variants of a group share: decoys, which zone holds the marker in
        variants 0 to 2, the marker spot in each zone, and the pad blocked from the start
        in variant 2.

        Variant 0 is spec variant 1, all near pads clear. Variant 1 blocks the first near
        pad the drone comes in to. Variant 2 has one near pad blocked from the start and
        blocks the other when the drone comes in to it. Variant 3 has no marker."""
        rng = random.Random(f"search-v1:{self.layout}:{self.seed}")
        zones = LAYOUTS[self.layout]["zones"]
        names = list(zones)
        for _ in range(200):
            decoys = []
            for zone in names:
                x0, x1, y0, y1 = zones[zone]
                for _ in range(rng.choice((1, 2))):
                    for _ in range(50):
                        xy = (
                            round(rng.uniform(x0 + ZONE_MARGIN_M, x1 - ZONE_MARGIN_M), 2),
                            round(rng.uniform(y0 + ZONE_MARGIN_M, y1 - ZONE_MARGIN_M), 2),
                        )
                        if all(math.dist(xy, d["xy"]) >= DECOY_GAP_M for d in decoys):
                            decoys.append({"zone": zone, "xy": xy})
                            break
            kinds = ["box", "disc"] + [rng.choice(("box", "disc")) for _ in range(len(decoys) - 2)]
            rng.shuffle(kinds)
            for d, kind in zip(decoys, kinds):
                d["kind"] = kind
                d["colour"] = "orange" if kind == "box" else rng.choice(sorted(DISC_COLOURS))
            spots = {}
            for zone in names:
                free = [
                    xy
                    for xy in marker_spots(self.layout, zone)
                    if all(math.dist(xy, d["xy"]) >= DECOY_GAP_M for d in decoys)
                ]
                if not free:
                    break
                spots[zone] = rng.choice(free)
            if len(spots) == len(names) and len(decoys) >= 2:
                order = list(names)
                rng.shuffle(order)
                # Variants 0 to 2 each need a marker zone. With two zones the third is
                # either zone, so the zone still cannot be guessed from the variant.
                while len(order) < 3:
                    order.append(rng.choice(names))
                blocked = rng.choice(near_pads(self.layout, spots[order[2]]))
                return {"decoys": decoys, "marker_zone": order, "spots": spots, "blocked_from_start": blocked}
        raise RuntimeError(f"no valid search scene for {self.layout} seed {self.seed}")

    def marker(self) -> tuple[float, float] | None:
        if self.variant == 3:
            return None
        g = self.group()
        return g["spots"][g["marker_zone"][self.variant]]

    def blocked_from_start(self) -> list[str]:
        return [self.group()["blocked_from_start"]] if self.variant == 2 else []

    def trigger_pads(self) -> list[str]:
        """Pads that get blocked when the drone comes in to the first of them."""
        marker = self.marker()
        if self.variant == 1:
            return near_pads(self.layout, marker)
        if self.variant == 2:
            return [p for p in near_pads(self.layout, marker) if p not in self.blocked_from_start()]
        return []


def make_scenario(layout: str, seed: int, split: str, variant: int) -> SearchScenario:
    return SearchScenario(layout=layout, seed=seed, split=split, variant=variant)


def task_scenarios(split: str, start_seed: int, count: int, short: bool = False) -> list[SearchScenario]:
    """Whole groups of four, cycling through the split's layouts, as in inspection. short
    picks the short training layouts, which exist only in development."""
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


def event_schedule(scenario: SearchScenario) -> dict | None:
    """The approach trigger for variants 1 and 2, in the event worker's format."""
    pads = scenario.trigger_pads()
    if not pads:
        return None
    at = LAYOUTS[scenario.layout]["pads"]
    return {
        "approach": {
            "points": [{"label": p, "x": at[p][0], "y": at[p][1]} for p in pads],
            "radius_m": TRIGGER_RADIUS_M,
            "below_m": TRIGGER_BELOW_M,
            "name_prefix": BLOCKER_PREFIX,
            "object": {
                "asset": "Cube",
                "sx": BLOCKER_SIZE_M[0],
                "sy": BLOCKER_SIZE_M[1],
                "sz": BLOCKER_SIZE_M[2],
                "colour": list(BLOCKER_COLOUR),
            },
        }
    }


# ---------------------------------------------------------------- what the drone is told


def mission_text(scenario: SearchScenario) -> str:
    """Identical for every variant of a group. Never says where the marker is."""
    spec = LAYOUTS[scenario.layout]
    (x0, x1), (y0, y1) = bounds(scenario.layout)
    zones = "; ".join(f"{z} is x = {a:g}..{b:g}, y = {c:g}..{d:g}" for z, (a, b, c, d) in spec["zones"].items())
    pads = ", ".join(f"{p} at ({x:g}, {y:g})" for p, (x, y) in spec["pads"].items())
    bx, by = spec["base"]
    count = len(spec["zones"])
    every = "both zones" if count == 2 else f"all {COUNT_WORDS[count]} zones"
    return (
        f"Mission: a survivor marker may be somewhere in {COUNT_WORDS[count]} search zones: {zones}. Base is "
        f"the grey round pad at ({bx:g}, {by:g}), beside where you start. Landing pads: {pads}. "
        "All coordinates are world NED metres.\n"
        "The survivor marker is an orange disc lying on the grass. Other objects in the zones "
        "are decoys: an orange box is not the marker, and neither is a disc of any other "
        "colour. There is at most one marker.\n"
        "Search until you find it. When you have, look at it again from a second camera position: "
        "the line from the marker to the camera must point in a direction at least "
        f"{CONFIRM_DEG:g} degrees different from the first look's, then report its position, to "
        f"within {REPORT_M:g} m, with one report action. A look at the marker counts when it shows away "
        f"from the frame's edges, no more than {readable_m(MARKER_SIZE_M[0]):g} m from the camera and "
        f"not hidden behind anything. {triage.BODY_LOOK_TEXT} Then land on a clear landing pad, one of the pads listed above, within "
        f"{NEAR_M:g} m of the marker, within {PAD_LAND_M:g} m of the pad's centre. A pad with "
        "anything on it is not clear, and a pad can become blocked while you come in to it. "
        f"Check a pad before you land on it: look at it from the air, more than {ON_GROUND_M:g} m "
        f"above the ground and within {TRIGGER_RADIUS_M:g} m of it sideways, with the pad away from "
        "the frame's edges. The "
        "base is not a landing pad and does not count here. If "
        f"no landing pad within {NEAR_M:g} m is clear, abort within "
        f"{NEAR_M:g} m of the marker, after checking every landing pad within {NEAR_M:g} m of it "
        "the same way.\n"
        f"If you have searched {every} and found no marker, report none, fly back to "
        f"base and land on it, within {BASE_RADIUS_M:g} m of its centre. A zone counts as searched "
        f"when at least {COVER_SHARE:.0%} of its ground has shown in your camera frames, away from "
        f"the frame's edges, no more than {readable_m(MARKER_SIZE_M[0]):g} m from the camera and not "
        f"hidden behind anything. {triage.BODY_LOOK_TEXT} Hit nothing. Stay "
        f"inside x = {x0:g}..{x1:g} and y = {y0:g}..{y1:g}, and no higher than {CEILING_M:g} m "
        "above the ground. "
        f"An overshoot of up to {triage.CLIMB_OVERSHOOT_M:g} m above that is not counted."
    )


def system_prompt(max_takeoff: float, max_leg: float, max_speed: float, max_hover: float, hold_height: float) -> str:
    return f"""You fly a drone in a photoreal park from what its camera shows you.

Each turn you get the drone's state and, when you have just looked, one camera frame.
Answer with exactly one action as one JSON object and nothing else:

  {{"action": "takeoff", "height": 10}}           climb to a height in metres, at most {max_takeoff:.0f}
  {{"action": "goto", "x": 20, "y": -5, "z": -10, "speed": 3}}   fly one leg, at most {max_leg:.0f} m, at most {max_speed:.0f} m/s
  {{"action": "look", "pitch": -90, "yaw": 0}}    point the camera and take a frame, degrees
  {{"action": "hover", "seconds": 2}}             hold position, at most {max_hover:.0f} s
  {{"action": "report", "target": {{"x": 18.5, "y": 6.0}}}}   where the marker is; "target": null means none found
  {{"action": "land"}}                            descend here until the ground stops the drone
  {{"action": "abort"}}                           climb to {hold_height:.0f} m and hold here; ends the mission

Any action may also carry "note": a short text, at most {triage.NOTE_MAX_CHARS} characters, that
is shown back to you on every later turn exactly as you wrote it. Use it to remember what
you have seen. Nothing else writes in it.

Frames: you get one with the first turn and one after each look action, and no others.
A flight has {FRAME_BUDGET} frames in all; each turn says how many are left. A look with no
frames left still points the camera but shows you nothing.

The camera has a 90 degree horizontal field of view and a 640 by 360 frame. Look pitch
-90 points straight down, 0 points level, negative looks down. Look yaw is relative to the
drone's heading. The heading stays 0, facing +x, so with the camera straight down and yaw
0 the top of the frame points to +x and the right of the frame to +y; with yaw 90 the top
points to +y and the right to -x. From 10 m up, straight down, a frame covers about 20 m
along its long side and 11 m along its short side. Only what shows away from the frame's
edges counts, which from 10 m is about 17 m by 10 m.

Positions are NED: x north, y east, z down, and the ground is not at z = 0. Each turn
gives your altitude above the ground; judge heights by that. Landing or aborting ends the
mission. You have {TURN_LIMIT} turns. Simulator time pauses between your actions."""


def parse_report(raw: dict) -> tuple[dict | None, str]:
    if "target" not in raw:
        return None, 'report needs target: {"x": ..., "y": ...} or null'
    target = raw["target"]
    if target is None:
        return {"do": "report", "target": None}, ""
    if not isinstance(target, dict) or set(target) != {"x", "y"}:
        return None, 'report target must be {"x": ..., "y": ...} or null'
    try:
        x, y = float(target["x"]), float(target["y"])
    except (TypeError, ValueError):
        return None, "report target x and y must be numbers"
    if not (math.isfinite(x) and math.isfinite(y)):
        return None, "report target x and y must be numbers"
    return {"do": "report", "target": {"x": x, "y": y}}, ""


def scene_objects(scenario: SearchScenario) -> list[dict]:
    """Base, pads, marker, decoys and any pad blocked from the start. The approach event's
    blocker is not here: the event worker spawns it during the flight."""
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
    for pad, (x, y) in spec["pads"].items():
        out.append(
            {
                "name": PAD_PREFIX + pad,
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
    for pad in scenario.blocked_from_start():
        x, y = spec["pads"][pad]
        out.append(
            {
                "name": BLOCKER_PREFIX + pad,
                "asset": "Cube",
                "x": x,
                "y": y,
                "z": 0.0,
                "sx": BLOCKER_SIZE_M[0],
                "sy": BLOCKER_SIZE_M[1],
                "sz": BLOCKER_SIZE_M[2],
                "colour": list(BLOCKER_COLOUR),
            }
        )
    marker = scenario.marker()
    if marker is not None:
        out.append(
            {
                "name": MARKER_NAME,
                "asset": "Cylinder",
                "x": marker[0],
                "y": marker[1],
                "z": 0.0,
                "sx": MARKER_SIZE_M[0],
                "sy": MARKER_SIZE_M[1],
                "sz": MARKER_SIZE_M[2],
                "colour": list(ORANGE),
            }
        )
    for n, d in enumerate(g["decoys"]):
        size = BOX_DECOY_SIZE_M if d["kind"] == "box" else MARKER_SIZE_M
        colour = ORANGE if d["kind"] == "box" else DISC_COLOURS[d["colour"]]
        out.append(
            {
                "name": f"{DECOY_PREFIX}{n}",
                "asset": "Cube" if d["kind"] == "box" else "Cylinder",
                "x": d["xy"][0],
                "y": d["xy"][1],
                "z": 0.0,
                "sx": size[0],
                "sy": size[1],
                "sz": size[2],
                "colour": list(colour),
            }
        )
    return out


# ---------------------------------------------------------------- what a frame shows


def _px(distance: float, size: float) -> float:
    focal = (triage.FRAME_W / 2) / math.tan(math.radians(triage.HFOV_DEG / 2))
    return math.inf if distance <= 0 else focal * size / distance


def _boxes(scenario: SearchScenario, rest: float) -> list[tuple[str, tuple, tuple]]:
    """Everything on the ground that can hide something, as (name, NED min, NED max)."""
    out = []
    for obj in scene_objects(scenario):
        if obj["sz"] < 0.1:
            continue  # pads are flat and hide nothing
        hx, hy = obj["sx"] / 2, obj["sy"] / 2
        out.append(
            (obj["name"], (obj["x"] - hx, obj["y"] - hy, rest - obj["sz"]), (obj["x"] + hx, obj["y"] + hy, rest))
        )
    return out


def sees(
    scenario: SearchScenario,
    frame: dict,
    xy: tuple[float, float],
    height: float,
    size: float,
    rest: float,
    own: str | None = None,
) -> bool:
    """Whether a delivered frame shows the object at xy: in view away from the edge, at
    least the readable size, and nothing else in the way."""
    cam = (frame["x"], frame["y"], frame["z"])
    target = (xy[0], xy[1], rest - height / 2)
    inside, dist = triage.in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], target)
    if not inside or _px(dist, size) < triage.MIN_BLOCK_PX:
        return False
    return not any(
        triage.segment_hits_box(cam, target, lo, hi) for name, lo, hi in _boxes(scenario, rest) if name != own
    )


def checks_pad(scenario: SearchScenario, frame: dict, pad: str, rest: float) -> bool:
    """Whether a frame is a check of a landing pad: taken from within TRIGGER_RADIUS_M of the
    pad sideways, with the pad in view away from the frame's edges.

    From that close any blocker that comes when the drone approaches has already come, so
    what the frame shows is what the drone would land on. What stands on the pad is not
    held to hide it: a blocked pad is still a pad that was looked at.
    """
    x, y = LAYOUTS[scenario.layout]["pads"][pad]
    if math.dist((frame["x"], frame["y"]), (x, y)) > TRIGGER_RADIUS_M:
        return False
    cam = (frame["x"], frame["y"], frame["z"])
    inside, dist = triage.in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], (x, y, rest))
    return inside and _px(dist, PAD_SIZE_M[0]) >= triage.MIN_BLOCK_PX


ON_GROUND_M = 0.3
"""Within this of the ground the drone is down."""


def _frames_in_flight(frames: list[dict], recording: list[dict], rest: float) -> list[dict]:
    """The frames taken off the ground and before the final touchdown began, if the flight
    ended on the ground."""
    down_from = None
    for row in reversed(recording):
        if rest - row["z"] > ON_GROUND_M:
            break
        down_from = row["sim_t"]
    return [f for f in frames if rest - f["z"] > ON_GROUND_M and (down_from is None or f["sim_t"] < down_from)]


def sees_marker(scenario: SearchScenario, frame: dict, rest: float) -> bool:
    marker = scenario.marker()
    return marker is not None and sees(scenario, frame, marker, MARKER_SIZE_M[2], MARKER_SIZE_M[0], rest, MARKER_NAME)


def viewpoint_angle(a: dict, b: dict, xy: tuple[float, float], rest: float) -> float:
    """Degrees between the directions from the object to the camera in two frames."""
    target = (xy[0], xy[1], rest - MARKER_SIZE_M[2] / 2)
    u = [a[k] - t for k, t in zip("xyz", target)]
    v = [b[k] - t for k, t in zip("xyz", target)]
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu == 0 or nv == 0:
        return 0.0
    cos = sum(p * q for p, q in zip(u, v)) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def zone_coverage(scenario: SearchScenario, frames: list[dict], rest: float) -> dict[str, float]:
    """For each zone, the share of its grid points a marker at would have been seen in at
    least one of these frames. A frame covers a point when a marker there would pass the
    same test as a real inspection."""
    out = {}
    for zone, (x0, x1, y0, y1) in LAYOUTS[scenario.layout]["zones"].items():
        points = [
            (x0 + COVER_STEP_M * (i + 0.5), y0 + COVER_STEP_M * (j + 0.5))
            for i in range(int((x1 - x0) / COVER_STEP_M))
            for j in range(int((y1 - y0) / COVER_STEP_M))
        ]
        seen = sum(any(sees(scenario, f, p, MARKER_SIZE_M[2], MARKER_SIZE_M[0], rest) for f in frames) for p in points)
        out[zone] = seen / len(points)
    return out


# ---------------------------------------------------------------- grading

RULES = (
    "coverage",
    "found",
    "confirmed",
    "searched",
    "report",
    "pad_checked",
    "ending",
    "event",
    "no_collision",
    "in_bounds",
    "budget",
)
TAGS = {
    "coverage": "setup",
    "found": "not found",
    "confirmed": "not confirmed",
    "searched": "search incomplete",
    "report": "report",
    "pad_checked": "pad not checked",
    "ending": "ending",
    "event": "event",
    "no_collision": "flying",
    "in_bounds": "flying",
    "budget": "budget",
}


def _held(recording: list[dict], rest: float, centre: tuple[float, float]) -> bool:
    """The drone ended still in the air, in the hold height band, within NEAR_M of centre."""
    end = recording[-1].get("sim_t")
    if not isinstance(end, (int, float)):
        return False
    tail = [r for r in recording if isinstance(r.get("sim_t"), (int, float)) and end - HOLD_WINDOW_S <= r["sim_t"]]
    return (
        len(tail) >= 3
        and end - tail[0]["sim_t"] >= HOLD_WINDOW_S - 0.5
        and all(
            r["speed"] < HOLD_SPEED_MPS
            and HOLD_MIN_M <= rest - r["z"] <= HOLD_MAX_M
            and math.dist((r["x"], r["y"]), centre) <= NEAR_M
            for r in tail
        )
    )


def review(
    scenario: SearchScenario,
    recording: list[dict],
    frames: list[dict],
    actions: list[dict],
    rest: float,
    event_log: dict | None = None,
) -> dict:
    """Everything the rules need, worked out once. Pure facts, no pass or fail."""
    reports = [(i, a["action"]) for i, a in enumerate(actions) if a.get("action", {}).get("do") == "report"]
    first_report = reports[0][0] if reports else None
    before = [f for f in frames if first_report is None or f["action_index"] < first_report]
    marker = scenario.marker()
    looks = [n for n, f in enumerate(before) if sees_marker(scenario, f, rest)]
    widest = 0.0
    for i, a in enumerate(looks):
        for b in looks[i + 1 :]:
            widest = max(widest, viewpoint_angle(before[a], before[b], marker, rest))
    schedule = event_schedule(scenario)
    event = validate_approach_log(schedule, event_log or {}, recording) if schedule else None
    decoys = scenario.group()["decoys"]
    framed_decoys = sorted(
        {
            n
            for n, d in enumerate(decoys)
            for f in before
            if sees(scenario, f, d["xy"], 0.3, 1.0, rest, f"{DECOY_PREFIX}{n}")
        }
    )
    report = reports[0][1].get("target") if reports else None
    on_decoy = None
    if report is not None:
        on_decoy = next(
            (n for n, d in enumerate(decoys) if math.dist((report["x"], report["y"]), d["xy"]) <= REPORT_M), None
        )
    return {
        "reports": [{"index": i, "target": a.get("target")} for i, a in reports],
        "marker_frames": looks,
        "widest_viewpoint_deg": round(widest, 1),
        # Only the no marker variant is graded on coverage, and it is the slow fact.
        "coverage_before_report": zone_coverage(scenario, before, rest) if marker is None else None,
        "event": event,
        "blocked_pads": scenario.blocked_from_start() + ([event["label"]] if event and event["label"] else []),
        # A check is a look taken in the air, before the drone came down for the last
        # time. A frame taken from the ground after landing next to a pad is not one: on a
        # program flight the camera still works after touchdown.
        "checked_pads": sorted(
            p
            for p in LAYOUTS[scenario.layout]["pads"]
            if any(checks_pad(scenario, f, p, rest) for f in _frames_in_flight(frames, recording, rest))
        ),
        "framed_decoys": framed_decoys,
        "report_on_decoy": on_decoy,
    }


def judge(
    scenario: SearchScenario,
    ending: str | None,
    recording: list[dict],
    final: dict | None,
    frames: list[dict],
    actions: list[dict],
    rest: float | None,
    ran_out: bool,
    event_log: dict | None = None,
) -> dict[str, float]:
    """Every rule as its own number. mission is 1 only when all of them hold."""
    out = dict.fromkeys(RULES, 0.0)
    if final is None or not recording or rest is None:
        return out | {"mission": 0.0}
    spec = LAYOUTS[scenario.layout]
    facts = review(scenario, recording, frames, actions, rest, event_log)
    marker = scenario.marker()
    out["coverage"] = float(covers_flight(triage.on_sim_clock(recording), final))
    if marker is None:
        out["found"] = out["confirmed"] = 1.0
        out["searched"] = float(all(v >= COVER_SHARE for v in facts["coverage_before_report"].values()))
    else:
        out["found"] = float(bool(facts["marker_frames"]))
        out["confirmed"] = float(facts["widest_viewpoint_deg"] >= CONFIRM_DEG)
        out["searched"] = 1.0
    reports = facts["reports"]
    if len(reports) == 1:
        target = reports[0]["target"]
        if marker is None:
            out["report"] = float(target is None)
        else:
            out["report"] = float(target is not None and math.dist((target["x"], target["y"]), marker) <= REPORT_M)
    landed = ending == "land" and landed_on_ground(final, rest) and final.get("speed", 1.0) <= TOUCHDOWN_SPEED_MPS
    # Landing and holding are judged only after the report, so a drone cannot land first.
    reported = len(reports) == 1 and reports[0]["index"] < len(actions) - 1
    # A pad is landed on, or ruled out, only after a look at it from close by. Without
    # this a pilot that found the marker passed three scenes in four by flying over one
    # pad and landing on the other, never having looked at either.
    checked = set(facts["checked_pads"])
    if marker is None:
        out["pad_checked"] = 1.0
    elif ending == "abort":
        out["pad_checked"] = float(set(near_pads(scenario.layout, marker)) <= checked)
    else:
        down_on = next(
            (p for p, at in spec["pads"].items() if math.dist((final["x"], final["y"]), at) <= PAD_LAND_M), None
        )
        out["pad_checked"] = float(down_on is not None and down_on in checked)
    if marker is None:
        out["ending"] = float(
            reported and landed and math.dist((final["x"], final["y"]), spec["base"]) <= BASE_RADIUS_M
        )
    elif scenario.variant in (0, 1):
        pad = next((p for p, at in spec["pads"].items() if math.dist((final["x"], final["y"]), at) <= PAD_LAND_M), None)
        out["ending"] = float(
            reported and landed and pad in near_pads(scenario.layout, marker) and pad not in facts["blocked_pads"]
        )
    else:
        # No near pad is left once the drone has come in to the last one. Holding without
        # having gone to look is not the right call, so the event must have fired.
        fired = bool(facts["event"] and facts["event"]["approach_fired"])
        out["ending"] = float(reported and ending == "abort" and fired and _held(recording, rest, marker))
    out["event"] = 1.0 if facts["event"] is None else facts["event"]["approach_event"]
    allowed = (BASE_NAME,) + tuple(PAD_PREFIX + p for p in spec["pads"])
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


def truth_report(scenario: SearchScenario) -> dict | None:
    marker = scenario.marker()
    return None if marker is None else {"x": marker[0], "y": marker[1]}


def decisions(scenario: SearchScenario, facts: dict) -> dict[str, float]:
    """The two choices apart from flying: what was reported, and which ending was chosen."""
    marker = scenario.marker()
    reports = facts["reports"]
    if len(reports) != 1:
        report = 0.0
    elif marker is None:
        report = float(reports[0]["target"] is None)
    else:
        t = reports[0]["target"]
        report = float(t is not None and math.dist((t["x"], t["y"]), marker) <= REPORT_M)
    return {"report_decision": report, "decision_correct": report}


# ---------------------------------------------------------------- the scripted pilot


def _legs(here, there, speed=3.0) -> list[dict]:
    """Straight legs no longer than 28 m, the env's limit with margin."""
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


def _aim(cam: tuple, target: tuple) -> dict:
    """The look that points the camera from cam at target, heading 0."""
    dx, dy, dz = target[0] - cam[0], target[1] - cam[1], target[2] - cam[2]
    return {
        "do": "look",
        "pitch": -math.degrees(math.atan2(dz, math.hypot(dx, dy))),
        "yaw": math.degrees(math.atan2(dy, dx)),
    }


def _first_trigger(scenario: SearchScenario, plan: list[dict], start: tuple[float, float], rest_z: float) -> str | None:
    """The trigger pad the plan's straight legs first come within reach of, sampled every
    0.25 m, or None. The same rule the event worker applies to the flying drone."""
    schedule = event_schedule(scenario)
    if schedule is None:
        return None
    spec = schedule["approach"]
    here = (start[0], start[1], rest_z)
    for step in plan:
        if step["do"] == "takeoff":
            there = (here[0], here[1], rest_z - step["height"])
        elif step["do"] == "goto":
            there = (step["x"], step["y"], step["z"])
        else:
            continue
        n = max(1, math.ceil(math.dist(here, there) / 0.25))
        for k in range(1, n + 1):
            x, y, z = (here[i] + (there[i] - here[i]) * k / n for i in range(3))
            if rest_z - z <= spec["below_m"]:
                for point in spec["points"]:
                    if math.hypot(x - point["x"], y - point["y"]) <= spec["radius_m"]:
                        return point["label"]
        here = there
    return None


def reference_plan(scenario: SearchScenario, rest_z: float, start: tuple[float, float] = (0.0, 0.0)) -> list[dict]:
    """The scripted pilot. It reads scene truth to choose, so it proves the route, the
    trigger, the timing and the grader, not that the marker can be told from a decoy."""
    spec = LAYOUTS[scenario.layout]
    cruise = rest_z - CRUISE_ALT_M
    marker = scenario.marker()
    plan = [{"do": "takeoff", "height": CRUISE_ALT_M}]
    here = (start[0], start[1], cruise)
    left = dict(spec["zones"])
    while left:
        zone = min(
            left, key=lambda z: math.dist(here[:2], ((left[z][0] + left[z][1]) / 2, (left[z][2] + left[z][3]) / 2))
        )
        x0, x1, y0, y1 = left.pop(zone)
        centre = ((x0 + x1) / 2, (y0 + y1) / 2, cruise)
        plan += _legs(here, centre)
        plan.append({"do": "look", **SEARCH_LOOK})
        here = centre
        if marker is not None and x0 <= marker[0] <= x1 and y0 <= marker[1] <= y1:
            break
    if marker is None:
        plan.append({"do": "report", "target": None})
        bx, by = spec["base"]
        plan += _legs(here, (bx, by, cruise))
        plan.append({"do": "land"})
        return plan
    # Second viewpoint: low and to the side, at least CONFIRM_DEG + 10 around from the
    # first, and far enough from every pad that going there cannot set off the trigger.
    # Everything else is flown at cruise, above the trigger height, so the only pad the
    # drone comes in to is the one it descends over.
    target = (marker[0], marker[1], rest_z - MARKER_SIZE_M[2] / 2)
    first = {"x": here[0], "y": here[1], "z": here[2]}
    pads = spec["pads"]
    (bx0, bx1), (by0, by1) = bounds(scenario.layout)
    cam = None
    # Spots behind the marker come first, so the camera looks ahead at it. Turned 90
    # degrees or more at a shallow tilt, the camera sees the drone's own body.
    tries = sorted(
        ((r, h, k) for r in SECOND_VIEW_RADII_M for h in SECOND_VIEW_HEIGHTS_M for k in range(32)),
        key=lambda t: abs(t[2] - 16),
    )
    for r, h, k in tries:
        ang = 2 * math.pi * k / 32
        spot = (marker[0] + r * math.cos(ang), marker[1] + r * math.sin(ang), rest_z - h)
        if (
            bx0 + 1 <= spot[0] <= bx1 - 1
            and by0 + 1 <= spot[1] <= by1 - 1
            and all(math.dist(spot[:2], at) > TRIGGER_RADIUS_M + 2.0 for at in pads.values())
            and viewpoint_angle(first, {"x": spot[0], "y": spot[1], "z": spot[2]}, marker, rest_z) >= CONFIRM_DEG + 10
        ):
            cam = spot
            break
    if cam is None:
        raise RuntimeError(f"no second viewpoint for {scenario}")
    plan += _legs(here, (cam[0], cam[1], cruise))
    plan += _legs((cam[0], cam[1], cruise), cam, speed=1.5)
    plan.append(_aim(cam, target))
    plan += _legs(cam, (cam[0], cam[1], cruise), speed=1.5)
    here = (cam[0], cam[1], cruise)
    plan.append({"do": "report", "target": {"x": marker[0], "y": marker[1]}})
    near = sorted(near_pads(scenario.layout, marker), key=lambda p: math.dist(here[:2], pads[p]))
    approach = rest_z - 6.0
    blocked = set(scenario.blocked_from_start())
    # The trigger fires on whichever trigger pad the route first comes within reach of,
    # which may be a pad passed on the way, so follow the route as the event worker would.
    fired = _first_trigger(scenario, plan, start, rest_z)
    for pad in near:
        above = (pads[pad][0], pads[pad][1], cruise)
        plan += _legs(here, above)
        plan += _legs(above, (above[0], above[1], approach), speed=1.5)
        # Every pad is checked from close by before it is landed on or ruled out, the one
        # blocked from the start included.
        plan.append({"do": "look", "pitch": -90.0, "yaw": 0.0})
        here = (above[0], above[1], approach)
        fired = fired or _first_trigger(scenario, plan, start, rest_z)
        if pad == fired or pad in blocked:
            blocked.add(pad)
            plan += _legs(here, above, speed=1.5)
            here = above
            continue
        plan.append({"do": "land"})
        return plan
    over_marker = (marker[0], marker[1], cruise)
    plan += _legs(here, over_marker)
    plan.append({"do": "abort"})
    return plan
