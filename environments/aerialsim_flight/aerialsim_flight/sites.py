"""Places in City Park a mission can be flown, and the arithmetic to fly it there.

A mission is written in its own coordinates: the drone starts at (0, 0) facing +x, and
the pads, the route and the looks are all given from there. A site is a place in the park
where that whole layout fits on clear ground. Flying a mission at a site means starting
the drone at the site's origin and adding that origin to every position sent to the
simulator, and taking it off every position read back. Nothing else changes: the mission
text, the scripted pilot and the grader all keep working in the mission's coordinates.

This module never calls a simulator.

Where the sites come from. Each rectangle was found clear in the saved survey
(runs/park_areas_2026-12-02) and then visited: the drone landed at the middle and near
each corner, took off again from each, and flew the long middle line 3 m up
(runs/stage_b_2026-12-02/RESULTS2.md). Only flat, open rectangles are listed.

The two pitch sites are different parts of one football field, about 105 m by 72 m with
the launch point on its centre spot. The training part is the half with x above 0 and the
test part the half with x below 0, further out in y. The ground looks the same in both;
the lines painted on it differ. So the pitch test site is a new position, not a new place.

Since 2026-12-07 a pitch site is the whole half of the field that was flown, not a
rectangle just larger than the mission, and the five long missions have the whole flown
pitch (runs/stage_h_2026-12-04/RESULTS.md).

The lawn is test ground only. It is the one ground in the park that looks unlike the
pitch. A test result is to be reported per site: the pitch as "new position, same field"
and the lawn as "new ground".
"""

from __future__ import annotations

import random

FOOTPRINT_X = (-2.0, 26.0)
FOOTPRINT_Y = (-6.0, 6.0)
"""The ground a mission may use, in its own coordinates. The same limits the mission
text gives the pilot. Two families need more and have their own, below."""

FOOTPRINTS = {
    # The course runs to x = 38: the limits its mission text gives.
    "patrol_route": ((-2.0, 38.0), (-6.0, 6.0)),
    # The marker's centre can be 6 m to either side and as far as x = 24, and a landing
    # within 2.5 m of it passes. So this holds every landing the grader accepts, not only
    # the marker. At a site the text gives these limits and a goto outside them is refused.
    "find_pad": ((-2.0, 26.5), (-8.5, 8.5)),
    # The wall reaches 12 m to one side, and the furthest drawn pad's landing circle
    # ends at x = 28. The same numbers as obstacle_bypass.BOX.
    "obstacle_bypass": ((-2.0, 28.0), (-12.0, 12.0)),
}

AREAS = {
    # land_or_hold, drawn pads only. A flight that refuses a blocked pad passes when it
    # ends within 15 m of the pad, so the area is every point within 15 m of any pad the
    # draw can make. It comes from the limits of the draw, not from a sample of seeds.
    # Pads at x 12 to 22 and y -6 to 6.
    None: ((-3.0, 37.0), (-21.0, 21.0)),
    # Setting close: pads 5 to 7 m out, 10 to 50 degrees to one side, rounded to 0.1 m.
    "close": ((-11.8, 22.0), (-20.4, 20.4)),
}
"""Where a land_or_hold pilot may fly at a site. The text gives these limits and a goto
outside them is refused."""
STRIP_M = 2.5
"""land_or_hold's footprint is its area with this much checked ground added all round,
for a drone that stops a little past a goto."""

START_OFFSET_M = {"find_pad": (1.5, 1.0)}
"""find_pad does not start at its (0, 0): its launch point is up to this far from it in
x and in y. At a site the drone is placed at the origin plus that same offset, so the
mission is the one flown from the launch point, moved."""

STANDARD = ("alternate_pad", "go_around", "patrol_inspection", "compound", "approach_check")
LARGE = ("patrol_route", "find_pad")
SITE_FAMILIES = STANDARD + LARGE
"""Families that can be flown away from the launch point. A family is listed only when
everything it puts on the ground fits its footprint, its text is one text_at_site knows,
and its timed events go through the event worker, which is given the site origin
(timed_events.py). tests/test_sites.py checks all three for every family here.

The seven were flown with the scripted pilot, every outcome, at the sites as they were
until 2026-12-07: rectangles 2 m larger than the mission, all inside today's
(runs/site_trial_lawn_test_2026-12-04, 108 of 108). They have not been flown at the
larger rectangles yet."""

LONG = ("inspection_triage", "search_recovery", "multi_stop_delivery", "changed_orders", "two_trip")
"""The five long missions. Each layout has its own flying box, from the mission's own
bounds(), and that box is its footprint. Only the football field holds them, so training
and test share that ground: they differ by layout and by where on the pitch they start.
No long mission has been flown away from the launch point yet."""
PITCH_ONLY = ("land_or_hold", "obstacle_bypass")
"""Placed on the two pitch halves since 2026-12-08, and not on the lawn, which is too
narrow for them. land_or_hold only with drawn pads: its old pads need 0.05 m more than a
half has. Neither has been flown away from the launch point."""
PLACED_FAMILIES = SITE_FAMILIES + LONG + PITCH_ONLY
"""Every family that can be flown away from the launch point."""
LONG_SPLIT_GAP_M = 2.0
"""A long mission's start may sit anywhere its box fits on the pitch, on its split's side
of the line y = 0 through the centre spot: training starts at y below minus half this,
test at y above plus half this. So no test flight starts within this distance of where
any training flight starts, whatever the layouts."""

# What the mission and system text say about coordinates, and what they say at a site.
# Only x and y are measured from the start. z is not moved and is not a height: on the
# lawn the ground is at z = 1.85, so a goto at z = -2 is about 3.85 m above it.
_TEXT_AT_SITE = {
    # The five long missions. Their system text already says the ground is not at z = 0
    # and to judge height by the altitude in the state.
    "All coordinates are world NED metres.": (
        "All x and y coordinates are in metres measured from your start point, x north and y east."
    ),
    "All coordinates below are world NED metres.": (
        "All coordinates below are in metres. x and y are measured from your start point, "
        "x north and y east. z is not: it is the NED vertical coordinate, down is positive, "
        "and the ground is not at z = 0. Use the altitude in your state for height above ground."
    ),
    "goto uses world NED.": (
        "goto x and y are measured from your start point, x north and y east; z is the NED "
        "vertical coordinate, not height above ground."
    ),
    # find_pad's two. Its drone does not start at (0, 0), so its text cannot say x and y
    # are measured from the start point.
    "Heading is world NED: 0 faces +x,": "Heading is a compass heading: 0 faces +x, north,",
    "Goto coordinates remain world NED.": (
        "Goto x and y are in the same coordinates as the position in your state, x north "
        "and y east. z is the NED vertical coordinate, not height above ground. "
        "Stay inside the search area, x between {x0:g} and {x1:g} and y between {y0:g} and "
        "{y1:g}: the marker is inside it, and a goto to a point outside it is refused."
    ),
    # obstacle_bypass: its mission text, and its system text, which breaks the line.
    "Checkpoint coordinates are world NED metres;": (
        "Checkpoint x and y are in metres measured from your start point, x north and y east; "
        "z is the NED vertical coordinate, not height above ground;"
    ),
    "while goto coordinates use world\nNED.": (
        "while goto x and y are measured from your start point, x north and y east."
    ),
    # land_or_hold. This line is in every short mission's system text, so it is changed
    # only when asked for by name: see text_at_site.
}
LAND_OR_HOLD_AT_SITE = (
    "Positions are NED: x north, y east, z down.",
    "Positions are in metres: x north and y east, both measured from your start point, and z down.",
)

_AREA = FOOTPRINTS["find_pad"]
_TEXT_AT_SITE["Goto coordinates remain world NED."] = _TEXT_AT_SITE["Goto coordinates remain world NED."].format(
    x0=_AREA[0][0], x1=_AREA[0][1], y0=_AREA[1][0], y1=_AREA[1][1]
)

PITCH_X = (-48.0, 48.0)
PITCH_Y = (-32.0, 32.0)
"""The part of the football field that was flown on 2026-12-04, inside its painted lines
(runs/stage_h_2026-12-04/RESULTS.md): lines 8 to 12 m apart across the inside and lines
1.0, 2.0 and 2.5 m outside each edge, at 1.5, 3 and 8 m up, 80 landings, no touch the
simulator reported, the ground within 0.02 m of the launch ground. The launch point is
its centre spot."""
_TRAINING_HALF = {"surface": "pitch", "x": (1.0, PITCH_X[1]), "y": PITCH_Y, "ground_lower_m": 0.02}
_TEST_HALF = {"surface": "pitch", "x": (PITCH_X[0], -1.0), "y": PITCH_Y, "ground_lower_m": 0.02}
# 4 m off the far end and 2 m off the low side of the rectangle first visited: a path
# with a lamp post passes 1 m from that corner. 1 m added on the high side, visited in
# the sixth pass (runs/stage_b_2026-12-02/RESULTS6.md).
_LAWN = {"surface": "lawn", "x": (-176.0, -136.0), "y": (12.0, 29.0), "ground_lower_m": 0.07}

SITES = {
    # name: the split that may use it, the families it is for, what the ground is, and
    # the rectangle in world coordinates. ground_lower_m is how far the ground sits below
    # the launch point's ground, the largest of the landings.
    #
    # Training has the half of the pitch with x above 1. Test has the half with x below
    # -1 and the lawn. The lawn is the only ground in the park that looks unlike the
    # pitch, so a model trained on the pitch meets it new. A test result names its site,
    # so "new position on the pitch" and "new ground, the lawn" are reported apart.
    #
    # Until 2026-12-07 each of these was a rectangle 2 m larger than the mission, which
    # gave nine places a mission could start. The rectangles are now as large as the
    # ground that was flown. The six names are kept: saved flights carry them. The
    # standard and large name of one ground are the same rectangle.
    "pitch_1": {"split": "development", "families": STANDARD, **_TRAINING_HALF},
    "pitch_1_large": {"split": "development", "families": LARGE + PITCH_ONLY, **_TRAINING_HALF},
    "pitch_3": {"split": "evaluation", "families": STANDARD, **_TEST_HALF},
    "pitch_3_large": {"split": "evaluation", "families": LARGE + PITCH_ONLY, **_TEST_HALF},
    "lawn_10": {"split": "evaluation", "families": STANDARD, **_LAWN},
    # patrol_route left the lawn on 2026-12-08: its box is as long as the rectangle, so
    # there was no checked ground beyond its far end.
    "lawn_10_large": {"split": "evaluation", "families": ("find_pad",), **_LAWN},
    # The long missions: the whole flown pitch, for both splits. See LONG.
    "pitch_long_training": {
        "split": "development",
        "families": LONG,
        "surface": "pitch",
        "x": PITCH_X,
        "y": PITCH_Y,
        "ground_lower_m": 0.02,
    },
    "pitch_long_test": {
        "split": "evaluation",
        "families": LONG,
        "surface": "pitch",
        "x": PITCH_X,
        "y": PITCH_Y,
        "ground_lower_m": 0.02,
    },
}


def _long_module(family: str):
    from aerialsim_flight import delivery, inspection, orders, search, twotrip

    return dict(zip(LONG, (inspection, search, delivery, orders, twotrip)))[family]


def long_layouts(family: str) -> list[str]:
    return sorted(_long_module(family).LAYOUTS)


def footprint(family: str, layout: str | None = None) -> tuple[tuple[float, float], tuple[float, float]]:
    """The ground a mission may use, in its own coordinates. A long mission's is the
    flying box of one layout, so it needs the layout's name."""
    if family in LONG:
        if layout is None:
            raise ValueError(f"{family} has a footprint for each layout: name the layout")
        return _long_module(family).bounds(layout)
    if family == "land_or_hold":
        (x0, x1), (y0, y1) = area(family, layout)
        return (x0 - STRIP_M, x1 + STRIP_M), (y0 - STRIP_M, y1 + STRIP_M)
    return FOOTPRINTS.get(family, (FOOTPRINT_X, FOOTPRINT_Y))


def area(family: str, layout: str | None = None):
    """Where a pilot with no route rules may fly at a site, or None for a family that
    has route rules. For land_or_hold the layout is its setting."""
    if family == "land_or_hold":
        return AREAS["close" if layout == "close" else None]
    return FOOTPRINTS["find_pad"] if family == "find_pad" else None


def sites_for(family: str, split: str | None = None) -> list[str]:
    """The sites a family may fly at, in name order."""
    return sorted(
        name for name, site in SITES.items() if family in site["families"] and (split is None or site["split"] == split)
    )


def origin_box(
    name: str, family: str = STANDARD[0], layout: str | None = None, box=None
) -> tuple[float, float, float, float]:
    """Where a mission's origin may sit so its whole footprint stays inside the site's
    rectangle: x low, x high, y low, y high, in world coordinates. box is the footprint of
    one drawn course, which can be larger than the family's fixed one."""
    site = SITES[name]
    if family not in site["families"]:
        raise ValueError(f"site {name} is not for {family}")
    (x0, x1), (y0, y1) = site["x"], site["y"]
    (fx0, fx1), (fy0, fy1) = box if box is not None else footprint(family, layout)
    box = (round(x0 - fx0, 3), round(x1 - fx1, 3), round(y0 - fy0, 3), round(y1 - fy1, 3))
    if box[0] > box[1] or box[2] > box[3]:
        raise ValueError(f"site {name} is too small for {family}")
    return box


def split_box(name: str, family: str, layout: str) -> tuple[float, float, float, float]:
    """A long mission's origin box cut to its split's side of the pitch. See
    LONG_SPLIT_GAP_M."""
    x0, x1, y0, y1 = origin_box(name, family, layout)
    half = LONG_SPLIT_GAP_M / 2
    box = (x0, x1, y0, min(y1, -half)) if SITES[name]["split"] == "development" else (x0, x1, max(y0, half), y1)
    if box[2] > box[3]:
        raise ValueError(f"{family} {layout} has no room on its side of {name}")
    return box


def start_boxes() -> list[list[float]]:
    """Where the launch placement accepts a start away from the launch point: every
    site's origin box, widened for a family that starts off its origin. Nowhere else."""
    boxes = []
    for name in sorted(SITES):
        for family in SITES[name]["families"]:
            if family == "land_or_hold":
                for setting in AREAS:
                    box = list(origin_box(name, family, setting))
                    if box not in boxes:
                        boxes.append(box)
                continue
            if family in LONG:
                # One box for the family: the widest any of its layouts allows. A long
                # mission starts at its origin, and each layout is held to its own box
                # when the task is made.
                each = [split_box(name, family, layout) for layout in long_layouts(family)]
                box = [
                    min(b[0] for b in each),
                    max(b[1] for b in each),
                    min(b[2] for b in each),
                    max(b[3] for b in each),
                ]
            else:
                x0, x1, y0, y1 = origin_box(name, family)
                dx, dy = START_OFFSET_M.get(family, (0.0, 0.0))
                box = [x0 - dx, x1 + dx, y0 - dy, y1 + dy]
            if box not in boxes:
                boxes.append(box)
    return boxes


def inside(name: str, origin, family: str = STANDARD[0], layout: str | None = None) -> bool:
    x0, x1, y0, y1 = split_box(name, family, layout) if family in LONG else origin_box(name, family, layout)
    return x0 - 1e-9 <= origin[0] <= x1 + 1e-9 and y0 - 1e-9 <= origin[1] <= y1 + 1e-9


def launch_point(origin, start) -> list[float]:
    """Where the drone is placed for a flight at a site: the origin, plus the mission's
    own start when it has one."""
    if start is None:
        return list(origin)
    return [round(origin[0] + start[0], 3), round(origin[1] + start[1], 3)]


def goto_refusal(family: str, action: dict, layout: str | None = None) -> str | None:
    """Why a goto at a site is refused, or None. Only for a family whose text gives no
    route rules: without this its pilot could fly off the ground that was visited. The
    limits are in its text at a site, so the refusal tells the pilot nothing new."""
    limits = area(family, layout)
    if limits is None or action.get("do") != "goto":
        return None
    (x0, x1), (y0, y1) = limits
    if x0 <= action["x"] <= x1 and y0 <= action["y"] <= y1:
        return None
    what = "search area" if family == "find_pad" else "mission area"
    return f"goto is outside the {what}: keep x between {x0:g} and {x1:g} and y between {y0:g} and {y1:g}"


def area_text(family: str, layout: str | None = None) -> str:
    """The sentence that gives a land_or_hold pilot its limits at a site."""
    (x0, x1), (y0, y1) = area(family, layout)
    return (
        f" Stay inside the mission area, x between {x0:g} and {x1:g} and y between {y0:g} and "
        f"{y1:g}: a goto to a point outside it is refused."
    )


def site_name(family: str, seed: int, split: str) -> str:
    """The site of one scene group. It does not depend on the course, so a drawn course
    can ask what ground it will stand on before it is drawn."""
    names = sites_for(family, split)
    if not names:
        raise ValueError(f"no site is registered for {family} in {split}")
    return names[seed % len(names)]


def site_for(family: str, seed: int, split: str, layout: str | None = None, box=None) -> tuple[str, list[float]]:
    """The site and origin of one scene group. Every variant of a seed gets the same
    place, so the scenes of a group still differ only in what is hidden. A long mission
    names its layout: the place is drawn for the layout and seed together. box is the
    footprint of a drawn course."""
    name = site_name(family, seed, split)
    if family in LONG:
        rng = random.Random(f"site-v1:{family}:{split}:{layout}:{seed}")
        x0, x1, y0, y1 = split_box(name, family, layout)
    else:
        rng = random.Random(f"site-v1:{family}:{split}:{seed}")
        x0, x1, y0, y1 = origin_box(name, family, layout, box=box)
    return name, [round(rng.uniform(x0, x1), 1), round(rng.uniform(y0, y1), 1)]


def text_at_site(text: str, land_or_hold: bool = False) -> str:
    """Mission or system text for a flight at a site. Away from the launch point the x
    and y a pilot is given are not world coordinates, so the text must not say they are.
    Text with nothing to change is an error: a prompt this does not know would keep the
    wrong wording without anyone noticing."""
    found = [old for old in _TEXT_AT_SITE if old in text]
    if not found and not land_or_hold:
        raise ValueError("this text has no coordinate wording to change for a site")
    for old in found:
        text = text.replace(old, _TEXT_AT_SITE[old])
    if land_or_hold:
        if LAND_OR_HOLD_AT_SITE[0] not in text:
            raise ValueError("this text has no coordinate wording to change for a site")
        text = text.replace(*LAND_OR_HOLD_AT_SITE)
    if "world NED" in text:
        raise ValueError("this text still calls its coordinates world coordinates")
    return text


def spec_to_world(spec: dict, origin) -> dict:
    """A controller request with its positions moved to the simulator's coordinates. The
    request is copied: the caller's objects keep the mission's coordinates."""
    if origin is None:
        return spec
    out = dict(spec)
    if spec.get("do") == "goto":
        out["x"], out["y"] = spec["x"] + origin[0], spec["y"] + origin[1]
    if spec.get("spawn"):
        out["spawn"] = [{**obj, "x": obj["x"] + origin[0], "y": obj["y"] + origin[1]} for obj in spec["spawn"]]
    return out


def state_to_local(state: dict | None, origin) -> dict | None:
    if origin is None or not state or "x" not in state or "y" not in state:
        return state
    return {**state, "x": state["x"] - origin[0], "y": state["y"] - origin[1]}


def reply_to_local(reply: dict, origin) -> dict:
    """A controller reply with the drone's position back in the mission's coordinates."""
    if origin is None or "state" not in reply:
        return reply
    return {**reply, "state": state_to_local(reply["state"], origin)}


def recording_to_local(rows: list[dict], origin) -> list[dict]:
    if origin is None:
        return rows
    return [state_to_local(row, origin) for row in rows]
