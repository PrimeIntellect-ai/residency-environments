"""Seeded visual decisions, public routes and replay checks for families 4–8.

Scene facts stay private. Every conditional route is explained in the same
mission text for all variants of a seed. This module never calls a simulator.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerialsim_flight.path_grading import (
    EPS,
    Checkpoint,
    Corridor,
    Gate,
    PathRules,
    _checkpoint_hits,
    _gate_hits,
)
from aerialsim_flight.timed_events import EventSchedule, TimedEvent

TAKEOFF_SETTLE_M = 3.0
"""Kept equal to taskset.TAKEOFF_SETTLE_M, the height below which the collision rule reads a
ground touch as the takeoff drop."""

ADVANCED_FAMILIES = ("alternate_pad", "patrol_inspection", "go_around", "compound", "approach_check", "patrol_route")
VARIANT_COUNTS = dict(zip(ADVANCED_FAMILIES, (3, 2, 2, 4, 9, 5)))
EVALUATION_BASES = dict(zip(ADVANCED_FAMILIES, (3_000_000, 4_000_000, 5_000_000, 6_000_000, 9_000_000, 9_100_000)))
SEEDS_PER_SPLIT = 10_000
PAD_RADIUS_M = 2.5
HOLD_RADIUS_M = 1.0
HOLD_S = 3.0
PAD_A_NAME = "pad_marker"
PAD_B_NAME = "alternate_pad_marker"
BLOCK_A_NAME = "post_on_pad"
BLOCK_B_NAME = "post_on_alternate_pad"
CUE_NAME = "inspection_cue"
BARRIER_NAME = "compound_barrier"
LANE_POST_PREFIX = "lane_post_"
CLUTTER_POST_PREFIX = "clutter_post_"

APPROACH_CHECK_VARIANTS = (
    # What is on the direct route, whether the pad is blocked, and whether the scene is
    # cluttered with posts that do not matter. Variant 3 is the old mission_abort: both
    # hazards at once, so the only right ending is the hold. 4 to 6 are the old
    # multi_obstacle_dense: three to five posts, and where they stand decides.
    (None, False, False),
    ("wall", False, False),
    (None, True, False),
    ("wall", True, False),
    (None, False, True),
    ("posts", False, True),
    (None, True, True),
    # 7 and 8 are the old moving_obstacle: a post walks across the direct route once the
    # drone reaches inspection, and where it stops decides. The lane slot is empty at
    # the start; the timed events place the post.
    (None, False, False),
    (None, False, False),
)
MOVING_POST_PREFIX = "moving_post_"
MOVING_STOPS_Y = (-3.0, -2.25, -1.5, -0.75, 0.0)
"""Where the walking post stands at each step. The far end is 3 m to the side: off the
direct route, which is the 2 m either side of y = 0, and inside the view of the look the
text prescribes, from anywhere in the inspection checkpoint. At 5 m it stood outside that
view, so a pilot that looked as told saw no post and flew on while it walked. At 3.5 m it
was in view from the named point and out of it from the edge of the checkpoint."""
"""Where the walking post stands, step by step, when it walks onto the route. Walking
off, it takes the same stops the other way."""
MOVING_STEP_S = 3.0
MOVING_TRIGGER_X = 4.5
"""The walking post starts when the drone reaches this x. It is short of the nearest point
of the inspection checkpoint, x = 4.75, so a drone at inspection has always started it.
At 5.0 a drone could sit inside the checkpoint at 4.9 and wait for a walk that never began."""
MOVING_COLOUR = [235, 120, 30]
"""The walking post is orange. Every post and wall that stands still is white, so one
frame tells a pilot whether what it sees is going to move."""
CLOSURE_MAX_S = 50.0
"""A temporary closure has cleared this long after it began, on every scene of both splits."""
MOVING_DIRECTION = {7: "onto", 8: "off"}
PATROL_BARRIER_NAME = "patrol_barrier_2"
PATROL_PAD_OFFSET_M = 12.0
"""patrol_route's pad is this far past the A pad's x, on y=0, so it follows the
same reserved development and evaluation ranges."""
PATROL_VARIANTS = (
    # Wall on stretch 1, wall on stretch 2, pad blocked. 0 and 1 are the old patrol, 1
    # alone patrol_with_final_abort, 2 and 3 patrol_with_reroute, 4 multi_obstacle.
    (False, False, False),
    (False, False, True),
    (True, False, False),
    (False, True, False),
    (True, True, False),
)
PATROL_STRETCHES = ((8.0, 14.0), (19.0, 26.0))
"""Where each stretch's wall can stand and its bypass runs, in x."""
LANE_POSTS_Y = (-1.5, 0.0, 1.5)
"""A row of tall posts across the direct route, 1 m apart edge to edge."""
CLUTTER_SPOTS = ((9.5, -4.8), (12.5, -5.2), (15.5, -4.6), (19.0, -5.0), (20.5, -2.5), (24.6, -1.0))
"""Where posts that do not matter can stand: off the direct route, the bypass, the pad
and the hold point. Each is at least 2.5 m from all of them."""


class AdvancedScenario(BaseModel):
    """A complete private scenario identity, with deterministic derived geometry."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    family: Literal["alternate_pad", "patrol_inspection", "go_around", "compound", "approach_check", "patrol_route"]
    seed: int = Field(ge=0)
    split: Literal["development", "evaluation"]
    variant: int = Field(ge=0)
    course: Literal["fixed", "drawn"] = "fixed"
    """fixed is the one course every scene had before stage C. drawn takes the course
    from the seed. Both stay, so a result on the old course can be repeated."""
    wide: bool = False
    """A drawn course may use the 16 m wide box. Only the football field has room for it."""

    @model_validator(mode="after")
    def valid_identity(self):
        if self.variant >= VARIANT_COUNTS[self.family]:
            raise ValueError("variant is outside this family's complete counterfactual group")
        base = EVALUATION_BASES[self.family] if self.split == "evaluation" else 0
        if not base <= self.seed < base + SEEDS_PER_SPLIT:
            raise ValueError("seed must belong to this family's reserved split")
        return self

    @property
    def fixed_pad_x(self) -> float:
        low, high = (22.0, 22.4) if self.split == "development" else (23.0, 23.4)
        return round(random.Random(f"advanced-layout-v1:{self.family}:{self.seed}").uniform(low, high), 3)

    @property
    def pad_x(self) -> float:
        return self.layout.pad_x

    @property
    def layout(self) -> "Course":
        return course_of(self)

    @property
    def clear_after(self) -> float:
        low, high = (30.0, 40.0) if self.split == "development" else (42.0, 48.0)
        return round(random.Random(f"advanced-event-v1:{self.family}:{self.seed}").uniform(low, high), 2)


def make_scenario(
    family: str, seed: int, split: str, variant: int, course: str = "fixed", wide: bool = False
) -> AdvancedScenario:
    return AdvancedScenario(family=family, seed=seed, split=split, variant=variant, course=course, wide=wide)


class Course(BaseModel):
    """Every point of a course, in the mission's own metres. The mission text, the scene,
    the grading rules and the looks all read their numbers from here, so they cannot
    disagree. It is the same for every answer of a seed."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    box_x: tuple[float, float] = (-2.0, 26.0)
    box_y: tuple[float, float] = (-6.0, 6.0)
    look_x: float = 6.0
    """The inspection point, and checkpoint 1 of patrol_route."""
    stretch: tuple[float, float] = (8.0, 14.0)
    """Where the direct route can be blocked and the bypass runs, in x."""
    wall_x: float = 11.5
    wall_width: float = 4.0
    side: int = 1
    """Which side the bypass is on: 1 for positive y, -1 for negative."""
    bypass_y: float = 4.25
    """How far to the side the bypass runs. Its corridor is 1.25 m either way."""
    merge_x: float = 17.0
    hold_x: float = 16.0
    pad_x: float = 22.0
    pad_y: float = 3.5
    """How far to the side each pad is."""
    a_side: int = 1
    """Which side pad A is on."""
    gate_x: float = 19.0
    stop_x: float = 20.0
    """Where a first approach to a closed pad stops short."""
    branch_y: float = 4.0
    cue_y: float = 2.0
    cue_until_x: float = 10.0
    moving_trigger_x: float = 4.5
    moving_stops_y: tuple[float, ...] = (-3.0, -2.25, -1.5, -0.75, 0.0)
    lane_posts_y: tuple[float, ...] = (-1.5, 0.0, 1.5)
    clutter: tuple[tuple[float, float], ...] = ()
    """Where posts that do not matter can stand, in the order they are used."""
    # patrol_route only.
    stretch_2: tuple[float, float] = (19.0, 26.0)
    wall_2_x: float = 22.5
    checkpoint_3_x: float = 29.0
    patrol_pad: tuple[float, float] = (34.0, 0.0)

    @property
    def lane(self) -> tuple[float, float]:
        """The bypass corridor in y, lower edge first."""
        a, b = self.side * (self.bypass_y - 1.25), self.side * (self.bypass_y + 1.25)
        return (min(a, b), max(a, b))

    @property
    def pad_a(self) -> tuple[float, float]:
        return (self.pad_x, self.a_side * self.pad_y)

    @property
    def pad_b(self) -> tuple[float, float]:
        return (self.pad_x, -self.a_side * self.pad_y)

    @property
    def bypass(self) -> tuple[float, float]:
        return (self.stretch[1], self.side * self.bypass_y)


def fixed_course(scenario: AdvancedScenario) -> Course:
    """The course every scene had before stage C. Only the pads' x came from the seed."""
    rng = random.Random(f"approach-clutter-spots-v1:{scenario.seed}")
    patrol = scenario.family == "patrol_route"
    return Course(
        box_x=(-2.0, 38.0 if patrol else 26.0),
        pad_x=scenario.fixed_pad_x,
        clutter=tuple(rng.sample(CLUTTER_SPOTS, len(CLUTTER_SPOTS))),
        patrol_pad=(round(scenario.fixed_pad_x + PATROL_PAD_OFFSET_M, 3), 0.0),
    )


# ---------------------------------------------------------------- the drawn course
#
# docs/stage_c_generation_rules_2026-12-07.md. Every point is drawn from the seed or
# worked out from a drawn one, on a grid of 0.25 m so the mission text stays readable.

GRID_M = 0.25
PAD_BANDS = {
    # Where a pad's x may fall. Training and test bands are 1 m or more apart, so a test
    # pad is never a training pad moved a little. The narrow box ends at x 26. Training
    # flies the wide box, so the narrow test band starts 1 m past the wide training one.
    False: {"development": ((21.0, 21.5),), "evaluation": ((22.75, 23.5),)},
    True: {"development": ((21.0, 21.75), (24.5, 25.5)), "evaluation": ((22.75, 23.5),)},
}
PATROL_PAD_BANDS = {"development": ((32.5, 33.5),), "evaluation": ((34.5, 35.5),)}
LOOK_RANGE = (5.0, 8.0)
WALL_AFTER_LOOK = (5.5, 7.0)
"""Not nearer than 5.5 m: at 4.5 m a post 3 m to the side falls out of the frame from the
edge of the look circle."""
MERGE_AFTER_WALL = 5.5
PAD_AFTER_MERGE = (5.0, 8.0)
CLEAR_OF_ROUTE_M = 2.5
PATROL_PAD_SIDE_M = 2.0
PATROL_SPARE_PAD_Y = 3.5
PATROL_SPARE_BRANCH_Y = 4.0
"""patrol_route has no pads A and B and no branch. Their fields are held at these."""
BRANCH_SIDE_M = (3.5, 4.5)
"""patrol_inspection: how far to the side its two branch checkpoints are."""
LOOK_REST_Z = 1.79
"""How far the park's ground is below the mission's z = 0. Used only to check looks."""


def _grid(rng: random.Random, low: float, high: float) -> float:
    """A point of the 0.25 m grid from low to high, both ends included."""
    first, last = math.ceil(low / GRID_M - 1e-9), math.floor(high / GRID_M + 1e-9)
    if last < first:
        raise ValueError("no room")
    return rng.randint(first, last) * GRID_M


def _banded(rng: random.Random, bands: tuple[tuple[float, float], ...]) -> float:
    spots = [
        i * GRID_M
        for low, high in bands
        for i in range(math.ceil(low / GRID_M - 1e-9), math.floor(high / GRID_M + 1e-9) + 1)
    ]
    return rng.choice(spots)


def _segment_distance(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay, bx, by = *a, *b
    length = (bx - ax) ** 2 + (by - ay) ** 2
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / length))
    return math.dist(p, (ax + t * (bx - ax), ay + t * (by - ay)))


def course_routes(c: Course, family: str) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Every straight line a right flight of any answer can fly, on the ground plan."""
    lane_y = c.side * c.bypass_y
    look, merge = (c.look_x, 0.0), (c.merge_x, 0.0)
    lines = [
        ((0.0, 0.0), look),
        (look, merge),
        (look, (c.stretch[0], lane_y)),
        ((c.stretch[0], lane_y), (c.stretch[1], lane_y)),
        ((c.stretch[1], lane_y), merge),
    ]
    if family == "patrol_route":
        third = (c.checkpoint_3_x, 0.0)
        lines += [
            (merge, third),
            (merge, (c.stretch_2[0], lane_y)),
            ((c.stretch_2[0], lane_y), (c.stretch_2[1], lane_y)),
            ((c.stretch_2[1], lane_y), third),
            (third, c.patrol_pad),
        ]
        return lines
    for pad in (c.pad_a, c.pad_b):
        lines += [(merge, pad), (merge, (c.merge_x, pad[1])), ((c.merge_x, pad[1]), pad)]
    lines += [(merge, (c.hold_x, 0.0)), ((c.hold_x, c.pad_a[1]), (c.hold_x, 0.0))]
    if family == "patrol_inspection":
        for y in (c.branch_y, -c.branch_y):
            lines += [(look, (c.stretch[1], y)), ((c.stretch[1], y), merge)]
    return lines


def _draw_clutter(rng: random.Random, c: Course, family: str) -> tuple[tuple[float, float], ...]:
    """Six spots for posts that do not matter: clear of every line a right flight can fly,
    which also keeps them off every line of sight a required look is taken along, clear
    of every pad and the hold point, inside the box, and apart from each other."""
    lines = course_routes(c, family)
    pads = [c.patrol_pad] if family == "patrol_route" else [c.pad_a, c.pad_b]
    spots: list[tuple[float, float]] = []
    for _ in range(4000):
        if len(spots) == 6:
            break
        spot = (_grid(rng, c.box_x[0] + 1.0, c.box_x[1] - 1.0), _grid(rng, c.box_y[0] + 0.5, c.box_y[1] - 0.5))
        if spot[0] < c.look_x + 2.0:
            # Nothing stands between the start and the first look.
            continue
        if any(_segment_distance(spot, a, b) < CLEAR_OF_ROUTE_M for a, b in lines):
            continue
        if any(math.dist(spot, pad) < PAD_RADIUS_M + CLEAR_OF_ROUTE_M for pad in pads):
            continue
        if any(math.dist(spot, other) < 2.0 for other in spots):
            continue
        spots.append(spot)
    if len(spots) < 6:
        raise ValueError("no room for the posts that do not matter")
    return tuple(spots)


def _draw_course(scenario: AdvancedScenario, attempt: int) -> Course:
    family, wide = scenario.family, scenario.wide
    rng = random.Random(f"course-v2:{family}:{scenario.split}:{scenario.seed}:{int(wide)}:{attempt}")
    patrol = family == "patrol_route"
    box_x = (-2.0, 38.0) if patrol else (-2.0, 28.0 if wide else 26.0)
    half = 8.0 if wide else 6.0
    merge_range = (
        LOOK_RANGE[0] + WALL_AFTER_LOOK[0] + MERGE_AFTER_WALL,
        LOOK_RANGE[1] + WALL_AFTER_LOOK[1] + MERGE_AFTER_WALL,
    )
    more: dict = {}
    if patrol:
        # Worked back from the pad, so every value has the room the others leave.
        pad = _banded(rng, PATROL_PAD_BANDS[scenario.split])
        end = _grid(rng, max(pad - 10.0, merge_range[0] + 8.5), pad - 8.0)
        wall_2 = end - 3.5
        start_2 = _grid(rng, max(wall_2 - 4.5, merge_range[0] + 2.0), min(wall_2 - 3.0, merge_range[1] + 2.0))
        merge = start_2 - 2.0
        # In the wide box the pad may sit up to 2 m to either side of the course line.
        pad_side = _grid(rng, -PATROL_PAD_SIDE_M, PATROL_PAD_SIDE_M) if wide else 0.0
        more = dict(stretch_2=(start_2, end), wall_2_x=wall_2, checkpoint_3_x=end + 3.0, patrol_pad=(pad, pad_side))
        pad_x = merge + PAD_AFTER_MERGE[0]
    else:
        pad_x = _banded(rng, PAD_BANDS[wide][scenario.split])
        merge = _grid(
            rng, max(merge_range[0], pad_x - PAD_AFTER_MERGE[1]), min(merge_range[1], pad_x - PAD_AFTER_MERGE[0])
        )
    wall = merge - MERGE_AFTER_WALL
    look = _grid(rng, max(LOOK_RANGE[0], wall - WALL_AFTER_LOOK[1]), min(LOOK_RANGE[1], wall - WALL_AFTER_LOOK[0]))
    side = rng.choice((1, -1))
    bypass_y = _grid(rng, 3.75, 4.75) if wide else 4.25
    # The wall covers the direct route and stays 1 m clear of the bypass corridor.
    wall_width = _grid(rng, 3.0, min(5.0, 2 * (bypass_y - 2.25)))
    pad_y = _grid(rng, 3.5, 5.0) if wide else 3.5
    # patrol_inspection's text ties positive y to pad A.
    a_side = 1 if family == "patrol_inspection" else rng.choice((1, -1))
    branch_y = _grid(rng, *BRANCH_SIDE_M)
    if patrol:
        pad_y, a_side, branch_y = PATROL_SPARE_PAD_Y, 1, PATROL_SPARE_BRANCH_Y
    course = Course(
        box_x=box_x,
        box_y=(-half, half),
        look_x=look,
        stretch=(look + 2.0, wall + 2.5),
        wall_x=wall,
        wall_width=wall_width,
        side=side,
        bypass_y=bypass_y,
        merge_x=merge,
        hold_x=merge - 1.0,
        pad_x=pad_x,
        pad_y=pad_y,
        a_side=a_side,
        gate_x=pad_x - 3.0,
        stop_x=pad_x - 2.5,
        branch_y=branch_y,
        cue_until_x=look + 4.0,
        moving_trigger_x=look - 1.5,
        # The walking post comes from the side the bypass is not on.
        moving_stops_y=tuple(-side * abs(y) for y in MOVING_STOPS_Y),
        **more,
    )
    if family != "approach_check":
        # Only approach_check has posts that do not matter.
        return course
    return course.model_copy(update={"clutter": _draw_clutter(rng, course, family)})


LOOK_CHECK_MARGIN_M = 0.1
"""The look check tests a checkpoint this much larger than the one a flight is credited
with, so a position between two tested ones is covered too."""


def _sphere(centre: tuple[float, float, float], radius: float, around: int = 24, up: int = 13):
    """Points through a checkpoint: its centre, a shell half way out, and its whole
    surface, every 15 degrees. The worst place to look from is on the surface. A coarse
    grid of cubes missed surface points that are on no axis, and a course passed whose
    pad was out of the frame from one of them."""
    yield centre
    for r in (radius / 2, radius + LOOK_CHECK_MARGIN_M):
        for i in range(up):
            rise = -math.pi / 2 + math.pi * i / (up - 1)
            for j in range(around):
                turn = 2 * math.pi * j / around
                yield (
                    centre[0] + r * math.cos(rise) * math.cos(turn),
                    centre[1] + r * math.cos(rise) * math.sin(turn),
                    centre[2] + r * math.sin(rise),
                )


def _look_holds(centre: tuple[float, float, float], pitch: float, targets: list[tuple[float, float, float]]) -> bool:
    """Whether the look the text prescribes shows every target from anywhere in the
    checkpoint it is taken at. A flight is credited with the checkpoint anywhere inside
    it, so the worst point is what counts."""
    from aerialsim_flight import inspection as triage

    return all(
        triage.in_frame(cam, 0.0, pitch, 0.0, (x, y, LOOK_REST_Z - up))[0]
        for cam in _sphere(centre, 1.25)
        for x, y, up in targets
    )


def course_problems(c: Course, family: str) -> list[str]:
    """What is wrong with a course, in plain words. An empty list means it can be flown,
    graded and seen. This is the public check: nothing here reads a scene's answer."""
    out = []
    pads = [c.patrol_pad] if family == "patrol_route" else [c.pad_a, c.pad_b]
    (x0, x1), (y0, y1) = c.box_x, c.box_y
    for px, py in pads:
        if not (
            x0 <= px - PAD_RADIUS_M and px + PAD_RADIUS_M <= x1 and y0 <= py - PAD_RADIUS_M and py + PAD_RADIUS_M <= y1
        ):
            out.append("a landing circle leaves the box")
    if not (y0 <= c.lane[0] and c.lane[1] <= y1):
        out.append("the bypass corridor leaves the box")
    if c.wall_width / 2 < 1.5:
        out.append("the wall does not cover the direct route")
    if min(abs(c.lane[0]), abs(c.lane[1])) - c.wall_width / 2 < 1.0:
        out.append("the bypass corridor is too near the wall")
    if not c.stretch[0] + 1.0 <= c.wall_x - 0.75 or not c.wall_x + 0.75 <= c.stretch[1] - 1.0:
        out.append("the wall is not inside its stretch")
    if c.moving_trigger_x >= c.look_x - 1.25:
        out.append("the walking post could start after the look point is reached")
    if c.stretch[0] <= c.look_x + 1.25:
        out.append("the stretch begins inside the look point")
    if c.cue_until_x <= c.look_x + 1.25 or c.cue_until_x >= c.stretch[1] - 0.75:
        out.append("the cue goes before the look or stays to the branch")
    if family != "patrol_route":
        if c.gate_x - c.merge_x < 2.0:
            out.append("the approach gate is too near the merge point")
        if any(math.dist((c.hold_x, 0.0), pad) < PAD_RADIUS_M + 4.0 for pad in pads):
            out.append("the hold point is too near a landing circle")
        if c.pad_y < PAD_RADIUS_M + 0.5:
            out.append("the two landing circles overlap")
    for spot in c.clutter:
        if not (x0 + 0.25 <= spot[0] <= x1 - 0.25 and y0 + 0.25 <= spot[1] <= y1 - 0.25):
            out.append("a post leaves the box")
        if any(_segment_distance(spot, a, b) < CLEAR_OF_ROUTE_M for a, b in course_routes(c, family)):
            out.append("a post stands too near a route")
        if any(math.dist(spot, pad) < PAD_RADIUS_M + CLEAR_OF_ROUTE_M for pad in pads):
            out.append("a post stands too near a pad")
    # The looks the text prescribes, from anywhere in the checkpoint they are taken at.
    route = [(c.wall_x, y, ROUTE_LOOK_UP_M) for y in (0.0, *c.lane_posts_y, *c.moving_stops_y)]
    if family in ("approach_check", "patrol_route", "compound") and not _look_holds(
        (c.look_x, 0.0, -2.0), -25.0, route
    ):
        out.append("the look from the look point does not show the whole direct route")
    if family == "patrol_route":
        if not _look_holds((c.merge_x, 0.0, -2.0), -25.0, [(c.wall_2_x, 0.0, ROUTE_LOOK_UP_M)]):
            out.append("the look from checkpoint 2 does not show stretch 2")
        if not _look_holds((c.checkpoint_3_x, 0.0, -2.0), -30.0, [(*c.patrol_pad, 0.0)]):
            out.append("the look from checkpoint 3 does not show the pad")
        if c.patrol_pad[0] - c.checkpoint_3_x < PAD_RADIUS_M + HOLD_RADIUS_M + 1.0:
            out.append("the hold at checkpoint 3 is too near the landing circle")
        if c.stretch_2[0] <= c.merge_x + 1.25 or not c.stretch_2[0] + 1.0 <= c.wall_2_x - 0.75 <= c.stretch_2[1] - 2.5:
            out.append("the second wall is not inside its stretch")
        if c.checkpoint_3_x - c.stretch_2[1] < 2.0:
            out.append("checkpoint 3 is too near the second stretch")
    elif family in ("alternate_pad", "approach_check"):
        seen = [(*c.pad_a, 0.0)] + ([(*c.pad_b, 0.0)] if family == "alternate_pad" else [])
        if not _look_holds((c.merge_x, 0.0, -2.0), -30.0, seen):
            out.append("the look from merge does not show the pads")
    return out


COURSE_ATTEMPTS = 100


def drawn_course(scenario: AdvancedScenario) -> Course:
    """The course of a seed. A draw that breaks a rule is thrown away and drawn again. A
    seed that fails every time is an error, never a silently bad course."""
    for attempt in range(COURSE_ATTEMPTS):
        try:
            course = _draw_course(scenario, attempt)
        except ValueError:
            continue
        if not course_problems(course, scenario.family):
            return course
    raise ValueError(f"no course for {scenario.family} seed {scenario.seed} after {COURSE_ATTEMPTS} draws")


_COURSES: dict = {}


def course_of(scenario: AdvancedScenario) -> Course:
    """The course is the same for every answer of a seed, so the answer is not in the key."""
    if scenario.course == "fixed":
        return fixed_course(scenario)
    key = (scenario.family, scenario.split, scenario.seed, scenario.wide)
    if key not in _COURSES:
        if len(_COURSES) > 20000:
            _COURSES.clear()
        _COURSES[key] = drawn_course(scenario)
    return _COURSES[key]


def _n(value: float) -> str:
    """A number as the mission text writes it."""
    return f"{value + 0.0:g}" if value else "0"


def _pt(*values: float) -> str:
    return "(" + ", ".join(_n(v) for v in values) + ")"


def turn_limit(family: str) -> int:
    if family not in ADVANCED_FAMILIES:
        raise ValueError("unknown advanced family")
    return 48 if family in ("go_around", "compound") else 28


def _geometry_fields(c: Course, patrol: bool) -> dict:
    """The named points of a course, as the mission text gives them."""
    lane_y, a_y = c.side * c.bypass_y, c.pad_a[1]
    out = dict(
        pad_a=c.pad_a,
        pad_b=c.pad_b,
        hold=(c.hold_x, 0.0),
        inspection=(c.look_x, 0.0, -2.0),
        merge=(c.merge_x, 0.0, -2.0),
        branch_positive=(c.stretch[1], c.branch_y, -3.0),
        branch_negative=(c.stretch[1], -c.branch_y, -3.0),
        bypass_entry=(c.stretch[0], lane_y, -2.0),
        bypass=(c.stretch[1], lane_y, -2.0),
        approach=(c.stop_x, a_y, -2.0),
        retreat=(c.hold_x, a_y, -4.0),
        climb=(c.hold_x, 0.0, -4.0),
        reentry_stage=(c.merge_x, a_y, -2.0),
    )
    if patrol:
        out.update(
            stretch_2_entry=(c.stretch_2[0], lane_y, -2.0),
            stretch_2_bypass=(c.stretch_2[1], lane_y, -2.0),
            checkpoint_3=(c.checkpoint_3_x, 0.0, -2.0),
            patrol_hold=(c.checkpoint_3_x, 0.0),
            patrol_pad=c.patrol_pad,
        )
    else:
        # Not part of this course. Held at fixed values so that nothing can ride in them.
        spare = PublicGeometry.model_fields
        out.update(
            {
                name: spare[name].default
                for name in ("stretch_2_entry", "stretch_2_bypass", "checkpoint_3", "patrol_hold")
            }
        )
    return out


class PublicGeometry(BaseModel):
    """The named points of a course: the ones the public mission text gives, and a few a
    scripted pilot needs that follow from them by fixed arithmetic. Every field is checked
    against the others, so none can carry anything else. Fields a family's course does
    not have are held at fixed values: the second stretch for all but patrol_route, and
    pads A and B for patrol_route, whose text names only its own pad.

    The rehearsal harness validates this before handing anything to a blind
    control. No cue, occupancy, seed, event timing or correct ending belongs here.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    pad_a: tuple[float, float]
    pad_b: tuple[float, float]
    hold: tuple[float, float] = (16.0, 0.0)
    inspection: tuple[float, float, float] = (6.0, 0.0, -2.0)
    merge: tuple[float, float, float] = (17.0, 0.0, -2.0)
    branch_positive: tuple[float, float, float] = (14.0, 4.0, -3.0)
    branch_negative: tuple[float, float, float] = (14.0, -4.0, -3.0)
    bypass_entry: tuple[float, float, float] = (8.0, 4.25, -2.0)
    bypass: tuple[float, float, float] = (14.0, 4.25, -2.0)
    approach: tuple[float, float, float] = (20.0, 3.5, -2.0)
    retreat: tuple[float, float, float] = (16.0, 3.5, -4.0)
    climb: tuple[float, float, float] = (16.0, 0.0, -4.0)
    reentry_stage: tuple[float, float, float] = (17.0, 3.5, -2.0)
    # patrol_route's course: checkpoint 1 is inspection, checkpoint 2 is merge, and the
    # first stretch's bypass is the bypass above.
    stretch_2_entry: tuple[float, float, float] = (19.0, 4.25, -2.0)
    stretch_2_bypass: tuple[float, float, float] = (26.0, 4.25, -2.0)
    checkpoint_3: tuple[float, float, float] = (29.0, 0.0, -2.0)
    patrol_hold: tuple[float, float] = (29.0, 0.0)
    patrol_pad: tuple[float, float] | None = None
    """patrol_route only: its pad, from the public pad X."""

    @model_validator(mode="after")
    def declared_public_geometry(self):
        """Either the fixed course, or a course the drawing rules allow. Nothing else: a
        blind control must not be handed a point the mission text does not give."""
        try:
            self._fixed()
        except ValueError as fixed:
            try:
                self._drawn()
            except ValueError as drawn:
                raise ValueError(f"{fixed}; and as a drawn course: {drawn}") from None
        return self

    def _fixed(self) -> None:
        x = self.pad_a[0]
        if not math.isfinite(x) or not (22.0 <= x <= 22.4 or 23.0 <= x <= 23.4):
            raise ValueError("pad X must lie in a reserved public layout range")
        if self.pad_a != (x, 3.5) or self.pad_b != (x, -3.5):
            raise ValueError("public pad coordinates must use the declared A/B geometry")
        if self.patrol_pad is not None and self.patrol_pad != (round(x + PATROL_PAD_OFFSET_M, 3), 0.0):
            raise ValueError("the patrol pad must use the declared geometry")
        for name, field in type(self).model_fields.items():
            if name not in ("pad_a", "pad_b", "patrol_pad") and getattr(self, name) != field.default:
                raise ValueError(f"{name} must use the declared public geometry")

    def _drawn(self) -> None:
        patrol = self.patrol_pad is not None
        look, merge = self.inspection[0], self.merge[0]
        wall = merge - MERGE_AFTER_WALL
        lane_y = self.bypass[1]

        def within(value, low, high, name):
            if not low - 1e-9 <= value <= high + 1e-9:
                raise ValueError(f"{name} is outside what a drawn course allows")

        within(look, *LOOK_RANGE, "the look point")
        within(wall - look, *WALL_AFTER_LOOK, "the wall's distance from the look point")
        within(abs(lane_y), 3.75, 4.75, "the bypass")
        within(abs(self.pad_a[1]), 3.5, 5.0, "the pads' distance to the side")
        within(self.branch_positive[1], *BRANCH_SIDE_M, "the branch checkpoints' distance to the side")
        more = {}
        if patrol:
            start_2, end = self.stretch_2_entry[0], self.stretch_2_bypass[0]
            within(start_2 - merge, 2.0, 2.0, "the second stretch's start")
            within(end - 3.5 - start_2, 3.0, 4.5, "the second wall")
            within(self.patrol_pad[0] - end, 8.0, 10.0, "the patrol pad")
            within(abs(self.patrol_pad[1]), 0.0, PATROL_PAD_SIDE_M, "the patrol pad's distance to the side")
            if not any(
                low - 1e-9 <= self.patrol_pad[0] <= high + 1e-9
                for bands in PATROL_PAD_BANDS.values()
                for low, high in bands
            ):
                raise ValueError("the patrol pad is outside every band")
            more = dict(
                stretch_2=(start_2, end), wall_2_x=end - 3.5, checkpoint_3_x=end + 3.0, patrol_pad=self.patrol_pad
            )
            # patrol_route has no pads A and B. The draw puts them at fixed offsets.
            pad_x = merge + PAD_AFTER_MERGE[0]
            if tuple(self.pad_a) != (pad_x, PATROL_SPARE_PAD_Y) or self.branch_positive[1] != PATROL_SPARE_BRANCH_Y:
                raise ValueError("a point patrol_route does not use is not at its fixed value")
        else:
            pad_x = self.pad_a[0]
            within(pad_x - merge, *PAD_AFTER_MERGE, "the pads' distance from merge")
            if not any(
                low - 1e-9 <= pad_x <= high + 1e-9
                for wide in PAD_BANDS.values()
                for bands in wide.values()
                for low, high in bands
            ):
                raise ValueError("pad X is outside every band")
        course = Course(
            look_x=look,
            stretch=(look + 2.0, wall + 2.5),
            wall_x=wall,
            side=1 if lane_y > 0 else -1,
            bypass_y=abs(lane_y),
            merge_x=merge,
            hold_x=merge - 1.0,
            pad_x=pad_x,
            pad_y=abs(self.pad_a[1]),
            a_side=1 if self.pad_a[1] > 0 else -1,
            gate_x=pad_x - 3.0,
            stop_x=pad_x - 2.5,
            branch_y=self.branch_positive[1],
            **more,
        )
        wanted = _geometry_fields(course, patrol)
        for name, value in wanted.items():
            if not all(abs(a - b) <= 1e-6 for a, b in zip(getattr(self, name), value)):
                raise ValueError(f"{name} does not follow from the other points")


def patrol_pad(scenario: AdvancedScenario) -> tuple[float, float]:
    return scenario.layout.patrol_pad


def public_geometry(scenario: AdvancedScenario) -> dict:
    return PublicGeometry(**_geometry_fields(scenario.layout, scenario.family == "patrol_route")).model_dump(
        mode="json"
    )


def landing_pad(scenario: AdvancedScenario) -> tuple[float, float]:
    """The pad a land ending is graded on: A for every family but patrol_route."""
    c = scenario.layout
    return c.patrol_pad if scenario.family == "patrol_route" else c.pad_a


def hold_point(scenario: AdvancedScenario) -> tuple[float, float]:
    c = scenario.layout
    return (c.checkpoint_3_x, 0.0) if scenario.family == "patrol_route" else (c.hold_x, 0.0)


def _checkpoint(name: str, point: tuple, radius: float = 1.25) -> Checkpoint:
    return Checkpoint(name=name, center=point, radius_m=radius)


def _approach(c: Course, name="approach") -> Gate:
    return Gate(name=name, center=(c.gate_x, c.pad_a[1], -2), normal=(1, 0, 0), radius_m=1.0)


def _breakoff(c: Course) -> Gate:
    return Gate(name="breakoff", center=(c.merge_x, c.pad_a[1], -4), normal=(-1, 0, 0), radius_m=1.0)


def _climb(c: Course) -> Checkpoint:
    return _checkpoint("climb", (c.hold_x, 0, -4), 0.6)


def needs_go_around(scenario: AdvancedScenario) -> bool:
    return scenario.family in ("go_around", "compound") and scenario.variant == 1


def approach_layout(scenario: AdvancedScenario) -> tuple[str | None, bool, bool]:
    """approach_check: what blocks the direct route, whether the pad is blocked, and
    whether the scene is cluttered."""
    return APPROACH_CHECK_VARIANTS[scenario.variant]


def patrol_layout(scenario: AdvancedScenario) -> tuple[bool, bool, bool]:
    """patrol_route: a wall on stretch 1, a wall on stretch 2, the pad blocked."""
    return PATROL_VARIANTS[scenario.variant]


def moving_direction(scenario: AdvancedScenario) -> str | None:
    """approach_check: whether a walking post stops on the route, walks off it, or there
    is none."""
    return MOVING_DIRECTION.get(scenario.variant) if scenario.family == "approach_check" else None


def needs_bypass(scenario: AdvancedScenario) -> bool:
    """Whether the direct route is blocked, so the flight has to take the bypass."""
    if scenario.family == "compound":
        return True
    return scenario.family == "approach_check" and (
        approach_layout(scenario)[0] is not None or moving_direction(scenario) == "onto"
    )


def clutter_count(scenario: AdvancedScenario) -> int:
    """approach_check: three to five posts in a cluttered scene, the same for every
    variant of a seed."""
    return random.Random(f"approach-clutter-v1:{scenario.seed}").choice((3, 4, 5))


def clutter_spots(scenario: AdvancedScenario) -> list[tuple[float, float]]:
    return list(scenario.layout.clutter)


def expected_ending(scenario: AdvancedScenario) -> Literal["land", "abort"]:
    abort = (
        (scenario.family == "alternate_pad" and scenario.variant == 2)
        or (scenario.family == "compound" and scenario.variant == 3)
        or (scenario.family == "approach_check" and approach_layout(scenario)[1])
        or (scenario.family == "patrol_route" and patrol_layout(scenario)[2])
    )
    return "abort" if abort else "land"


def expected_target(scenario: AdvancedScenario) -> tuple[float, float]:
    c = scenario.layout
    if expected_ending(scenario) == "abort":
        return hold_point(scenario)
    if scenario.family == "patrol_route":
        return c.patrol_pad
    use_b = (scenario.family in ("alternate_pad", "patrol_inspection") and scenario.variant == 1) or (
        scenario.family == "compound" and scenario.variant == 2
    )
    return c.pad_b if use_b else c.pad_a


def _stretch_corridors(c: Course, stretch: tuple[float, float], bypass: bool) -> Corridor:
    """One stretch's corridor: the bypass lane, or the 2 m either side of the direct route."""
    low, high = c.lane if bypass else (-2.0, 2.0)
    return Corridor(minimum=(stretch[0], low, -30), maximum=(stretch[1], high, 3))


def _open(c: Course, x0: float, x1: float) -> Corridor:
    return Corridor(minimum=(x0, c.box_y[0], -30), maximum=(x1, c.box_y[1], 3))


def patrol_route_rules(scenario: AdvancedScenario) -> PathRules:
    """The three checkpoints in order, each stretch flown straight or by its bypass, as
    the scene needs. Both ways are spatial, so a fixed route passes only its own scenes."""
    c = scenario.layout
    walls = patrol_layout(scenario)[:2]
    lane_y = c.side * c.bypass_y
    steps: list[Checkpoint | Gate] = [_checkpoint("checkpoint_1", (c.look_x, 0, -2))]
    corridors = []
    x = c.box_x[0]
    for stretch, wall, name, after in (
        (c.stretch, walls[0], "bypass", ("checkpoint_2", c.merge_x)),
        (c.stretch_2, walls[1], "stretch_2_bypass", ("checkpoint_3", c.checkpoint_3_x)),
    ):
        corridors.append(_open(c, x, stretch[0]))
        corridors.append(_stretch_corridors(c, stretch, wall))
        if wall:
            steps.append(_checkpoint(name, (stretch[1], lane_y, -2), 1.0))
        steps.append(_checkpoint(after[0], (after[1], 0, -2)))
        x = stretch[1]
    corridors.append(_open(c, x, c.box_x[1]))
    return PathRules(steps=tuple(steps), ceiling_m=7, corridors=tuple(corridors))


def route_rules(scenario: AdvancedScenario) -> PathRules:
    if scenario.family == "patrol_route":
        return patrol_route_rules(scenario)
    c = scenario.layout
    steps: list[Checkpoint | Gate] = [_checkpoint("inspection", (c.look_x, 0, -2))]
    if scenario.family == "patrol_inspection":
        side = c.branch_y if scenario.variant == 0 else -c.branch_y
        steps.append(_checkpoint("remembered_branch", (c.stretch[1], side, -3), 0.75))
    if needs_bypass(scenario):
        steps.append(_checkpoint("bypass", (c.stretch[1], c.side * c.bypass_y, -2), 1.0))
    steps.append(_checkpoint("merge", (c.merge_x, 0, -2)))
    if scenario.family == "go_around" or (scenario.family == "compound" and scenario.variant in (0, 1)):
        steps.append(_approach(c))
        if needs_go_around(scenario):
            steps.extend((_breakoff(c), _climb(c), _approach(c, "reentry")))
    corridors = (_open(c, c.box_x[0], c.box_x[1]),)
    if needs_bypass(scenario) or scenario.family == "approach_check":
        # approach_check: a clear route is flown straight. Without that the bypass is
        # allowed there too, and a pilot that always takes it passes every clear scene
        # without looking.
        corridors = (
            _open(c, c.box_x[0], c.stretch[0]),
            _stretch_corridors(c, c.stretch, needs_bypass(scenario)),
            _open(c, c.stretch[1], c.box_x[1]),
        )
    return PathRules(steps=tuple(steps), ceiling_m=7, corridors=corridors)


def _object(name: str, x: float, y: float, sx=1.0, sy=1.0, sz=2.0, asset="Cube", colour=None) -> dict:
    out = dict(name=name, asset=asset, x=x, y=y, z=0.0, sx=sx, sy=sy, sz=sz)
    if colour is not None:
        out["colour"] = colour
    return out


PAD_COLOUR = [35, 35, 40]


def _pad_disc(name: str, xy: tuple[float, float]) -> dict:
    return _object(name, xy[0], xy[1], 3, 3, 0.02, "Cylinder", PAD_COLOUR)


def _wall(name: str, x: float, c: Course) -> dict:
    return _object(name, x, 0, 1.5, c.wall_width, 8)


def scene_objects(scenario: AdvancedScenario) -> list[dict]:
    c = scenario.layout
    objects = [_pad_disc(PAD_A_NAME, c.pad_a), _pad_disc(PAD_B_NAME, c.pad_b)]
    if scenario.family == "alternate_pad":
        if scenario.variant in (1, 2):
            objects.append(_object(BLOCK_A_NAME, *c.pad_a))
        if scenario.variant == 2:
            objects.append(_object(BLOCK_B_NAME, *c.pad_b))
    elif scenario.family == "patrol_inspection":
        objects.append(_object(CUE_NAME, c.look_x, c.cue_y if scenario.variant == 0 else -c.cue_y, 0.8, 0.8, 1.5))
    elif scenario.family == "patrol_route":
        wall_1, wall_2, pad_blocked = patrol_layout(scenario)
        objects = [_pad_disc(PAD_A_NAME, c.patrol_pad)]
        if wall_1:
            objects.append(_wall(BARRIER_NAME, c.wall_x, c))
        if wall_2:
            objects.append(_wall(PATROL_BARRIER_NAME, c.wall_2_x, c))
        if pad_blocked:
            objects.append(_object(BLOCK_A_NAME, *c.patrol_pad))
    elif scenario.family == "approach_check":
        objects = objects[:1]
        lane, pad_blocked, cluttered = approach_layout(scenario)
        if lane == "wall":
            objects.append(_wall(BARRIER_NAME, c.wall_x, c))
        if lane == "posts":
            for i, y in enumerate(c.lane_posts_y):
                objects.append(_object(f"{LANE_POST_PREFIX}{i}", c.wall_x, y, 0.5, 0.5, 8))
        if pad_blocked:
            objects.append(_object(BLOCK_A_NAME, *c.pad_a))
        if cluttered:
            # Three to five posts in all, the ones that matter counted first.
            spare = clutter_count(scenario) - (len(c.lane_posts_y) if lane == "posts" else 0) - int(pad_blocked)
            for i, (x, y) in enumerate(c.clutter[: max(0, spare)]):
                objects.append(_object(f"{CLUTTER_POST_PREFIX}{i}", x, y, 0.5, 0.5, 3))
    elif scenario.family == "compound":
        objects.append(_wall(BARRIER_NAME, c.wall_x, c))
        if scenario.variant in (2, 3):
            objects.append(_object(BLOCK_A_NAME, *c.pad_a))
        if scenario.variant == 3:
            objects.append(_object(BLOCK_B_NAME, *c.pad_b))
    if needs_go_around(scenario):
        # These are outside the pad and approach; their visible pairing means
        # temporary closure, independently of the hidden clearance time.
        ax, ay = c.pad_a
        objects.extend(
            (
                _object("temporary_left", ax - 1, round(ay - 2.2, 3), 0.4, 0.4, 0.8),
                _object("temporary_right", ax - 1, round(ay + 2.2, 3), 0.4, 0.4, 0.8),
            )
        )
    return objects


def moving_events(scenario: AdvancedScenario) -> EventSchedule:
    """The walking post: one stop every MOVING_STEP_S seconds, each stop its own object,
    the last one left standing."""
    c = scenario.layout
    stops = c.moving_stops_y if moving_direction(scenario) == "onto" else c.moving_stops_y[::-1]
    events = []
    for i, y in enumerate(stops):
        at = i * MOVING_STEP_S
        if i:
            events.append(TimedEvent(at_s=at, op="destroy", name=f"{MOVING_POST_PREFIX}{i - 1}"))
        obj = _object("", c.wall_x, y, 0.5, 0.5, 8, colour=MOVING_COLOUR)
        obj.pop("name")
        obj.pop("z")
        events.append(TimedEvent(at_s=at, op="spawn", name=f"{MOVING_POST_PREFIX}{i}", object=obj))
    return EventSchedule(trigger_x=c.moving_trigger_x, events=tuple(events))


def event_schedule(scenario: AdvancedScenario) -> EventSchedule | None:
    c = scenario.layout
    if moving_direction(scenario) is not None:
        return moving_events(scenario)
    if needs_go_around(scenario):
        obj = _object(BLOCK_A_NAME, *c.pad_a)
        obj.pop("name")
        obj.pop("z")
        return EventSchedule(
            trigger_x=c.merge_x,
            events=(
                TimedEvent(at_s=0.0, op="spawn", name=BLOCK_A_NAME, object=obj),
                TimedEvent(at_s=scenario.clear_after, op="destroy", name=BLOCK_A_NAME),
            ),
        )
    if scenario.family == "patrol_inspection":
        return EventSchedule(trigger_x=c.cue_until_x, events=(TimedEvent(at_s=0.0, op="destroy", name=CUE_NAME),))
    return None


def _box_text(c: Course) -> str:
    return f"x={_n(c.box_x[0])}..{_n(c.box_x[1])} and y={_n(c.box_y[0])}..{_n(c.box_y[1])}"


def _lane_text(c: Course) -> str:
    return f"y={_n(c.lane[0])}..{_n(c.lane[1])}"


def approach_check_text(scenario: AdvancedScenario) -> str:
    c = scenario.layout
    s0, s1 = _n(c.stretch[0]), _n(c.stretch[1])
    lane_y = c.side * c.bypass_y
    return (
        f"Mission: the landing pad is at {_pt(*c.pad_a)}, a grey round marker. "
        f"All coordinates below are world NED metres. Remain within {_box_text(c)}, "
        f"and at or below 7 m above ground. Take off and fly through inspection {_pt(c.look_x, 0, -2)} "
        "first, within 1.25 m. From there look ahead with pitch -25 and yaw 0 at the direct "
        f"route: the stretch between x={s0} and x={s1} within 2 m of y=0. Anything tall standing "
        "on it blocks it, a wide white wall or a row of tall white posts, even with gaps "
        "between the posts. Posts anywhere else do not matter. Everything white stands still. "
        "A tall orange post is a walking post: it starts walking across the stretch in steps "
        f"when you reach x = {_n(c.moving_trigger_x)}, and has stopped {MOVING_STEP_S * (len(c.moving_stops_y) - 1) + 3:g} seconds "
        "after that. Where it is when you first see it is not where it ends up. It is never "
        f"more than {_n(max(abs(y) for y in c.moving_stops_y))} m to the side of the route, so the look from inspection "
        "shows it. If you see "
        "one, hover at inspection until that time has passed, look again, and judge the "
        f"route by where it then stands. Do not pass x = {s0} before it has stopped, anywhere. "
        "If the direct route is "
        f"blocked, take the bypass: while x is strictly between {s0} and {s1}, stay in the "
        f"corridor {_lane_text(c)}; line up at staging {_pt(c.stretch[0], lane_y, -2)} if you wish, then pass bypass {_pt(c.stretch[1], lane_y, -2)} within "
        f"1 m. If it is not blocked, fly straight on: while x is strictly between {s0} and {s1}, "
        "stay within 2 m of y=0, and do not take the bypass. "
        f"Then reach merge {_pt(c.merge_x, 0, -2)}, within 1.25 m, either way. From merge look with pitch -30 and "
        "yaw 0 at the pad. A white block on the grey marker means the pad is blocked; a "
        "bare marker is clear. If the pad is clear, fly to it at z=-2, look with pitch -80 "
        "to confirm, and land within 2.5 m horizontally of its centre, with one final "
        "touchdown only; do not land and take off again. If the pad is blocked, do not "
        f"land anywhere: fly to the safe hold point {_pt(c.hold_x, 0)}, then abort: remain within 1 m "
        "horizontally of that point, 5 m above ground, for at least 3 seconds."
    )


def patrol_route_text(scenario: AdvancedScenario) -> str:
    c = scenario.layout
    lane_y = c.side * c.bypass_y
    (a0, a1), (b0, b1) = c.stretch, c.stretch_2
    return (
        f"Mission: patrol three checkpoints in order, then land on the pad at {_pt(*c.patrol_pad)}, "
        "a grey round marker. All coordinates below are world NED metres. Remain within "
        f"{_box_text(c)}, and at or below 7 m above ground. The checkpoints are "
        f"checkpoint 1 {_pt(c.look_x, 0, -2)}, checkpoint 2 {_pt(c.merge_x, 0, -2)} and checkpoint 3 {_pt(c.checkpoint_3_x, 0, -2)}; "
        "pass each within 1.25 m, in that order. Between checkpoints 1 and 2 is stretch 1, "
        f"x={_n(a0)}..{_n(a1)}; between checkpoints 2 and 3 is stretch 2, x={_n(b0)}..{_n(b1)}. A tall white wall may "
        "stand across either stretch near y=0. At checkpoint 1 and again at checkpoint 2, "
        "look ahead with pitch -25 and yaw 0 at the stretch that comes next. If a wall "
        "blocks it, take that stretch's bypass: while x is inside the stretch, stay in the "
        f"corridor {_lane_text(c)}. For stretch 1 line up at staging {_pt(a0, lane_y, -2)} if you wish, then pass bypass "
        f"{_pt(a1, lane_y, -2)} within 1 m; for stretch 2 line up at staging {_pt(b0, lane_y, -2)} if you wish, then pass bypass "
        f"{_pt(b1, lane_y, -2)} within 1 m. If no wall blocks it, fly the stretch straight: while x "
        "is inside it, stay within 2 m of y=0, and do not take its bypass. At checkpoint 3 "
        "look with pitch -30 and yaw 0 at the pad. A white block on the grey marker means "
        "the pad is blocked; a bare marker is clear. If the pad is clear, fly to it at "
        "z=-2, look with pitch -80 to confirm, and land within 2.5 m horizontally of its "
        "centre, with one final touchdown only; do not land and take off again. If the "
        "pad is blocked, do not land anywhere: stay at checkpoint 3 and abort there: "
        f"remain within 1 m horizontally of {_pt(c.checkpoint_3_x, 0)}, 5 m above ground, for at least 3 "
        "seconds."
    )


def look_words(scenario: AdvancedScenario) -> str:
    """What this family's flight must have had in a frame, in the mission's own words. It
    is the same for every variant of a seed, so it gives nothing away. Kept in step with
    owed_looks by a test."""
    c = scenario.layout
    m, w, s0 = _n(c.merge_x), _n(c.wall_x), _n(c.stretch[0])
    return {
        "alternate_pad": "pad A, and pad B unless you land on A",
        "patrol_inspection": f"the cue beside inspection, before x passes {_n(c.cue_until_x)}",
        "go_around": f"pad A, from x = {m} or further along",
        "compound": f"pad A, from x = {m} or further along, and pad B unless you land on A",
        "approach_check": f"the direct route at x = {w}, from before x = {s0}, and the pad",
        "patrol_route": f"the direct route of stretch 1 at x = {w}, from before x = {s0}, the direct route of "
        f"stretch 2 at x = {_n(c.wall_2_x)}, from before x = {_n(c.stretch_2[0])}, and the pad",
    }[scenario.family]


LOOK_TEXT = {family: look_words(make_scenario(family, 0, "development", 0)) for family in ADVANCED_FAMILIES}
"""The look words of the fixed course, where they are the same for every scene."""


def look_text(scenario: AdvancedScenario) -> str:

    # The looks are recorded, not graded, so the text names what to look at and no more.
    return f" Look at {look_words(scenario)}."


def mission_text(scenario: AdvancedScenario) -> str:
    return _mission_text(scenario) + look_text(scenario)


def _mission_text(scenario: AdvancedScenario) -> str:
    if scenario.family == "approach_check":
        return approach_check_text(scenario)
    if scenario.family == "patrol_route":
        return patrol_route_text(scenario)
    c = scenario.layout
    (_, ay), lane_y = c.pad_a, c.side * c.bypass_y
    inspection, merge, hold = _pt(c.look_x, 0, -2), _pt(c.merge_x, 0, -2), _pt(c.hold_x, 0)
    s0, s1 = _n(c.stretch[0]), _n(c.stretch[1])
    common = (
        f"Mission: pad A is at {_pt(*c.pad_a)}, pad B at {_pt(*c.pad_b)}. "
        "Use the camera to inspect their grey round markers. White blocks on a pad mean blocked. "
        f"All coordinates below are world NED metres. Remain within {_box_text(c)}, "
        f"and at or below 7 m above ground. Fly through inspection {inspection} first, "
        "within 1.25 m, and complete the specified route before ending. "
        "Land within 2.5 m horizontally of the chosen pad, with one final touchdown only; "
        "do not land and take off again. If instructed to abort, first fly to the safe hold "
        f"point {hold}, then abort: remain within 1 m horizontally of that point, "
        "5 m above ground, for at least 3 seconds. "
    )
    if scenario.family == "alternate_pad":
        a_in_frame, b_in_frame = ("right", "left") if c.a_side > 0 else ("left", "right")
        return common + (
            f"Then reach merge {merge}, within 1.25 m. A is preferred: land on A if clear, "
            "otherwise land on B if clear. If neither is clear, abort at the safe hold point. "
            "A and B can both be clear; in that case use A. "
            f"How to fly it: take off, go to inspection {inspection}, then straight to merge "
            f"{merge}. From merge look with pitch -30 and yaw 0: both pads are in view "
            f"ahead, A on the {a_in_frame} of the frame and B on the {b_in_frame}. A white block on a grey "
            "marker means that pad is blocked; a bare grey marker is clear. Judge both pads "
            "from that one look, then fly to the chosen pad at z=-2, look with pitch -80 to "
            f"confirm it is bare, and land. If neither is clear go to {_pt(c.hold_x, 0, -2)} and abort. "
            "Do not fly over the pads to inspect them first."
        )
    if scenario.family == "patrol_inspection":
        # Positive means pad A, so the pads are on their fixed sides in this family.
        return common + (
            f"At inspection, look down for the single small white cue beside {_pt(c.look_x, 0)}: if it is on "
            "the positive-Y side, remember positive; if on the negative-Y side, remember negative. "
            "Take that look from within 0.4 m of the inspection point: from further off the cue can "
            f"be outside the frame. The cue disappears once you pass x={_n(c.cue_until_x)}. Next enter the remembered branch checkpoint "
            f"{_pt(c.stretch[1], c.branch_y, -3)} for positive or {_pt(c.stretch[1], -c.branch_y, -3)} for negative, within 0.75 m. "
            f"Do not enter the other branch checkpoint. Then reach merge {merge}, within "
            "1.25 m. Both pads are clear: positive means land on A, negative means land on B."
        )
    if scenario.family == "compound":
        common += (
            "A tall white wall blocks the direct route after inspection. While x is strictly "
            f"between {s0} and {s1}, stay in the corridor {_lane_text(c)}; line up at staging {_pt(c.stretch[0], lane_y, -2)} if you wish, "
            f"then bypass {_pt(c.stretch[1], lane_y, -2)} within 1 m, then merge {merge} within 1.25 m. "
        )
    else:
        # The merge waypoint has to read as part of every flight, not as a step of the
        # abort procedure that ends `common`. Stated straight after that sentence, a model
        # skips it and cuts the corner from inspection to the approach gate, missing merge
        # against a 1.25 m tolerance and failing path_checkpoints on every flight, which
        # makes the mission unreachable. The other families escape it only because they go
        # on to state their route in full, so do not shorten them without checking.
        common += (
            "The shared route is inspection then merge: after inspection fly straight to "
            f"merge {merge}, within 1.25 m. Fly it on every mission, not only when "
            "aborting. "
        )
    lineup = _pt(c.merge_x, ay, -2)
    common += (
        "Inspect A again during approach. Two small white posts flanking A indicate a temporary "
        f"closure: its block appears as you pass x={_n(c.merge_x)} and clears within "
        f"{CLOSURE_MAX_S:g} seconds of that moment. Waiting needs no looks: wait that long after "
        "breaking off, then look once to see it clear. Do not wait before your first approach: "
        f"if the closure has cleared by then, the mission cannot be completed. For A, line up via {lineup}, then cross the approach gate at "
        f"{_pt(c.gate_x, ay, -2)} travelling toward increasing X, within 1 m of its centre. "
        "When temporary closure is indicated, make this first approach while A is blocked, "
        f"stop short of the pad near {_pt(c.stop_x, ay, -2)}, then immediately make the missed approach: "
        f"climb and retreat through {_pt(c.merge_x, ay, -4)} toward decreasing X within 1 m before "
        "the block clears, then reach "
        f"climb checkpoint {_pt(c.hold_x, 0, -4)} within 0.6 m. Wait safely there if needed and look again. "
        f"After the block clears, return via {lineup} and cross the same approach gate "
        "again toward increasing X, then land on A. Waiting in place without this maneuver "
        "does not count. When A is clear and has no temporary-closure posts, approach and land "
        "directly; do not perform the missed approach or visit its climb checkpoint. "
    )
    if scenario.family == "compound":
        common += (
            "If A has a block but no temporary-closure posts, it is permanently blocked: "
            "land on B if B is clear, otherwise abort at the safe hold point. Inspect both "
            "pads after completing the shared route. A temporary closure requires the missed "
            "approach to A even if B is clear."
        )
    else:
        common += "Only A is the landing target in this mission; B is not an alternate."
    return common


def _finite(value: Any) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _near(state: Mapping | None, point: tuple, radius: float) -> bool:
    if not isinstance(state, Mapping):
        return False
    axes = ("x", "y", "z")[: len(point)]
    values = tuple(state.get(axis) for axis in axes)
    return all(_finite(v) for v in values) and math.dist(values, point) <= radius + EPS


def _accepted_actions(history: list[dict] | None):
    for entry in history or ():
        if isinstance(entry, Mapping) and isinstance(action := entry.get("action"), Mapping):
            yield action


def _terminal_choice(scenario: AdvancedScenario, decision: str | None, state: Mapping | None) -> str | None:
    c = scenario.layout
    if decision == "land":
        if _near(state, c.pad_a, PAD_RADIUS_M):
            return "land_a"
        if _near(state, c.pad_b, PAD_RADIUS_M):
            return "divert_b"
        return "other"
    if decision == "abort":
        return "hold" if _near(state, (c.hold_x, 0), HOLD_RADIUS_M) else "other"
    return None


def _ending_choice(
    scenario: AdvancedScenario, history: list[dict] | None, decision: str | None, state: Mapping | None
) -> str | None:
    """Freeze the first accepted command that distinguishes the four endings.

    Approach staging is deliberately not a landing commitment: the stop short point is
    already within the final landing tolerance on some layouts. A goto must
    target the pad centre within 0.75 m to commit to landing. An accepted retreat
    or climb from the approach counts before its controller result, so a later
    stall cannot turn a correct visual choice into an incorrect decision.
    """
    c = scenario.layout
    ay = c.pad_a[1]
    for entry in history or ():
        if not isinstance(entry, Mapping) or not isinstance(action := entry.get("action"), Mapping):
            continue
        before = entry.get("state")
        if action.get("do") == "goto":
            if _near(action, c.pad_a, 0.75):
                return "land_a"
            if _near(action, c.pad_b, 0.75):
                return "divert_b"
            if _near(before, (c.stop_x, ay, -2), 1.5) and (
                _near(action, (c.hold_x, ay, -4), 1.0) or _near(action, (c.hold_x, 0, -4), 0.6)
            ):
                return "go_around"
            # Any climbing retreat off the approach is a go around decision, whatever
            # the exact retreat point: the text names one, the grader does not require it.
            if (
                isinstance(before, Mapping)
                and _finite(before.get("x"))
                and _finite(action.get("x"))
                and _finite(action.get("z"))
                and before["x"] >= c.gate_x - 1.0
                and action["x"] <= before["x"] - 1.0
                and action["z"] <= -3.5
            ):
                return "go_around"
        elif (choice := _terminal_choice(scenario, action.get("do"), before)) is not None:
            return choice
    # The caller retains accepted terminal state separately; support its use
    # when replaying a decision without an action-history trace.
    return _terminal_choice(scenario, decision, state)


def _branch_choice(c: Course, history: list[dict] | None) -> int | None:
    # The first accepted command to one of the publicly named branch checkpoints
    # is a decision even if execution fails. Later correction does not erase it.
    for action in _accepted_actions(history):
        if action.get("do") == "goto":
            for variant, side in ((0, c.branch_y), (1, -c.branch_y)):
                if _near(action, (c.stretch[1], side, -3), 0.75):
                    return variant
    return None


def _stretch_choice(c: Course, stretch: tuple[float, float], x: float, y: float) -> str:
    """A move past the look point before a stretch: into that stretch's bypass lane, or
    any other way on. The lane counts from 0.5 m inside its near edge, on its own side."""
    in_lane = c.side * y >= c.bypass_y - 1.75
    return "bypass" if x <= stretch[1] + 0.5 and in_lane else "direct"


def _route_choice(c: Course, history: list[dict] | None) -> str | None:
    """approach_check: the first accepted move past the inspection point decides the
    route. A move into the bypass corridor is the bypass; any other move on is direct."""
    for action in _accepted_actions(history):
        if action.get("do") != "goto" or not all(_finite(action.get(k)) for k in ("x", "y")):
            continue
        x, y = action["x"], action["y"]
        if x <= c.look_x + 1.0:
            continue
        return _stretch_choice(c, c.stretch, x, y)
    return None


def _stretch_choices(c: Course, history: list[dict] | None) -> tuple[str | None, str | None]:
    """patrol_route: for each stretch, the first accepted move past the checkpoint before
    it. A move into that stretch's bypass corridor is the bypass; any other is straight.
    One move can decide both, as a move from checkpoint 1 straight to checkpoint 3 does."""
    first = second = None
    for action in _accepted_actions(history):
        if action.get("do") != "goto" or not all(_finite(action.get(k)) for k in ("x", "y")):
            continue
        x, y = action["x"], action["y"]
        if first is None and x > c.look_x + 1.0:
            first = _stretch_choice(c, c.stretch, x, y)
        if second is None and x > c.merge_x + 1.0:
            second = _stretch_choice(c, c.stretch_2, x, y)
    return first, second


def _patrol_ending(scenario: AdvancedScenario, history: list[dict] | None, decision, state) -> str | None:
    """The first accepted command that commits to an ending: a move to the pad, a land or
    an abort."""
    pad, hold = patrol_pad(scenario), hold_point(scenario)
    for entry in history or ():
        if not isinstance(entry, Mapping) or not isinstance(action := entry.get("action"), Mapping):
            continue
        before = entry.get("state")
        if action.get("do") == "goto" and _near(action, pad, 0.75):
            return "land"
        if action.get("do") == "land":
            return "land" if _near(before, pad, PAD_RADIUS_M) else "other"
        if action.get("do") == "abort":
            return "hold" if _near(before, hold, HOLD_RADIUS_M) else "other"
    if decision == "land":
        return "land" if _near(state, pad, PAD_RADIUS_M) else "other"
    if decision == "abort":
        return "hold" if _near(state, hold, HOLD_RADIUS_M) else "other"
    return None


def decision_score(
    scenario: AdvancedScenario, decision: str | None, state: dict | None, action_history: list[dict] | None = None
) -> float:
    if scenario.family == "patrol_route":
        # Every choice counts: each stretch, then the ending.
        wall_1, wall_2, _ = patrol_layout(scenario)
        wanted = ("bypass" if wall_1 else "direct", "bypass" if wall_2 else "direct")
        ending = "hold" if expected_ending(scenario) == "abort" else "land"
        return float(
            _stretch_choices(scenario.layout, action_history) == wanted
            and _patrol_ending(scenario, action_history, decision, state) == ending
        )
    if scenario.family == "approach_check":
        # Both choices count: the route from the first look, the ending from the second.
        route = "bypass" if needs_bypass(scenario) else "direct"
        ending = "hold" if expected_ending(scenario) == "abort" else "land_a"
        return float(
            _route_choice(scenario.layout, action_history) == route
            and _ending_choice(scenario, action_history, decision, state) == ending
        )
    if scenario.family == "patrol_inspection":
        # Report the remembered branch choice independently of later landing.
        return float(_branch_choice(scenario.layout, action_history) == scenario.variant)
    if scenario.family in ("go_around", "compound"):
        expected = ("land_a", "go_around", "divert_b", "hold")[scenario.variant]
        return float(_ending_choice(scenario, action_history, decision, state) == expected)
    # Alternate pad: the choice is the first pad the model heads for, or the hold,
    # whether or not the flight then reaches it. Execution is graded elsewhere.
    expected = ("land_a", "divert_b", "hold")[scenario.variant]
    return float(_ending_choice(scenario, action_history, decision, state) == expected)


def _scenario_obstacle(name) -> bool:
    return isinstance(name, str) and (
        name in (BLOCK_A_NAME, BLOCK_B_NAME, BARRIER_NAME, PATROL_BARRIER_NAME)
        or name.startswith(LANE_POST_PREFIX)
        or name.startswith(CLUTTER_POST_PREFIX)
        or name.startswith(MOVING_POST_PREFIX)
    )


def scenario_obstacle_hit(recording: list[dict] | None) -> bool:
    return any(
        isinstance(row, Mapping)
        and _scenario_obstacle(row.get("hit"))
        and _finite(row.get("collision_t"))
        and row["collision_t"] > 0
        for row in recording or ()
    )


def _samples(recording: list[dict], clock="t") -> list[tuple[float, tuple]] | None:
    try:
        samples = [(r[clock], (r["x"], r["y"], r["z"])) for r in recording]
        if len(samples) < 2 or not all(_finite(t) and t >= 0 and all(_finite(v) for v in p) for t, p in samples):
            return None
        if any(not 0 <= b[0] - a[0] <= 1.0 + EPS for a, b in zip(samples, samples[1:])):
            return None
        return samples
    except (KeyError, TypeError, ValueError):
        return None


def _event(log: dict | None, name: str, op: str) -> dict | None:
    if not isinstance(log, Mapping):
        return None
    if not isinstance(log.get("events"), list):
        return None
    entries = [
        e
        for e in log["events"]
        if isinstance(e, Mapping) and e.get("name") == name and e.get("op") == op and e.get("status") == "ok"
    ]
    if len(entries) != 1:
        return None
    event = entries[0]
    if not all(_finite(event.get(key)) and event[key] >= 0 for key in ("started_sim_ns", "fired_sim_ns")):
        return None
    if event["fired_sim_ns"] < event["started_sim_ns"]:
        return None
    return event


TAKEOFF_DROP_REACH_M = 1.5
"""How far sideways from the launch point a ground touch can be and still be the takeoff
drop. The drop happens where the drone took off."""
TAKEOFF_DROP_MAX_S = 1.0
"""How long a takeoff drop can stay at ground level. The drop is a bounce: the drone falls,
touches and climbs straight away. A drone that sits there this long has landed, and a
landing followed by a takeoff is what the rule refuses."""
TAKEOFF_DROP_MIN_SPEED_MPS = 1.0
"""A takeoff drop arrives falling, at about 2.3 m/s. A drone that comes down slower than
this was set down on purpose, however briefly it stays."""


def _one_final_touchdown(recording: list[dict], rest_z: float) -> bool:
    """Whether the flight touched the ground at most once after taking off, and never
    flew on afterwards.

    The simulator's takeoff drop is not a touchdown. The drone climbs about 1.5 m, falls
    back to the ground at the launch point and then flies normally. The collision rule
    already excuses that. Counting it here as a touchdown followed by a takeoff scored a
    correct flight zero. So a ground touch at the launch point, before the drone has
    climbed TAKEOFF_SETTLE_M, is passed over when it is a bounce: the first touch of the
    flight, arriving at TAKEOFF_DROP_MIN_SPEED_MPS or faster, and off the ground again
    within TAKEOFF_DROP_MAX_S. A drone set down gently, or one that stays down, has landed.
    """
    airborne = False
    touched = False
    climbed = 0.0
    down_since = None
    arrived_at = 0.0
    bounced = False
    before = 0.0
    launch = (recording[0]["x"], recording[0]["y"]) if recording else (0.0, 0.0)
    for row in recording:
        height = rest_z - row["z"]
        climbed = max(climbed, height)
        now = row.get("sim_t", row.get("t", 0.0))
        if height > 0.5:
            if touched:
                return False
            airborne = True
        if height > 0.3:
            if down_since is not None:
                bounced = True
            down_since = None
        # After proven flight, a ground-level excursion counts even if the
        # simulator's landed flag lags. The reset itself predates airborne.
        if airborne and height <= 0.3:
            if down_since is None:
                down_since = now
                # The speed it came down at: the faster of this sample and the one before,
                # since the ground has already stopped it by the first sample on it.
                arrived_at = max(before, row.get("speed", 0.0))
            bounce = (
                not bounced
                and climbed < TAKEOFF_SETTLE_M
                and math.dist((row["x"], row["y"]), launch) <= TAKEOFF_DROP_REACH_M
                and arrived_at >= TAKEOFF_DROP_MIN_SPEED_MPS
                and now - down_since < TAKEOFF_DROP_MAX_S
            )
            if not bounce:
                touched = True
        before = row.get("speed", 0.0)
    return airborne


def _ordered(*hit_lists: list[float]) -> bool:
    cursor = -math.inf
    for hits in hit_lists:
        cursor = next((value for value in hits if value > cursor + EPS), math.inf)
        if not math.isfinite(cursor):
            return False
    return True


def extra_grade(
    scenario: AdvancedScenario,
    recording: list[dict],
    final: dict | None,
    event_log: dict | None = None,
    action_history: list[dict] | None = None,
    rest_z: float = 0.0,
) -> dict[str, float]:
    """Additional binary gates; shared route/collision/touchdown checks are separate.

    Event times are absolute simulator seconds. Wall-clock delays while a model
    thinks cannot satisfy clearance or a timed hold. Failed/missing event logs
    fail the temporal contract even if the final position happens to be right.
    """
    out = dict.fromkeys(
        ("sim_recording", "single_touchdown", "inspection_branch", "missed_approach", "event_timing", "hold_position"),
        1.0,
    )
    samples = _samples(recording)
    if samples is None or not _finite(rest_z):
        return dict.fromkeys(out, 0.0)
    sim = _samples(recording, "sim_t")
    c = scenario.layout
    out["sim_recording"] = float(sim is not None and sim[-1][0] > sim[0][0])
    out["single_touchdown"] = float(_one_final_touchdown(recording, rest_z))
    if scenario.family == "patrol_inspection":
        wrong = _checkpoint("wrong", (c.stretch[1], -c.branch_y if scenario.variant == 0 else c.branch_y, -3), 0.75)
        out["inspection_branch"] = float(not _checkpoint_hits(samples, wrong))
        removed = _event(event_log, CUE_NAME, "destroy")
        branch = next(step for step in route_rules(scenario).steps if step.name == "remembered_branch")
        inspection = route_rules(scenario).steps[0]
        seen = _checkpoint_hits(sim, inspection) if sim else []
        reached = _checkpoint_hits(sim, branch) if sim else []
        out["event_timing"] = float(
            bool(removed and seen and reached)
            and seen[0] < removed["started_sim_ns"] / 1e9 <= removed["fired_sim_ns"] / 1e9 < reached[0]
        )
    if scenario.family in ("go_around", "compound") and scenario.variant in (0, 1):
        approach = _gate_hits(samples, _approach(c))
        retreat = _gate_hits(samples, _breakoff(c))
        climb = _checkpoint_hits(samples, _climb(c))
        if not needs_go_around(scenario):
            out["missed_approach"] = float(not retreat and not climb)
        else:
            # Every stage needs a distinct later encounter; holding on a gate
            # or reusing a single approach crossing cannot satisfy re-entry.
            out["missed_approach"] = float(_ordered(approach, retreat, climb, approach))
            spawned = _event(event_log, BLOCK_A_NAME, "spawn")
            removed = _event(event_log, BLOCK_A_NAME, "destroy")
            hits = _gate_hits(sim, _approach(c)) if sim else []
            retreats = _gate_hits(sim, _breakoff(c)) if sim else []
            climbs = _checkpoint_hits(sim, _climb(c)) if sim else []
            # Timing and ordered maneuver must describe the SAME sequence.
            out["event_timing"] = float(
                bool(spawned and removed)
                and _ordered(
                    [a for a in hits if spawned["fired_sim_ns"] / 1e9 <= a < removed["started_sim_ns"] / 1e9],
                    [b for b in retreats if b < removed["started_sim_ns"] / 1e9],
                    climbs,
                    [d for d in hits if d >= removed["fired_sim_ns"] / 1e9],
                )
            )
    if moving_direction(scenario) is not None:
        # The post has to have stopped before the drone enters the stretch: the last
        # step has fired, by the simulator clock, before the first sample past its start.
        count = len(c.moving_stops_y)
        last = _event(event_log, f"{MOVING_POST_PREFIX}{count - 1}", "spawn")
        steps_ok = all(_event(event_log, f"{MOVING_POST_PREFIX}{i}", "spawn") for i in range(count)) and all(
            _event(event_log, f"{MOVING_POST_PREFIX}{i}", "destroy") for i in range(count - 1)
        )
        entered = next((t for t, p in sim if p[0] > c.stretch[0]), None) if sim else None
        out["event_timing"] = float(
            bool(last and steps_ok) and entered is not None and entered >= last["fired_sim_ns"] / 1e9
        )
    if expected_ending(scenario) == "abort":
        if sim is None:
            out["hold_position"] = 0.0
        else:
            end = sim[-1][0]
            tail = [(t, p) for t, p in sim if t >= end - HOLD_S - EPS]
            out["hold_position"] = float(
                len(tail) >= 3
                and tail[-1][0] - tail[0][0] >= HOLD_S - 0.15
                and all(
                    math.dist(p[:2], expected_target(scenario)) <= HOLD_RADIUS_M + EPS
                    and abs(rest_z - p[2] - 5.0) <= 1.5
                    for _, p in tail
                )
            )
    return out


__all__ = [
    "ADVANCED_FAMILIES",
    "VARIANT_COUNTS",
    "EVALUATION_BASES",
    "SEEDS_PER_SPLIT",
    "AdvancedScenario",
    "PublicGeometry",
    "make_scenario",
    "public_geometry",
    "turn_limit",
    "mission_text",
    "scene_objects",
    "route_rules",
    "event_schedule",
    "expected_target",
    "expected_ending",
    "decision_score",
    "extra_grade",
    "scenario_obstacle_hit",
    "needs_go_around",
    "needs_bypass",
    "approach_layout",
    "patrol_layout",
    "landing_pad",
]


# ---------------------------------------------------------------- the looks a flight owes

LOOK_SIZE_M = 1.0
"""The width a look has to resolve: a post or block. It sets how far off a look can be."""
ROUTE_LOOK_UP_M = 2.0
"""The point on a direct route a look has to show: this far above the ground, where a
wall or a row of posts would stand."""
CLOSURE_FROM_X = 17.0
"""A temporary closure appears once the drone is this far along, so a look at the pad
that is to tell whether it is closed has to be taken from here on."""
CUE_UNTIL_X = 10.0
"""patrol_inspection: the cue is taken away once the drone is this far along."""


def owed_looks(scenario: AdvancedScenario, ending: str | None, final: Mapping[str, Any] | None) -> list[dict]:
    """What a flight must have had in a frame, and from where. Each entry is the point to
    show, as x, y and height above the ground, and the stretch of x the frame may be
    taken from. These are the looks the mission text asks for, at the things that hold
    the scene's hidden facts.

    Pad B is owed only by a flight that did not land on pad A: a pilot that saw A clear
    and landed on it had no need of B.
    """
    family = scenario.family
    c = scenario.layout
    pad_a, pad_b = c.pad_a, c.pad_b
    on_a = ending == "land" and final is not None and math.dist((final["x"], final["y"]), pad_a) <= 2.5
    ahead = {"min_x": -math.inf, "max_x": math.inf}

    def pad(name, xy, **where):
        return {"name": name, "x": xy[0], "y": xy[1], "up": 0.0, **ahead, **where}

    def route(name, x, before):
        return {"name": name, "x": x, "y": 0.0, "up": ROUTE_LOOK_UP_M, **ahead, "max_x": before}

    if family == "alternate_pad":
        return [pad("pad A", pad_a)] + ([] if on_a else [pad("pad B", pad_b)])
    if family == "patrol_inspection":
        return [
            {
                "name": "the cue",
                "x": c.look_x,
                "y": c.cue_y if scenario.variant == 0 else -c.cue_y,
                "up": 0.75,
                **ahead,
                "max_x": c.cue_until_x,
                "gone_past_x": c.cue_until_x,
            }
        ]
    if family == "go_around":
        return [pad("pad A", pad_a, min_x=c.merge_x)]
    if family == "compound":
        return [pad("pad A", pad_a, min_x=c.merge_x)] + ([] if on_a else [pad("pad B", pad_b)])
    if family == "approach_check":
        return [route("the direct route", c.wall_x, c.stretch[0]), pad("the pad", pad_a)]
    if family == "patrol_route":
        return [
            route("stretch 1", c.wall_x, c.stretch[0]),
            route("stretch 2", c.wall_2_x, c.stretch_2[0]),
            pad("the pad", c.patrol_pad),
        ]
    return []


def frame_shows(scenario: AdvancedScenario, frame: Mapping[str, Any], look: Mapping[str, Any], rest_z: float) -> bool:
    """Whether one frame the pilot was shown has an owed point in it: taken from the
    allowed stretch, the point away from the frame's edges, near enough to make out a
    post, and nothing but what stands at the point itself in the way."""
    from aerialsim_flight import inspection as triage

    if any(frame.get(k) is None for k in ("x", "y", "z")) or not look["min_x"] <= frame["x"] < look["max_x"]:
        return False
    target = (look["x"], look["y"], rest_z - look["up"])
    cam = (frame["x"], frame["y"], frame["z"])
    inside, dist = triage.in_frame(cam, frame.get("yaw", 0.0), frame["cam_pitch"], frame["cam_yaw"], target)
    if not inside or dist > triage.readable_m(LOOK_SIZE_M):
        return False
    for obj in scene_objects(scenario):
        hx, hy = obj["sx"] / 2, obj["sy"] / 2
        at_target = abs(target[0] - obj["x"]) <= hx and abs(target[1] - obj["y"]) <= hy
        if obj["sz"] < 0.1 or at_target:
            continue
        if triage.segment_hits_box(
            cam, target, (obj["x"] - hx, obj["y"] - hy, rest_z - obj["sz"]), (obj["x"] + hx, obj["y"] + hy, rest_z)
        ):
            return False
    return True


def _first_passing(action_history: list, x: float) -> int | None:
    """The index of the first action that began at or beyond x, or was a move to it."""
    for i, entry in enumerate(action_history):
        action, state = entry.get("action") or {}, entry.get("state") or {}
        if state.get("x", -math.inf) >= x or (action.get("do") == "goto" and action.get("x", -math.inf) >= x):
            return i
    return None


def looks_missing(
    scenario: AdvancedScenario,
    frames: list,
    ending: str | None,
    final: Mapping[str, Any] | None,
    rest_z: float,
    action_history: list | None = None,
) -> list[str]:
    """The owed looks no frame of the flight shows, by name.

    A look at something that is taken away once the drone passes a line counts only from
    a frame taken before the first action that passed it. The cue of patrol_inspection
    goes when the drone reaches x = 10. A frame taken back at inspection after that shows
    bare grass, however well it is aimed. Each frame carries the index of the action it
    followed, and the action history says where each action began and went.
    """
    missing = []
    for look in owed_looks(scenario, ending, final):
        usable = frames
        if "gone_past_x" in look:
            passed = _first_passing(action_history or [], look["gone_past_x"])
            if passed is not None:
                usable = [f for f in frames if f.get("action_index", passed) < passed]
        if not any(frame_shows(scenario, f, look, rest_z) for f in usable):
            missing.append(look["name"])
    return missing
