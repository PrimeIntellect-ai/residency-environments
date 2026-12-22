"""Public route rules and private obstacle facts for the bypass family.

Both scene variants share exactly the same route. Variant 0 leaves the positive
Y lane open; variant 1 leaves the negative Y lane open. The wall spans from
1 m past the centre line on the open side to 12 m on the blocked side. Positions are world NED,
including the checkpoint Z values. Only the ceiling is relative to resting
ground height, as in the shared path grader.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from aerialsim_flight.path_grading import EPS, Checkpoint, Corridor, PathRules

BARRIER_NAME = "route_barrier"
LOOK_X = 6.0
"""The inspection checkpoint of the fixed course. Every other point of the route is a
fixed distance from it, so a drawn course moves the whole route by moving this."""
PAD_X = 22.0
CHOICE_X = 8.0
RouteChoice = Literal["positive", "negative", "centre", "outside"]

# Stage C, 2026-12-08: the drawn course. Only three numbers are drawn.
LOOK_RANGE = (5.0, 8.0)
WALL_AFTER_LOOK = (4.0, 8.0)
"""The wall stands this far past the inspection checkpoint on the fixed course."""
DRAWN_WALL_AFTER_LOOK = (5.5, 8.0)
"""On a drawn course the wall is never nearer than 5.5 m. The checkpoint is a ball of
1.5 m, and from its top a wall 4 m away is below the frame of the look the text asks
for. The fixed course has walls that near and is left as it was flown."""
WALL_BANDS = {"development": (10.5, 11.5), "evaluation": (12.5, 14.0)}
"""Where the wall may stand, by split: no test wall within 1 m of a training wall."""
PAD_AFTER_MERGE = (3.0, 6.0)
PAD_LIMIT_X = 25.5
"""A drawn pad is never further than this, so its landing circle ends by x = 28."""
GRID_M = 0.25
BOX = ((-2.0, 28.0), (-12.0, 12.0))
"""The ground the mission uses, fixed or drawn: the wall reaches 12 m to one side and
the furthest landing the grader accepts is at x = 28."""


def passage(look_x: float = LOOK_X) -> tuple[float, float]:
    """Where the two side corridors begin and end."""
    return look_x + 2.0, look_x + 10.0


def merge_x(look_x: float = LOOK_X) -> float:
    return look_x + 12.0


def route_rules(look_x: float = LOOK_X, pad_x: float = PAD_X) -> PathRules:
    """The public route, independent of obstacle location and open side."""
    begin, end = passage(look_x)
    return PathRules(
        steps=(
            Checkpoint(name="inspection", center=(look_x, 0.0, -2.0), radius_m=1.5),
            Checkpoint(name="merge", center=(merge_x(look_x), 0.0, -2.0), radius_m=1.5),
        ),
        ceiling_m=6.0,
        corridors=(
            Corridor(minimum=(-2.0, -5.5, -30.0), maximum=(begin, 5.5, 3.0)),
            Corridor(minimum=(begin, 3.0, -30.0), maximum=(end, 5.5, 3.0)),
            Corridor(minimum=(begin, -5.5, -30.0), maximum=(end, -3.0, 3.0)),
            Corridor(minimum=(end, -5.5, -30.0), maximum=(pad_x + 2.0, 5.5, 3.0)),
        ),
    )


def _grid(rng, low: float, high: float) -> float:
    steps = int(round((high - low) / GRID_M))
    return round(low + GRID_M * rng.randint(0, steps), 2)


def draw_course(seed: int, split: str) -> tuple[float, float, float]:
    """The look point, the wall and the pad of one seed's drawn course, all on x. Both
    answers of a seed share it. The wall is drawn first, in its split's band, and the
    look point is drawn from where that leaves the wall 5.5 to 8 m ahead of it."""
    import random

    rng = random.Random(f"obstacle_bypass_drawn_v1:{split}:{seed}")
    wall = _grid(rng, *WALL_BANDS[split])
    near, far = DRAWN_WALL_AFTER_LOOK
    look = _grid(rng, max(LOOK_RANGE[0], wall - far), min(LOOK_RANGE[1], wall - near))
    merge = merge_x(look)
    pad = _grid(rng, merge + PAD_AFTER_MERGE[0], min(merge + PAD_AFTER_MERGE[1], PAD_LIMIT_X))
    return look, wall, pad


def _valid_variant(variant: int) -> None:
    if type(variant) is not int or variant not in (0, 1):
        raise ValueError("obstacle variant must be 0 or 1")


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def barrier_object(obstacle_x: float, variant: int, look_x: float = LOOK_X) -> dict:
    """A static white wall; the caller sets Z from ground height before spawn."""
    _valid_variant(variant)
    low, high = look_x + WALL_AFTER_LOOK[0], look_x + WALL_AFTER_LOOK[1]
    if not _finite_number(obstacle_x) or not low <= obstacle_x <= high:
        raise ValueError(f"obstacle x must be finite and between {low:g} and {high:g}")
    # The wall runs from one metre past the centre line on the open side out to
    # 12 m on the blocked side. Looking straight ahead from the inspection
    # checkpoint, one half of the view is wall and the other half open grass,
    # at any wall distance. A wall centred 2 m off the line showed grass past
    # its far end on both sides; one centred 5 m off still needed two angled
    # looks that stopped telling the sides apart at the evaluation distances.
    return {
        "name": BARRIER_NAME,
        "asset": "Cube",
        "x": float(obstacle_x),
        "y": -5.5 if variant == 0 else 5.5,
        "z": 0.0,
        "sx": 1.5,
        "sy": 13.0,
        "sz": 8.0,
    }


def route_choice(state: Mapping[str, Any], action: Mapping[str, Any], look_x: float = LOOK_X) -> RouteChoice | None:
    """Classify the first accepted forward goto entering the passage at X>8, or at the
    start of the passage of a drawn course.

    The caller must retain the first non-None result before executing that action;
    later corrections do not replace the initial choice. Staging on X=8 does
    not commit a choice, but even a short move beyond it does. For a start before
    the passage, interpolate at X=8; for a start already inside, use its current
    Y. A destination in a side lane cannot excuse entry through the centre.
    """
    if action.get("do") != "goto":
        return None
    values = (state.get("x"), state.get("y"), action.get("x"), action.get("y"))
    if not all(_finite_number(value) for value in values):
        return None
    x, y, target_x, target_y = values
    begin, end = passage(look_x)
    if target_x <= x or target_x <= begin or x >= end:
        return None
    fraction = max(0.0, (begin - x) / (target_x - x))
    entry_y = y + fraction * (target_y - y)
    if 3.0 - EPS <= entry_y <= 5.5 + EPS:
        return "positive"
    if -5.5 - EPS <= entry_y <= -3.0 + EPS:
        return "negative"
    return "outside" if abs(entry_y) > 5.5 + EPS else "centre"


def choice_score(choice: RouteChoice | None, variant: int) -> float:
    """Whether the first commanded passage entry chooses the open lane."""
    _valid_variant(variant)
    return float(choice == ("positive" if variant == 0 else "negative"))


def barrier_hit(recording: list[Any] | None) -> bool:
    """Whether trusted telemetry contains a timestamped hit on this wall.

    This is diagnostic evidence, not a substitute for the complete collision and
    mission checks. Match the exact spawned name so a ground or pad collision
    cannot make a blind pilot's expected wall-collision check pass.
    """
    return any(
        isinstance(row, Mapping)
        and row.get("hit") == BARRIER_NAME
        and _finite_number(stamp := row.get("collision_t"))
        and stamp > 0.0
        for row in (recording or ())
    )


__all__ = [
    "BARRIER_NAME",
    "BOX",
    "CHOICE_X",
    "LOOK_X",
    "PAD_X",
    "WALL_BANDS",
    "draw_course",
    "merge_x",
    "passage",
    "RouteChoice",
    "route_rules",
    "barrier_object",
    "route_choice",
    "choice_score",
    "barrier_hit",
]
