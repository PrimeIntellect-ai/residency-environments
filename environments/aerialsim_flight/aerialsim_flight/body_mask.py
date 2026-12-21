"""Where the drone's own body hides the view. Made by a script: do not edit by hand.

The camera hangs under the front of the drone. Looking ahead or steeply down, nothing of
the drone is in the picture. Turned to the side or backward, its arms, rotors and legs
cross the picture near the level of the horizon. A thing in one of those directions is
behind the drone's body and the pilot cannot see it, whatever the geometry says.

SPANS says which directions are covered. A direction is two angles measured against the
drone: degrees round from straight ahead, right positive, and degrees above level. For
each whole degree above level, SPANS lists the stretches round from ahead that are
covered, each as [from, to).

Measured 2026-12-03 from 312 depth pictures, a hover 8 m up with nothing else within
8 m: runs/body_mask_2026-12-03, probe5.py and build_mask.py. One sighting of something
nearer than 1.5 m marks a direction, the map is the same left and right, and it is
widened by 3 degrees on every side for a drone that leans a little.
"""

from __future__ import annotations

import math

MARGIN_DEG = 3
LEAST_TURN_DEG = 79
"""Nothing is covered closer to straight ahead than this."""
LOWEST_DEG, HIGHEST_DEG = -32, 34
"""Nothing is covered below or above these angles from level."""
HIGHEST_MEASURED_DEG = 60
"""No picture was taken above this. Directions above it count as covered: unknown."""

SPANS = {
    -32: [[-123, -115], [115, 123]],
    -31: [[-124, -115], [115, 124]],
    -30: [[-124, -115], [115, 124]],
    -29: [[-124, -115], [115, 124]],
    -28: [[-124, -115], [115, 124]],
    -27: [[-124, -115], [115, 124]],
    -26: [[-125, -115], [115, 125]],
    -25: [[-125, -115], [115, 125]],
    -24: [[-126, -115], [115, 126]],
    -23: [[-126, -115], [115, 126]],
    -22: [[-127, -115], [115, 127]],
    -21: [[-137, -115], [115, 137]],
    -20: [[-149, -110], [110, 149]],
    -19: [[-155, -104], [104, 155]],
    -18: [[-160, -99], [99, 160]],
    -17: [[-164, -95], [95, 164]],
    -16: [[-167, -93], [93, 167]],
    -15: [[-169, -90], [90, 169]],
    -14: [[-171, -88], [88, 171]],
    -13: [[-173, -86], [86, 173]],
    -12: [[-176, -84], [84, 176]],
    -11: [[-176, -82], [82, 176]],
    -10: [[-176, -121], [-116, -80], [80, 116], [121, 176]],
    -9: [[-176, -121], [-113, -79], [79, 113], [121, 176]],
    -8: [[-176, -79], [79, 176]],
    -7: [[-180, -79], [79, 180]],
    -6: [[-180, -79], [79, 180]],
    -5: [[-180, -79], [79, 180]],
    -4: [[-180, -79], [79, 180]],
    -3: [[-180, -79], [79, 180]],
    -2: [[-180, -79], [79, 180]],
    -1: [[-180, -79], [79, 180]],
    0: [[-180, -79], [79, 180]],
    1: [[-180, -79], [79, 180]],
    2: [[-180, -79], [79, 180]],
    3: [[-180, -79], [79, 180]],
    4: [[-180, -79], [79, 180]],
    5: [[-180, -79], [79, 180]],
    6: [[-180, -79], [79, 180]],
    7: [[-180, -79], [79, 180]],
    8: [[-180, -79], [79, 180]],
    9: [[-180, -151], [-139, -126], [-111, -79], [79, 111], [126, 139], [151, 180]],
    10: [[-180, -158], [-111, -79], [79, 111], [158, 180]],
    11: [[-180, -161], [-112, -79], [79, 112], [161, 180]],
    12: [[-180, -162], [-112, -80], [80, 112], [162, 180]],
    13: [[-180, -164], [-113, -81], [81, 113], [164, 180]],
    14: [[-180, -165], [-113, -83], [83, 113], [165, 180]],
    15: [[-180, -166], [-117, -85], [85, 117], [166, 180]],
    16: [[-180, -166], [-121, -88], [88, 121], [166, 180]],
    17: [[-180, -166], [-126, -90], [90, 126], [166, 180]],
    18: [[-180, -166], [-132, -92], [92, 132], [166, 180]],
    19: [[-180, -166], [-132, -95], [95, 132], [166, 180]],
    20: [[-180, -166], [-132, -98], [98, 132], [166, 180]],
    21: [[-180, -166], [-132, -101], [101, 132], [166, 180]],
    22: [[-180, -166], [-148, -141], [-132, -105], [105, 132], [141, 148], [166, 180]],
    23: [[-180, -166], [-149, -137], [-132, -111], [111, 132], [137, 149], [166, 180]],
    24: [[-180, -166], [-151, -137], [-132, -119], [119, 132], [137, 151], [166, 180]],
    25: [[-180, -165], [-152, -137], [-131, -124], [124, 131], [137, 152], [165, 180]],
    26: [[-180, -165], [-152, -137], [137, 152], [165, 180]],
    27: [[-180, -165], [-152, -137], [137, 152], [165, 180]],
    28: [[-180, -165], [-152, -137], [137, 152], [165, 180]],
    29: [[-180, -165], [-152, -137], [137, 152], [165, 180]],
    30: [[-180, -165], [-152, -138], [138, 152], [165, 180]],
    31: [[-175, -165], [-152, -141], [141, 152], [165, 175]],
    32: [[-174, -165], [165, 174]],
    33: [[-173, -165], [165, 173]],
}


def covered(round_deg: float, above_deg: float) -> bool:
    """Whether the drone's body is in the way in this direction. round_deg is degrees
    round from straight ahead, either sign, any size. above_deg is degrees above level,
    negative below."""
    if above_deg >= HIGHEST_MEASURED_DEG:
        return True
    turn = (round_deg + 180.0) % 360.0 - 180.0
    return any(a <= turn < b for a, b in SPANS.get(math.floor(above_deg), ()))


def hides(cam, heading_deg: float, target) -> bool:
    """Whether the drone's body is between the camera at cam and the point target. NED
    metres. heading_deg is where the drone faces, not where the camera is turned."""
    dx, dy, dz = (t - c for t, c in zip(target, cam))
    flat = math.hypot(dx, dy)
    if flat == 0 and dz == 0:
        return False
    round_deg = math.degrees(math.atan2(dy, dx)) - heading_deg
    return covered(round_deg, math.degrees(math.atan2(-dz, flat)))
