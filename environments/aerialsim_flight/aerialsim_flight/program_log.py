"""A long mission flown as a program, turned into what its grader reads.

The filtered proxy writes one JSON line per mark, camera frame that came back, refused or
failed capture and orders arrival (rpc_proxy.CALL_LOG). The long-mission graders read an action history and
a frames log in the shape the visual environment builds turn by turn. This module makes
that shape from the proxy's log, and makes the per-flight settings the proxy reads.

Nothing here trusts the program. A mark only says what the drone API was about to do;
every position and time comes from the proxy's own reading of the simulator. A report is
checked with the mission's own parse_report, and one that fails is left out, the way the
visual environment leaves out a reply it could not use.
"""

from __future__ import annotations

import json
import math

from aerialsim_flight import delivery as dlv
from aerialsim_flight import orders as cho
from aerialsim_flight import twotrip as ttr
from aerialsim_flight.taskset import touched_down

MAX_LOG_LINES = 5000
"""More lines than any honest flight writes: a flight has at most a few hundred calls."""

STATE_KEYS = ("x", "y", "z", "vx", "vy", "vz", "yaw", "landed", "sim_t")

RAW_TRACK_S = 0.5
"""On raw motors, two-trip's battery is measured along the recorded flight, one straight
piece per this many seconds of it."""


def mission_config(mission, scene, rest_z: float, flight: int, camera_pitch: float, frames: bool = True) -> dict:
    """What the proxy needs for one flight of a long mission. A new flight number makes
    the proxy start a fresh record. With frames off the proxy refuses every capture."""
    config = {
        "flight": flight,
        "family": mission.FAMILY,
        "frame_budget": int(mission.FRAME_BUDGET),
        "camera": [float(camera_pitch), 0.0],
        "orders": None,
        "frames": bool(frames),
    }
    if mission is cho:
        trigger = scene.trigger()
        if trigger is not None:
            x, y = cho.LAYOUTS[scene.layout]["checkpoints"][trigger]
            config["orders"] = {
                "trigger": [float(x), float(y)],
                "radius_m": float(cho.VISIT_RADIUS_M),
                "alt_m": [float(cho.VISIT_ALT_M[0]), float(cho.VISIT_ALT_M[1])],
                "rest_z": float(rest_z),
                "text": cho.order_text(scene),
            }
    return config


SHORT_FRAME_BUDGET = 30
"""Frames one program flight of a shorter family may take. A long mission has its own
budget. Each frame is kept so the grader can see what the program looked at, so there has
to be a ceiling, and this is more than twice the 12 a turn by turn flight is shown."""


def short_config(family: str, flight: int, camera_pitch: float, frames: bool = True) -> dict:
    """What the proxy needs for one flight of a shorter family: no orders, the frame
    budget above. With this the proxy logs the program's calls and every frame it took, as
    it does for a long mission, so the flight can be graded on the looks its text asks
    for. With frames off the proxy refuses every capture."""
    return {
        "flight": flight,
        "family": family,
        "frame_budget": SHORT_FRAME_BUDGET,
        "camera": [float(camera_pitch), 0.0],
        "orders": None,
        "frames": bool(frames),
    }


def camera_off_config(flight: int) -> dict:
    """For a short mission flown with frames withheld: the proxy refuses every capture,
    so the program flies as blind as the agent that wrote it."""
    return {"flight": flight, "family": None, "frame_budget": 0, "camera": [0.0, 0.0], "orders": None, "frames": False}


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _state(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {}
    for key in STATE_KEYS:
        value = raw.get(key)
        if key == "landed":
            out[key] = bool(value)
        elif _finite(value):
            out[key] = float(value)
        else:
            return None
    return out


def parse_call_log(raw: bytes | str) -> list[dict]:
    """The proxy's log as a list of checked entries. A line that is not a well formed
    entry ends the log there: the proxy writes whole lines, so anything else means the
    log was cut short, and nothing after it can be trusted to be in order."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    out: list[dict] = []
    for line in text.splitlines()[:MAX_LOG_LINES]:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            break
        kind = entry.get("kind") if isinstance(entry, dict) else None
        if kind == "mark":
            state = _state(entry.get("state"))
            if state is None or not isinstance(entry.get("do"), str) or not isinstance(entry.get("args"), dict):
                break
            out.append({"kind": "mark", "do": entry["do"], "args": entry["args"], "state": state})
        elif kind == "frame":
            state = _state(entry.get("state"))
            if state is None or not all(_finite(entry.get(k)) for k in ("cam_pitch", "cam_yaw", "after")):
                break
            out.append(
                {
                    "kind": "frame",
                    "n": int(entry.get("n", 0)),
                    "after": int(entry["after"]),
                    "state": state,
                    "cam_pitch": float(entry["cam_pitch"]),
                    "cam_yaw": float(entry["cam_yaw"]),
                }
            )
        elif kind == "frame_refused":
            out.append({"kind": "frame_refused"})
        elif kind == "frame_failed":
            out.append({"kind": "frame_failed"})
        elif kind == "orders":
            if not _finite(entry.get("after")):
                break
            out.append({"kind": "orders", "after": int(entry["after"])})
        else:
            break
    return out


def final_landing_t(recording: list[dict], rest: float) -> float | None:
    """When the drone came down for the last time, if the flight ended on the ground: the
    first sample of the final stretch at ground level, however short, after a flight."""
    start = None
    for row in reversed(recording):
        if rest - row["z"] > dlv.GROUND_M:
            return start
        start = row["sim_t"]
    return None  # never left the ground


def program_history(
    entries: list[dict],
    mission=None,
    frames_on: bool = True,
    recording: list[dict] | None = None,
    rest: float | None = None,
    track: bool = True,
) -> dict:
    """The action history and frames log a long-mission grader reads, from the proxy's log.

    actions: one entry per mark, {"action", "state", "sim_t"}, with the state where the
    proxy found the drone as the mark arrived, so the state before that action. A report
    that the mission's parse_report refuses is left out, and its error kept.
    frames: one entry per logged capture, tied to the action it followed. With frames
    withheld the grader gets none, as in the visual environment.

    With a recording, two things follow, on the drone API and on raw motors alike. The
    history ends with an "end" action where the flight ended, as a turn by turn flight
    ends with its landing or its hold. Without it a program whose last call was its report
    looked like a flight that reported and then did nothing, and a correct hold failed.
    And a report filed after the final landing began is not counted, since the mission
    asks for the report before the landing.

    track is for raw motors, where the program flies itself and marks only the mission's
    own actions. For two-trip, whose battery is the straight distance between the states
    around each action, the recorded flight is then put in between the marks, so the
    battery measures the path flown.

    mission is None for the shorter families, which file no report. Their history is
    read for one thing, the looks: which frames were taken before the drone first passed
    a line. With track the recorded flight is put in between the marks there too, so a
    drone that crossed the line inside one call, or on its own motors, is seen to have.
    """
    actions: list[dict] = []
    frames: list[dict] = []
    rejected: list[str] = []
    not_counted: list[str] = []
    index_of: dict[int, int] = {}
    # On raw motors a recharge is only a call: the program has to have set the drone down
    # itself. The drone API's recharge is sent from the air and makes the descent.
    recharge_needs_ground = bool(track and recording and rest is not None and mission is ttr)
    # Only a mission with a report needs to know when the final landing began.
    landed_t = final_landing_t(recording, rest) if mission is not None and recording and rest is not None else None
    mark = -1
    for entry in entries:
        if entry["kind"] == "mark":
            mark += 1
            action = {"do": entry["do"], **entry["args"]}
            if entry["do"] == "report" and mission is not None:
                action, err = mission.parse_report(entry["args"])
                if action is not None and landed_t is not None and entry["state"]["sim_t"] >= landed_t:
                    action, err = None, "it was filed after the final landing"
                if action is None:
                    rejected.append(err)
                    index_of[mark] = len(actions) - 1
                    continue
            if (
                entry["do"] == "recharge"
                and recharge_needs_ground
                and not touched_down(
                    [r for r in recording if r.get("sim_t", math.inf) <= entry["state"]["sim_t"]], rest
                )
            ):
                # Within 0.3 m of the base and still was enough, so a hover 0.25 m over the
                # pad swapped the battery. A recharge is made on the ground.
                not_counted.append("a recharge was called with the drone not set down on the ground")
                index_of[mark] = len(actions) - 1
                continue
            index_of[mark] = len(actions)
            state = entry["state"]
            actions.append(
                {"action": action, "state": {k: v for k, v in state.items() if k != "sim_t"}, "sim_t": state["sim_t"]}
            )
        elif entry["kind"] == "frame" and frames_on:
            state = entry["state"]
            frames.append(
                {
                    "sim_t": state["sim_t"],
                    "x": state["x"],
                    "y": state["y"],
                    "z": state["z"],
                    "yaw": state["yaw"],
                    "cam_pitch": entry["cam_pitch"],
                    "cam_yaw": entry["cam_yaw"],
                    "action_index": index_of.get(entry["after"], -1),
                }
            )
    if recording:
        actions, remap = _with_recorded_flight(actions, recording, track and (mission is ttr or mission is None))
        for f in frames:
            if f["action_index"] >= 0:
                f["action_index"] = remap[f["action_index"]]
    refused = sum(1 for e in entries if e["kind"] == "frame_refused")
    failed = sum(1 for e in entries if e["kind"] == "frame_failed")
    return {
        "actions": actions,
        "frames": frames,
        "rejected_reports": rejected,
        "refused_frames": refused,
        "failed_frames": failed,
        "calls_not_counted": not_counted,
    }


def _track_state(row: dict) -> dict:
    return {"x": row["x"], "y": row["y"], "z": row["z"], "landed": bool(row.get("landed", False))}


def _with_recorded_flight(actions: list[dict], recording: list[dict], track: bool) -> tuple[list[dict], list[int]]:
    """The marks of a raw flight, with an "end" action at the flight's last sample and, if
    track, a "fly" action every RAW_TRACK_S of the recording between them. Returns the
    new list and where each old action went."""
    out: list[dict] = []
    remap: list[int] = []
    rows = [r for r in recording if all(_finite(r.get(k)) for k in ("x", "y", "z", "sim_t"))]
    k = 0
    last_t = -math.inf

    def fly_until(t: float) -> None:
        nonlocal k, last_t
        while k < len(rows) and rows[k]["sim_t"] < t:
            row = rows[k]
            k += 1
            if track and row["sim_t"] >= last_t + RAW_TRACK_S:
                out.append({"action": {"do": "fly"}, "state": _track_state(row), "sim_t": row["sim_t"]})
                last_t = row["sim_t"]

    for entry in actions:
        fly_until(entry["sim_t"])
        remap.append(len(out))
        out.append(entry)
        last_t = entry["sim_t"]
    fly_until(math.inf)
    if rows:
        out.append({"action": {"do": "end"}, "state": _track_state(rows[-1]), "sim_t": rows[-1]["sim_t"]})
    return out, remap


def battery_ran_out(scene, actions: list[dict], final: dict | None, rest: float) -> bool:
    """Two-trip: whether the battery ran out in the air, by the visual environment's rule.
    Battery is the straight distance between the states before and after each action; the
    state after an action is the one the next began from, or the final state."""
    used = 0.0
    for i, entry in enumerate(actions):
        after = actions[i + 1]["state"] if i + 1 < len(actions) else final
        if after is None:
            return False
        if ttr.overran(scene, used, entry["state"], after):
            return True
        used, _ = ttr.battery_step(scene, used, entry["action"], entry["state"], after, rest)
    return False
