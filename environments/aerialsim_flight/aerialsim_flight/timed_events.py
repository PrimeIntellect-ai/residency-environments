"""Trusted scene changes driven by simulator timestamps, with replayable evidence.

The worker runs beside the trusted controller, never in the policy process.  Its
clock advances only when the simulator timestamp advances.  The controller must
pause physics between policy turns and synchronize the worker before taking a
frame.  Pure scheduling code is embedded unchanged in the standalone worker.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import signal
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

EVENT_CONFIG_PATH = "/tmp/flight_events_config.json"
EVENT_LOG_PATH = "/tmp/flight_events_log.json"
EVENT_READY_PATH = "/tmp/flight_events_ready.json"
EVENT_HEARTBEAT_PATH = "/tmp/flight_events_heartbeat.json"
EVENT_ERROR_PATH = "/tmp/flight_events_error.json"
EVENT_PID_PATH = "/tmp/flight_events.pid"
MAX_EVENT_BYTES = 128_000
MAX_EVENTS = 32
EVENT_TIMING_TOLERANCE_S = 0.25
EVENT_POLL_S = 0.02
EVENT_METRICS = ("events_complete", "events_timing", "events_triggered")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label + " must be a finite number")
    return float(value)


def _sim_ns(value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("simulator timestamp must be a positive integer in nanoseconds")
    return value


def normalize_schedule(raw):
    """Validate the JSON contract identically on the host and in the worker."""
    if not isinstance(raw, dict) or set(raw) != {"trigger_x", "events"}:
        raise ValueError("schedule needs only trigger_x and events")
    trigger = _number(raw["trigger_x"], "trigger_x")
    if not -30 <= trigger <= 40:
        raise ValueError("trigger_x is outside the park")
    events = raw["events"]
    if not isinstance(events, (list, tuple)) or not 1 <= len(events) <= MAX_EVENTS:
        raise ValueError("schedule needs between 1 and 32 events")
    clean, identities, live_state = [], set(), {}
    previous = -1.0
    for event in events:
        if (
            not isinstance(event, dict)
            or not {"at_s", "op", "name"} <= set(event)
            or set(event) - {"at_s", "op", "name", "object"}
        ):
            raise ValueError("event has missing or unknown fields")
        at = _number(event["at_s"], "event time")
        if not 0 <= at <= 1200 or at < previous:
            raise ValueError("event times must be ordered and between 0 and 1200 seconds")
        previous = at
        name, op = event["name"], event["op"]
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name) is None:
            raise ValueError("event object name must be a safe identifier")
        if op not in ("spawn", "destroy"):
            raise ValueError("event op must be spawn or destroy")
        if (at, name) in identities:
            raise ValueError("duplicate event time and object name")
        identities.add((at, name))
        if live_state.get(name) == op:
            raise ValueError("repeated object operation without its inverse")
        live_state[name] = op
        obj = event.get("object")
        if op == "destroy":
            if obj is not None:
                raise ValueError("destroy event must not contain an object")
        else:
            fields = {"asset", "x", "y", "sx", "sy", "sz"}
            if not isinstance(obj, dict) or not fields <= set(obj) or set(obj) - fields - {"colour"}:
                raise ValueError("spawn object has missing or unknown fields")
            if obj["asset"] not in ("Cube", "Cylinder"):
                raise ValueError("spawn asset must be Cube or Cylinder")
            obj = dict(obj)
            for axis, low, high in (("x", -30, 40), ("y", -20, 20)):
                obj[axis] = _number(obj[axis], axis)
                if not low <= obj[axis] <= high:
                    raise ValueError("spawn position is outside the park")
            for axis in ("sx", "sy", "sz"):
                obj[axis] = _number(obj[axis], axis)
                if not 0 < obj[axis] <= 30:
                    raise ValueError("spawn scale must be positive and at most 30 metres")
            if "colour" in obj:
                colour = obj["colour"]
                if (
                    not isinstance(colour, (list, tuple))
                    or len(colour) != 3
                    or any(type(c) is not int or not 0 <= c <= 255 for c in colour)
                ):
                    raise ValueError("colour must contain three integer RGB channels")
                obj["colour"] = list(colour)
        clean.append({"at_s": at, "op": op, "name": name, "object": obj})
    return {"trigger_x": trigger, "events": clean}


class TimedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    at_s: float
    op: Literal["spawn", "destroy"]
    name: str
    object: dict | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_event(cls, value):
        if isinstance(value, cls):
            return value
        return normalize_schedule({"trigger_x": 0, "events": [value]})["events"][0]


class EventSchedule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    trigger_x: float
    events: tuple[TimedEvent, ...]

    @model_validator(mode="before")
    @classmethod
    def validate_schedule(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            value = dict(value)
            events = value.get("events")
            if isinstance(events, (list, tuple)):
                value["events"] = [e.model_dump() if isinstance(e, TimedEvent) else e for e in events]
        return normalize_schedule(value)


class EventScheduler:
    """Deterministic state machine; apply_event returns the post-RPC sim timestamp."""

    def __init__(self, schedule, rest_z, apply_event):
        self.schedule = normalize_schedule(schedule)
        self.rest_z = _number(rest_z, "rest_z")
        self.apply_event = apply_event
        self.log = {
            "version": 1,
            "schedule": self.schedule,
            "rest_z": self.rest_z,
            "started_sim_ns": None,
            "epoch_sim_ns": None,
            "epoch_x": None,
            "epoch_z": None,
            "last_sim_ns": None,
            "status": "running",
            "events": [],
            "error": None,
        }

    def fail(self, error):
        self.log["status"] = "error"
        self.log["error"] = str(error)[:2000]

    def tick(self, sim_ns, x, z):
        if self.log["status"] in ("error", "stopped"):
            raise RuntimeError("event scheduler is no longer running")
        try:
            sim_ns = _sim_ns(sim_ns)
            x, z = _number(x, "x"), _number(z, "z")
            previous = self.log["last_sim_ns"]
            if previous is not None and sim_ns < previous:
                raise RuntimeError("simulator clock moved backwards")
            if self.log["started_sim_ns"] is None:
                self.log["started_sim_ns"] = sim_ns
            self.log["last_sim_ns"] = sim_ns
            if self.log["epoch_sim_ns"] is None:
                if x < self.schedule["trigger_x"] or z >= self.rest_z - 0.5:
                    return
                self.log.update(epoch_sim_ns=sim_ns, epoch_x=x, epoch_z=z)
            epoch = self.log["epoch_sim_ns"]
            while len(self.log["events"]) < len(self.schedule["events"]):
                index = len(self.log["events"])
                event = self.schedule["events"][index]
                due = epoch + round(event["at_s"] * 1_000_000_000)
                if sim_ns < due:
                    break
                item = {
                    "index": index,
                    "name": event["name"],
                    "op": event["op"],
                    "at_s": event["at_s"],
                    "scheduled_sim_ns": due,
                    "started_sim_ns": sim_ns,
                    "fired_sim_ns": None,
                    "actual_elapsed_s": None,
                    "status": "error",
                    "error": None,
                }
                self.log["events"].append(item)
                try:
                    if (sim_ns - due) / 1e9 > EVENT_TIMING_TOLERANCE_S:
                        raise RuntimeError("event exceeded simulator-time lateness tolerance")
                    fired_ns = _sim_ns(self.apply_event(event))
                    if fired_ns < sim_ns:
                        raise RuntimeError("simulator clock moved backwards during event")
                    item["fired_sim_ns"] = fired_ns
                    item["actual_elapsed_s"] = (fired_ns - epoch) / 1e9
                    self.log["last_sim_ns"] = sim_ns = fired_ns
                    if (fired_ns - due) / 1e9 > EVENT_TIMING_TOLERANCE_S:
                        raise RuntimeError("event RPC exceeded simulator-time lateness tolerance")
                    item["status"] = "ok"
                except Exception as exc:
                    item["error"] = str(exc)[:2000]
                    raise
            if len(self.log["events"]) == len(self.schedule["events"]):
                self.log["status"] = "complete"
        except Exception as exc:
            self.fail(exc)
            raise


def normalize_approach(raw):
    """Validate an approach trigger: the first time the drone is within radius_m sideways
    of one of the points and no more than below_m above the ground, spawn object at that
    point, once. Used by the search mission; the x trigger above is unchanged."""
    if not isinstance(raw, dict) or set(raw) != {"approach"}:
        raise ValueError("approach schedule needs only approach")
    spec = raw["approach"]
    if not isinstance(spec, dict) or set(spec) != {"points", "radius_m", "below_m", "name_prefix", "object"}:
        raise ValueError("approach needs points, radius_m, below_m, name_prefix and object")
    radius, below = _number(spec["radius_m"], "radius_m"), _number(spec["below_m"], "below_m")
    if not 0 < radius <= 20 or not 0 < below <= 20:
        raise ValueError("approach radius and height must be between 0 and 20 metres")
    prefix = spec["name_prefix"]
    if not isinstance(prefix, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,40}", prefix) is None:
        raise ValueError("approach name prefix must be a safe identifier")
    points = spec["points"]
    if not isinstance(points, (list, tuple)) or not 1 <= len(points) <= 8:
        raise ValueError("approach needs between 1 and 8 points")
    clean, labels = [], set()
    for point in points:
        if not isinstance(point, dict) or set(point) != {"label", "x", "y"}:
            raise ValueError("approach point needs label, x and y")
        label = point["label"]
        if not isinstance(label, str) or re.fullmatch(r"[A-Za-z0-9]{1,8}", label) is None or label in labels:
            raise ValueError("approach point labels must be short, safe and unique")
        labels.add(label)
        x, y = _number(point["x"], "x"), _number(point["y"], "y")
        if not -30 <= x <= 40 or not -20 <= y <= 20:
            raise ValueError("approach point is outside the park")
        clean.append({"label": label, "x": x, "y": y})
    obj = spec["object"]
    fields = {"asset", "sx", "sy", "sz"}
    if not isinstance(obj, dict) or not fields <= set(obj) or set(obj) - fields - {"colour"}:
        raise ValueError("approach object has missing or unknown fields")
    if obj["asset"] not in ("Cube", "Cylinder"):
        raise ValueError("approach asset must be Cube or Cylinder")
    obj = dict(obj)
    for axis in ("sx", "sy", "sz"):
        obj[axis] = _number(obj[axis], axis)
        if not 0 < obj[axis] <= 30:
            raise ValueError("approach object scale must be positive and at most 30 metres")
    if "colour" in obj:
        colour = obj["colour"]
        if (
            not isinstance(colour, (list, tuple))
            or len(colour) != 3
            or any(type(c) is not int or not 0 <= c <= 255 for c in colour)
        ):
            raise ValueError("colour must contain three integer RGB channels")
        obj["colour"] = list(colour)
    return {"approach": {"points": clean, "radius_m": radius, "below_m": below, "name_prefix": prefix, "object": obj}}


def approach_hit(spec, x, y, z, rest_z):
    """The first point the drone at (x, y, z) is close enough to and low enough over, or None."""
    if rest_z - z > spec["below_m"]:
        return None
    for point in spec["points"]:
        if math.hypot(x - point["x"], y - point["y"]) <= spec["radius_m"]:
            return point
    return None


class ApproachScheduler:
    """Fires the approach event at most once. apply_event returns the post-RPC sim time."""

    def __init__(self, schedule, rest_z, apply_event):
        self.schedule = normalize_approach(schedule)
        self.rest_z = _number(rest_z, "rest_z")
        self.apply_event = apply_event
        self.log = {
            "version": 1,
            "kind": "approach",
            "schedule": self.schedule,
            "rest_z": self.rest_z,
            "started_sim_ns": None,
            "last_sim_ns": None,
            "status": "running",
            "fired": None,
            "error": None,
        }

    def fail(self, error):
        self.log["status"] = "error"
        self.log["error"] = str(error)[:2000]

    def tick(self, sim_ns, x, y, z):
        if self.log["status"] in ("error", "stopped"):
            raise RuntimeError("approach scheduler is no longer running")
        try:
            sim_ns = _sim_ns(sim_ns)
            x, y, z = _number(x, "x"), _number(y, "y"), _number(z, "z")
            previous = self.log["last_sim_ns"]
            if previous is not None and sim_ns < previous:
                raise RuntimeError("simulator clock moved backwards")
            if self.log["started_sim_ns"] is None:
                self.log["started_sim_ns"] = sim_ns
            self.log["last_sim_ns"] = sim_ns
            if self.log["fired"] is not None:
                return
            spec = self.schedule["approach"]
            point = approach_hit(spec, x, y, z, self.rest_z)
            if point is None:
                return
            obj = dict(spec["object"], x=point["x"], y=point["y"])
            event = {"op": "spawn", "name": spec["name_prefix"] + point["label"], "object": obj}
            fired = {
                "label": point["label"],
                "name": event["name"],
                "seen_sim_ns": sim_ns,
                "x": x,
                "y": y,
                "z": z,
                "fired_sim_ns": None,
            }
            self.log["fired"] = fired
            fired_ns = _sim_ns(self.apply_event(event))
            if fired_ns < sim_ns:
                raise RuntimeError("simulator clock moved backwards during event")
            if (fired_ns - sim_ns) / 1e9 > EVENT_TIMING_TOLERANCE_S:
                raise RuntimeError("approach event RPC exceeded simulator-time lateness tolerance")
            fired["fired_sim_ns"] = fired_ns
            self.log["last_sim_ns"] = fired_ns
        except Exception as exc:
            self.fail(exc)
            raise


def _atomic_json(path, value):
    encoded = json.dumps(value, allow_nan=False).encode()
    if len(encoded) > MAX_EVENT_BYTES:
        raise ValueError("event evidence exceeded its size limit")
    temporary = path + ".tmp"
    # Root only: the log holds when and where the hidden events happen.
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
        out.write(encoded)
    os.replace(temporary, path)


def _solid_png(path, rgb):
    import struct
    import zlib

    size = 8
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as out:
        out.write(png)


def _texture_folder():
    """The folder scene textures are written in. A texture's name and colour say what is
    hidden in the scene, so only root and the simulator's user can enter it, and each
    texture is deleted once the simulator has it. A folder someone else made is refused."""
    import grp
    import os
    import stat

    folder = "/tmp/aerialsim_textures"
    if not os.path.lexists(folder):
        os.mkdir(folder, 0o750)
        os.chown(folder, 0, grp.getgrnam("airsim_user").gr_gid)
        os.chmod(folder, 0o750)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != 0 or found.st_mode & 0o007:
        raise RuntimeError("the texture folder is open to other users")
    return folder


def apply_sim_event(client, airsim, event, rest_z, origin=(0.0, 0.0)):
    """Make one scene change. origin is where the mission's (0, 0) sits in the simulator:
    the event gives the object's place in the mission's coordinates."""
    name = event["name"]
    if event["op"] == "destroy":
        if not client.simDestroyObject(name):
            raise RuntimeError("could not destroy " + name)
    else:
        obj = event["object"]
        pose = airsim.Pose(
            airsim.Vector3r(obj["x"] + origin[0], obj["y"] + origin[1], rest_z - obj["sz"] / 2),
            airsim.Quaternionr(0, 0, 0, 1),
        )
        spawned = client.simSpawnObject(
            name, obj["asset"], pose, airsim.Vector3r(obj["sx"], obj["sy"], obj["sz"]), False
        )
        if spawned != name:
            raise RuntimeError("could not spawn exact event object " + name)
        if obj.get("colour") is not None:
            import os

            texture = _texture_folder() + "/flight_event_" + name + ".png"
            _solid_png(texture, obj["colour"])
            try:
                coloured = client.simSetObjectMaterialFromTexture(name, texture)
            finally:
                if os.path.exists(texture):
                    os.remove(texture)
            if not coloured:
                raise RuntimeError("could not colour " + name)
    return int(client.getMultirotorState().timestamp)


def sync_events(client, timeout_s=10.0):
    """Call with physics paused; wait until due events precede the next frame."""
    import json
    import os
    import time

    target = int(client.getMultirotorState().timestamp)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if os.path.exists("/tmp/flight_events_error.json"):
            with open("/tmp/flight_events_error.json") as handle:
                error = json.load(handle)
            raise RuntimeError("timed event worker failed: " + str(error.get("error", error)))
        try:
            with open("/tmp/flight_events_heartbeat.json") as handle:
                heartbeat = json.load(handle)
        except FileNotFoundError:
            heartbeat = None
        if heartbeat is not None and heartbeat.get("error"):
            raise RuntimeError("timed event worker failed: " + str(heartbeat["error"]))
        if heartbeat is not None and type(heartbeat.get("sim_ns")) is int and heartbeat["sim_ns"] >= target:
            # Advancing while paused would make policy latency affect event time.
            if int(client.getMultirotorState().timestamp) != target:
                raise RuntimeError("simulator clock advanced while paused")
            return heartbeat
        time.sleep(0.01)
    raise RuntimeError("timed event worker did not catch up to the paused simulator")


def _worker_main():
    import cosysairsim as airsim

    scheduler = None
    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with open(EVENT_CONFIG_PATH, "rb") as handle:
            payload = handle.read(MAX_EVENT_BYTES + 1)
        if len(payload) > MAX_EVENT_BYTES:
            raise ValueError("event configuration exceeded its size limit")
        config = json.loads(payload)
        if not isinstance(config, dict) or not {"schedule", "rest_z"} <= set(config) <= {
            "schedule",
            "rest_z",
            "origin",
        }:
            raise ValueError("event configuration needs schedule and rest_z")
        # A mission flown at a site: origin is where its (0, 0) sits in the simulator.
        # The schedule, the trigger and the log all stay in the mission's coordinates.
        # Only the drone's position read here and the object placed there are moved.
        origin = config.get("origin", [0.0, 0.0])
        if not isinstance(origin, list) or len(origin) != 2:
            raise ValueError("event origin must be two numbers")
        origin = [_number(v, "origin") for v in origin]
        client = airsim.MultirotorClient(timeout_value=5)
        client.confirmConnection()
        apply = lambda event: apply_sim_event(client, airsim, event, config["rest_z"], origin)  # noqa: E731
        approach = isinstance(config["schedule"], dict) and "approach" in config["schedule"]
        if approach:
            scheduler = ApproachScheduler(config["schedule"], config["rest_z"], apply)
        else:
            scheduler = EventScheduler(config["schedule"], config["rest_z"], apply)
        ready = False
        while running:
            state = client.getMultirotorState()
            position = state.kinematics_estimated.position
            if approach:
                scheduler.tick(
                    int(state.timestamp), position.x_val - origin[0], position.y_val - origin[1], position.z_val
                )
            else:
                scheduler.tick(int(state.timestamp), position.x_val - origin[0], position.z_val)
            # Commit the event record before acknowledging its timestamp. A frame
            # therefore cannot observe a changed scene without persistent evidence.
            _atomic_json(EVENT_LOG_PATH, scheduler.log)
            _atomic_json(EVENT_HEARTBEAT_PATH, {"sim_ns": scheduler.log["last_sim_ns"], "error": None})
            if not ready:
                _atomic_json(EVENT_READY_PATH, {"pid": os.getpid(), "started_sim_ns": scheduler.log["started_sim_ns"]})
                ready = True
            time.sleep(EVENT_POLL_S)
        if scheduler.log["status"] == "running":
            scheduler.log["status"] = "stopped"
        _atomic_json(EVENT_LOG_PATH, scheduler.log)
    except Exception as exc:
        if scheduler is not None:
            scheduler.fail(exc)
            _atomic_json(EVENT_LOG_PATH, scheduler.log)
        _atomic_json(EVENT_ERROR_PATH, {"error": str(exc)[:2000]})
        raise


def parse_event_log(text):
    """Reject truncated, oversized or non-object evidence instead of guessing."""
    if not isinstance(text, (str, bytes)) or len(text.encode() if isinstance(text, str) else text) > MAX_EVENT_BYTES:
        return None
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def validate_event_log(schedule, log, recording):
    """Check every scheduled operation, its timing, and its recorded flight epoch.

    ``recording`` rows contain absolute simulator seconds as ``sim_t``.  Event
    observations are independently sampled at 50 Hz and recording at 10 Hz, so
    the trigger and final event may be bracketed within 0.25 simulator seconds.
    """
    result = {key: 0.0 for key in EVENT_METRICS}
    try:
        raw = schedule.model_dump(mode="json") if isinstance(schedule, EventSchedule) else schedule
        expected = normalize_schedule(raw)
        if not isinstance(log, dict) or log.get("version") != 1 or log.get("error"):
            return result
        if normalize_schedule(log.get("schedule")) != expected or log.get("status") != "complete":
            return result
        ground = _number(log["rest_z"], "rest_z")
        start, epoch, last = (_sim_ns(log[field]) for field in ("started_sim_ns", "epoch_sim_ns", "last_sim_ns"))
        if (
            not start <= epoch <= last
            or _number(log["epoch_x"], "epoch_x") < expected["trigger_x"]
            or _number(log["epoch_z"], "epoch_z") >= ground - 0.5
        ):
            return result
        if not isinstance(recording, list) or len(recording) < 2:
            return result
        times = [_number(row["sim_t"], "recording simulator time") for row in recording]
        if any(b < a for a, b in zip(times, times[1:])):
            return result
        epoch_s = epoch / 1e9
        tolerance = EVENT_TIMING_TOLERANCE_S
        if not times[0] - tolerance <= epoch_s <= times[-1]:
            return result
        # Match the first observed trigger, not an arbitrary later visit. The
        # worker may see a crossing one telemetry sample before/after recording.
        triggers = [
            row
            for row in recording
            if _number(row["x"], "x") >= expected["trigger_x"] and _number(row["z"], "z") < ground - 0.5
        ]
        if not triggers or abs(triggers[0]["sim_t"] - epoch_s) > tolerance:
            return result
        result["events_triggered"] = 1.0
        rows = log.get("events")
        if not isinstance(rows, list) or len(rows) != len(expected["events"]):
            return result
        previous = epoch
        for index, (event, item) in enumerate(zip(expected["events"], rows)):
            if (
                not isinstance(item, dict)
                or item.get("index") != index
                or item.get("name") != event["name"]
                or item.get("op") != event["op"]
                or item.get("at_s") != event["at_s"]
                or item.get("status") != "ok"
                or item.get("error")
            ):
                return result
            due = epoch + round(event["at_s"] * 1e9)
            began, fired = _sim_ns(item["started_sim_ns"]), _sim_ns(item["fired_sim_ns"])
            if (
                item.get("scheduled_sim_ns") != due
                or not previous <= began <= fired <= last
                or began < due
                or fired / 1e9 > times[-1]
            ):
                return result
            if (fired - due) / 1e9 > tolerance or abs(
                _number(item["actual_elapsed_s"], "event elapsed") - (fired - epoch) / 1e9
            ) > 1e-6:
                return result
            previous = fired
        result["events_complete"] = result["events_timing"] = 1.0
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return result


def validate_approach_log(schedule, log, recording):
    """Check an approach event against the recording. Returns approach_event 1.0 when the
    log is clean and agrees with where the recording shows the drone, whether or not the
    event fired, plus approach_fired and the label of the pad that was blocked.

    The worker samples at about 50 Hz and the recorder at 10 Hz, so agreement allows
    EVENT_TIMING_TOLERANCE_S of simulator time and the distance the drone covers in it."""
    result = {"approach_event": 0.0, "approach_fired": 0.0, "label": None}
    try:
        expected = normalize_approach(schedule)
        spec = expected["approach"]
        if not isinstance(log, dict) or log.get("version") != 1 or log.get("kind") != "approach":
            return result
        if log.get("error") or log.get("status") != "stopped":
            return result
        if normalize_approach(log.get("schedule")) != expected:
            return result
        rest = _number(log["rest_z"], "rest_z")
        if not isinstance(recording, list) or len(recording) < 2:
            return result
        times = [_number(row["sim_t"], "recording simulator time") for row in recording]
        if any(b < a for a, b in zip(times, times[1:])):
            return result
        tolerance = EVENT_TIMING_TOLERANCE_S
        slack = 2.0  # metres covered in the tolerance at the fastest leg speed, rounded up
        loose = dict(spec, radius_m=spec["radius_m"] - slack, below_m=spec["below_m"] - slack)
        fired = log.get("fired")
        if fired is None:
            # Never fired: the recording must never have been clearly inside the trigger.
            if any(approach_hit(loose, row["x"], row["y"], row["z"], rest) for row in recording):
                return result
            result["approach_event"] = 1.0
            return result
        point = next((p for p in spec["points"] if p["label"] == fired.get("label")), None)
        if point is None or fired.get("name") != spec["name_prefix"] + point["label"]:
            return result
        seen, done = _sim_ns(fired["seen_sim_ns"]), _sim_ns(fired["fired_sim_ns"])
        if not seen <= done or (done - seen) / 1e9 > tolerance:
            return result
        # Where the worker says the drone was must itself be inside this point's trigger.
        if approach_hit(dict(spec, points=[point]), fired["x"], fired["y"], fired["z"], rest) is None:
            return result
        seen_s = seen / 1e9
        if not times[0] - tolerance <= seen_s <= times[-1] + tolerance:
            return result
        near = min(recording, key=lambda row: abs(row["sim_t"] - seen_s))
        if abs(near["sim_t"] - seen_s) > tolerance:
            return result
        if math.dist((near["x"], near["y"], near["z"]), (fired["x"], fired["y"], fired["z"])) > slack:
            return result
        # And it must be the first time: nothing clearly inside any trigger before then.
        if any(
            approach_hit(loose, row["x"], row["y"], row["z"], rest)
            for row in recording
            if row["sim_t"] < seen_s - tolerance
        ):
            return result
        result.update(approach_event=1.0, approach_fired=1.0, label=point["label"])
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return result


_RUNTIME_NAMES = (
    "EVENT_CONFIG_PATH",
    "EVENT_LOG_PATH",
    "EVENT_READY_PATH",
    "EVENT_HEARTBEAT_PATH",
    "EVENT_ERROR_PATH",
    "MAX_EVENT_BYTES",
    "MAX_EVENTS",
    "EVENT_TIMING_TOLERANCE_S",
    "EVENT_POLL_S",
)
EVENT_SOURCE = (
    "import json, math, os, re, signal, time\n"
    + "\n".join(f"{name} = {globals()[name]!r}" for name in _RUNTIME_NAMES)
    + "\n\n"
)
EVENT_SOURCE += (
    "\n\n".join(
        inspect.getsource(obj)
        for obj in (
            _number,
            _sim_ns,
            normalize_schedule,
            EventScheduler,
            normalize_approach,
            approach_hit,
            ApproachScheduler,
            _atomic_json,
            _solid_png,
            _texture_folder,
            apply_sim_event,
            _worker_main,
        )
    )
    + '\n\nif __name__ == "__main__":\n    _worker_main()\n'
)
EVENT_SYNC_SOURCE = inspect.getsource(sync_events)

START_EVENTS = f"""set -e
# The schedule is hidden from the program: root only.
chmod 600 {EVENT_CONFIG_PATH}
: > /tmp/flight_events_worker.log
chmod 600 /tmp/flight_events_worker.log
rm -f {EVENT_LOG_PATH} {EVENT_READY_PATH} {EVENT_HEARTBEAT_PATH} {EVENT_ERROR_PATH}
nohup /usr/bin/python3 -u /tmp/flight_events.py > /tmp/flight_events_worker.log 2>&1 &
event_pid=$!
echo "$event_pid" > {EVENT_PID_PATH}
for event_try in $(seq 1 100); do
  test ! -s {EVENT_ERROR_PATH} || exit 1
  kill -0 "$event_pid" 2>/dev/null || exit 1
  test ! -s {EVENT_READY_PATH} || exit 0
  sleep 0.1
done
kill "$event_pid" 2>/dev/null || true
exit 1
"""

STOP_EVENTS = f"""set -e
test -s {EVENT_PID_PATH} || exit 0
event_pid=$(cat {EVENT_PID_PATH})
case "$event_pid" in ''|*[!0-9]*) exit 1 ;; esac
event_command=$(ps -p "$event_pid" -o args= 2>/dev/null || true)
case "$event_command" in
  *'/tmp/flight_events.py'*) ;;
  *) rm -f {EVENT_PID_PATH}; exit 0 ;;
esac
kill "$event_pid" 2>/dev/null || true
for event_try in $(seq 1 100); do
  if ! kill -0 "$event_pid" 2>/dev/null; then
    rm -f {EVENT_PID_PATH}
    exit 0
  fi
  event_state=$(ps -p "$event_pid" -o stat= 2>/dev/null || true)
  case "$event_state" in *Z*) rm -f {EVENT_PID_PATH}; exit 0 ;; esac
  sleep 0.1
done
kill -9 "$event_pid" 2>/dev/null || true
rm -f {EVENT_PID_PATH}
echo '{{"error":"event worker did not stop cleanly"}}' > {EVENT_ERROR_PATH}
exit 1
"""
