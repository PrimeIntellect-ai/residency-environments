"""Sit between a flight program and the simulator, passing only flight calls.

Usage: python3 rpc_proxy.py [listen_port] [sim_port] [api|raw]

The submitted program talks to the listen port. Calls on the allowed
list go through to the simulator. Anything else comes back as an error
and never reaches the simulator, so a program that breaks out of Python
still cannot move the drone by hand or change the world.

The last argument picks the list. api is the drone API in drone.py. raw
is the sensors and motors API in raw.py, and nothing that flies the drone
for the program or tells it where the drone is. In raw mode every motor
command is also written to MOTOR_LOG with the time it arrived, which is
how a flight shows whether the program kept flying or the firmware took
over.

The proxy also keeps the trusted record a long mission is graded on. The drone API
sends one local call, aerialsimMark, before each thing it does: take off, go to, look,
report, drop, recharge and the rest. The proxy answers it itself, never forwards it,
and writes the call to CALL_LOG together with where the drone is, read by the proxy
on its own connection to the simulator. The program cannot reach that connection or
the log, so a mark is only the program's claim of what it is about to do; where the
drone was comes from the proxy. Every camera capture is logged the same way with the
camera's angle, and refused once the mission's frame budget is spent. For changed
orders the proxy decides when the new orders arrive, by the same rule as the grader,
and hands them to the program when it asks with a messages mark. MISSION_CONFIG, written
by the environment before each flight, turns all of this on; without it marks are
answered and nothing is logged.
"""

import json
import math
import os
import socket
import socketserver
import sys
import threading
import time

import msgpack

LISTEN_PORT = 41452
SIM_HOST = "127.0.0.1"
SIM_PORT = 41451

# Every call the drone API makes, and nothing else. Derived from the client methods used
# in drone.py, and a test keeps the two in step: a call the API makes but this list omits
# is refused mid-flight, so the same program behaves differently under grading than it
# does in the agent's own sandbox.
ALLOWED_CALLS = {
    # connection handshake
    "ping",
    "getServerVersion",
    "getMinRequiredClientVersion",
    # control
    "enableApiControl",
    "armDisarm",
    "takeoff",
    "hover",
    "moveToZ",
    "moveToPosition",
    "moveByVelocity",
    "moveByVelocityZ",
    "moveByRollPitchYawThrottle",
    "moveByAngleRatesThrottle",
    "moveOnPath",
    # reading and camera
    "getMultirotorState",
    "simGetImages",
    "simSetCameraPose",
}

HANDSHAKE = {"ping", "getServerVersion", "getMinRequiredClientVersion"}

# Every call raw.py makes, and nothing else. No takeoff, no position moves, no hover and no
# getMultirotorState: those would fly the drone for the program or hand it its position,
# and this mode is there to find out whether the program can do both itself.
RAW_CALLS = HANDSHAKE | {
    "isApiControlEnabled",
    "enableApiControl",
    "armDisarm",
    "getImuData",
    "getBarometerData",
    "getMagnetometerData",
    "getGpsData",
    "getRotorStates",
    "moveByMotorPWMs",
    "simGetImages",
    # Points the camera for a long mission's look. It moves only the camera and reads nothing.
    "simSetCameraPose",
}

MODES = {"api": ALLOWED_CALLS, "raw": RAW_CALLS}

MOTOR_LOG = "/tmp/motor_log.txt"
"""One line per motor command in raw mode: arrival time, the four motor values, the hold."""

# Calls the drone API can make that the proxy refuses on purpose. A graded program may
# not reset the world or put the drone somewhere by hand: that is how it would fake a
# finished mission. Listed so that a new call in drone.py has to be classified rather
# than quietly refused.
REFUSED_ON_PURPOSE = {
    "reset",
}

# Calls the proxy answers itself and never forwards. The drone API marks what it is about
# to do with this one; see the module docstring.
MARK = "aerialsimMark"
LOCAL_CALLS = {MARK}

MISSION_CONFIG = "/tmp/mission_config.json"
"""Written by the environment before each flight. Its flight number changing is what tells
the proxy a new flight has begun."""
CALL_LOG = "/tmp/program_calls.jsonl"
"""One JSON line per mark, frame, refused frame and orders arrival, in order."""
FRAME_DIR = "/tmp/program_frames"
"""The image of each logged frame, as N.png, so the agent can be shown what it saw."""

REQUEST = 0
RESPONSE = 1


def split_frames(unpacker, pending: bytearray, base: int) -> tuple[list[tuple[object, bytes]], int]:
    """Every complete message in the unpacker, each with exactly its own bytes.

    pending holds the bytes not yet forwarded, base is the stream offset of
    pending[0]. Messages are taken one at a time so a forbidden call that
    arrives in the same read as an allowed one is cut out on its own.
    """
    frames = []
    for message in unpacker:
        end = unpacker.tell()
        frames.append((message, bytes(pending[: end - base])))
        del pending[: end - base]
        base = end
    return frames, base


def deny(msgid, method: str) -> bytes:
    return msgpack.packb([RESPONSE, msgid, f"{method} is not allowed", None], use_bin_type=True)


def allowed_request(message, allowed: set[str] = ALLOWED_CALLS) -> tuple[bool, object, str]:
    """Whether this frame is a request the drone API is allowed to make.

    Returns (allowed, message id, method name). Anything that is not a
    plain allowlisted request is refused, including notifications and
    frames that do not look like requests at all.
    """
    if not isinstance(message, (list, tuple)) or len(message) != 4:
        return False, None, "malformed frame"
    if message[0] != REQUEST:
        return False, None, f"message type {message[0]!r}"
    method = message[2]
    if isinstance(method, bytes):
        method = method.decode("utf-8", "replace")
    if not isinstance(method, str):
        return False, message[1], "unreadable method name"
    return method in allowed, message[1], method


def motor_line(message, now: float) -> str | None:
    """The motor log line for a motor command, or None for any other call."""
    if message[2] not in ("moveByMotorPWMs", b"moveByMotorPWMs"):
        return None
    args = message[3]
    try:
        values = [float(v) for v in args[:5]]
    except (TypeError, ValueError, IndexError):
        return None
    if len(values) != 5:
        return None
    return " ".join([f"{now:.4f}"] + [f"{v:.4f}" for v in values]) + "\n"


ALLOWED = ALLOWED_CALLS
MOTOR_OUT = None
MOTOR_LOCK = threading.Lock()


def log_motors(message) -> None:
    if MOTOR_OUT is None:
        return
    line = motor_line(message, time.time())
    if line is None:
        return
    with MOTOR_LOCK:
        MOTOR_OUT.write(line)
        MOTOR_OUT.flush()


def quaternion_pitch_yaw(q: dict) -> tuple[float, float]:
    """Pitch and yaw in degrees from a Cosys-AirSim quaternion map."""
    w, x, y, z = (float(q.get(k, 0.0)) for k in ("w_val", "x_val", "y_val", "z_val"))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return pitch, yaw


def state_from(reply: dict) -> dict:
    """The drone's state from a getMultirotorState reply: position, speed, yaw, landed,
    and sim_t, the simulator clock in seconds the recorder also uses."""
    k = reply["kinematics_estimated"]
    p, v = k["position"], k["linear_velocity"]
    _, yaw = quaternion_pitch_yaw(k["orientation"])
    return {
        "x": float(p["x_val"]),
        "y": float(p["y_val"]),
        "z": float(p["z_val"]),
        "vx": float(v["x_val"]),
        "vy": float(v["y_val"]),
        "vz": float(v["z_val"]),
        "yaw": yaw,
        "landed": reply.get("landed_state") == 1,
        "sim_t": float(reply["timestamp"]) / 1e9,
    }


# A mission flown at a site. The mission's x and y are measured from the drone's start, and
# the simulator's are not, so the proxy adds the site origin to every position a program
# sends and takes it off every position a program reads. A site moves a mission and never
# turns it: speeds, directions, headings and angles pass unchanged, and so does z.
POINT_REQUESTS = {"moveToPosition", "moveOnPath"}
"""Calls that send a point in the park. Every other allowed call sends none."""
POINT_REPLIES = {"getMultirotorState", "simGetImages"}
"""Calls whose reply holds a point in the park. Every other allowed call's reply holds none."""


def flight_origin(config: dict | None) -> tuple[float, float] | None:
    """Where the mission's (0, 0) sits in the simulator, or None when it is not placed."""
    origin = (config or {}).get("origin")
    if origin is None:
        return None
    if (
        not isinstance(origin, (list, tuple))
        or len(origin) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in origin)
    ):
        raise ValueError("the site origin must be two numbers")
    return float(origin[0]), float(origin[1])


def _moved(point: dict, dx: float, dy: float) -> None:
    """Move one point, a map with x_val and y_val, in place."""
    point["x_val"] = float(point["x_val"]) + dx
    point["y_val"] = float(point["y_val"]) + dy


def outside_box(message, box) -> bool:
    """Whether a move names a point outside the area its mission text gives, in the
    mission's coordinates. box is [[x0, x1], [y0, y1]]. A call not shaped as the drone
    API makes it raises, and is refused for that."""
    (x0, x1), (y0, y1) = box
    params = message[3]
    if message[2] == "moveToPosition":
        points = [(params[0], params[1])]
    else:
        points = [(point["x_val"], point["y_val"]) for point in params[0]]
    return any(not (x0 <= float(x) <= x1 and y0 <= float(y) <= y1) for x, y in points)


def request_to_world(message, origin: tuple[float, float]) -> bytes:
    """A request that sends a point, packed again with the point in the simulator's
    coordinates. Raises when the call is not shaped as the drone API makes it, so a
    point the proxy cannot find is refused and never passed on as it came."""
    _, msgid, method, params = message
    params = list(params)
    if method == "moveToPosition":
        x, y = params[0], params[1]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (x, y)):
            raise ValueError("a move needs numbers for x and y")
        params[0], params[1] = float(x) + origin[0], float(y) + origin[1]
    elif method == "moveOnPath":
        path = [dict(point) for point in params[0]]
        for point in path:
            _moved(point, origin[0], origin[1])
        params[0] = path
    else:
        raise ValueError(f"{method} sends no point")
    return msgpack.packb([REQUEST, msgid, method, params], use_bin_type=True)


def reply_to_mission(method: str, message, origin: tuple[float, float]) -> bytes:
    """A reply that holds a point, packed again with the point in the mission's
    coordinates. An error reply holds no point and is packed as it came. Raises when a
    point that should be there is not, so the caller can close the connection: a
    simulator position must never reach a program that was told mission coordinates."""
    kind, msgid, error, result = message
    if error is None:
        if method == "getMultirotorState":
            _moved(result["kinematics_estimated"]["position"], -origin[0], -origin[1])
            collision = result["collision"]
            _moved(collision["position"], -origin[0], -origin[1])
            _moved(collision["impact_point"], -origin[0], -origin[1])
        elif method == "simGetImages":
            for image in result:
                _moved(image["camera_position"], -origin[0], -origin[1])
        else:
            raise ValueError(f"{method} holds no point")
    return msgpack.packb([kind, msgid, error, result], use_bin_type=True)


def state_to_mission(state: dict, config: dict | None) -> dict:
    """The proxy's own reading of the drone, in the mission's coordinates."""
    origin = flight_origin(config)
    if origin is None:
        return state
    return {**state, "x": state["x"] - origin[0], "y": state["y"] - origin[1]}


class SimReader:
    """The proxy's own connection to the simulator, for reading where the drone is. Plain
    msgpack-rpc on one socket, one call at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sock = None
        self.next_id = 1 << 20
        self.unpacker = msgpack.Unpacker(raw=False, strict_map_key=False)

    def call(self, method: str, *params):
        with self.lock:
            if self.sock is None:
                self.sock = socket.create_connection((SIM_HOST, SIM_PORT), timeout=10)
            msgid = self.next_id
            self.next_id += 1
            self.sock.sendall(msgpack.packb([REQUEST, msgid, method, list(params)], use_bin_type=True))
            while True:
                for message in self.unpacker:
                    if isinstance(message, (list, tuple)) and len(message) == 4 and message[1] == msgid:
                        if message[2] is not None:
                            raise RuntimeError(str(message[2]))
                        return message[3]
                data = self.sock.recv(65536)
                if not data:
                    self.sock = None
                    raise OSError("simulator closed the connection")
                self.unpacker.feed(data)


READER = None


def read_state() -> dict:
    """Where the drone is now, read by the proxy itself. Tests replace this."""
    global READER
    if READER is None:
        READER = SimReader()
    return state_from(READER.call("getMultirotorState", ""))


class Flight:
    """What the proxy keeps about the current flight. Reset when MISSION_CONFIG's flight
    number changes, which the environment does before every flight."""

    def __init__(self, config: dict | None) -> None:
        self.config = config
        self.marks = 0
        self.frames = 0
        camera = (config or {}).get("camera", [0.0, 0.0])
        self.camera = [float(camera[0]), float(camera[1])]
        self.orders_due = False
        self.last_state: dict | None = None
        """Where the drone was at the mark before this one."""
        self.images: dict = {}
        """Message id of a forwarded capture, mapped to its frame entry, logged once its
        image comes back."""


FLIGHT = Flight(None)
FLIGHT_LOCK = threading.Lock()


def current_flight() -> Flight:
    """The flight now under way, starting a new record when the config says a new one began."""
    global FLIGHT
    try:
        with open(MISSION_CONFIG) as f:
            config = json.load(f)
    except (OSError, ValueError):
        config = None
    if config is not None and (FLIGHT.config or {}).get("flight") != config.get("flight"):
        FLIGHT = Flight(config)
    return FLIGHT


def write_log(entry: dict) -> None:
    with open(CALL_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def visiting(state: dict, orders: dict) -> bool:
    """Whether the drone is over the changed orders' trigger now."""
    return (
        math.dist((state["x"], state["y"]), orders["trigger"]) <= orders["radius_m"]
        and orders["alt_m"][0] <= orders["rest_z"] - state["z"] <= orders["alt_m"][1]
    )


def passed_over(before: dict | None, after: dict, orders: dict) -> bool:
    """The changed orders' trigger, the same rule as orders.passed_over, from the config:
    the straight move between two marks took the drone over the trigger, or left it there."""
    if visiting(after, orders):
        return True
    if before is None:
        return False
    # Any point of the move inside the radius and the height band, not only the closest:
    # the same test as orders._crossed.
    ax, ay, az = before["x"], before["y"], before["z"]
    dx, dy, dz = after["x"] - ax, after["y"] - ay, after["z"] - az
    fx, fy = ax - orders["trigger"][0], ay - orders["trigger"][1]
    radius = orders["radius_m"]
    z_low, z_high = orders["rest_z"] - orders["alt_m"][1], orders["rest_z"] - orders["alt_m"][0]
    a, b, c = dx * dx + dy * dy, 2 * (fx * dx + fy * dy), fx * fx + fy * fy - radius * radius
    if a == 0.0:
        if c > 0.0:
            return False
        lo, hi = 0.0, 1.0
    else:
        disc = b * b - 4 * a * c
        if disc < 0.0:
            return False
        root = math.sqrt(disc)
        lo, hi = max(0.0, (-b - root) / (2 * a)), min(1.0, (-b + root) / (2 * a))
    if lo > hi:
        return False
    if dz != 0.0:
        t0, t1 = sorted(((z_low - az) / dz, (z_high - az) / dz))
        return max(lo, t0) <= min(hi, t1)
    return z_low <= az <= z_high


def on_mark(params) -> object:
    """A mark from the drone API: log it with where the drone is, and answer it."""
    if not isinstance(params, (list, tuple)) or len(params) != 2 or not isinstance(params[0], str):
        raise ValueError("a mark is what the drone is about to do and its arguments")
    do, args = params
    if not isinstance(args, dict):
        raise ValueError("mark arguments must be a map")
    with FLIGHT_LOCK:
        flight = current_flight()
        if flight.config is None:
            return None
        state = state_to_mission(read_state(), flight.config)
        index = flight.marks
        flight.marks += 1
        orders = flight.config.get("orders")
        if orders and not flight.orders_due and passed_over(flight.last_state, state, orders):
            # This state is where the previous action left the drone, so the orders arrive
            # after that action, as the grader works it out from the same log. On the first
            # mark of a flight there is no previous action and the index is -1: on raw
            # motors a program flies to the trigger before it marks anything.
            flight.orders_due = True
            write_log({"kind": "orders", "after": index - 1, "sim_t": state["sim_t"]})
        flight.last_state = state
        write_log({"kind": "mark", "i": index, "do": do, "args": args, "state": state, "sim_t": state["sim_t"]})
        if do == "messages":
            return [orders["text"]] if orders and flight.orders_due else []
        return None


def on_camera_pose(params) -> None:
    """Keep the camera angle the program last set, for the frames it then captures."""
    try:
        pose = params[1]
        pitch, yaw = quaternion_pitch_yaw(pose["orientation"])
    except (TypeError, KeyError, IndexError, ValueError):
        return
    with FLIGHT_LOCK:
        FLIGHT.camera = [pitch, yaw]


CAMERAS = ("0",)
"""The cameras the drone has. The simulator crashes when asked to point one it does not
have, which was measured on 2026-11-21: one such call ended the whole flight."""


def pose_problem(params) -> str | None:
    """Why a simSetCameraPose call must not reach the simulator, or None when it may."""
    try:
        name = params[0]
        external = params[3] if len(params) > 3 else False
    except (TypeError, IndexError, KeyError):
        return "a camera pose must name its camera"
    if not isinstance(name, str) or name not in CAMERAS:
        return "no such camera"
    if external is not False:
        return "no such camera"
    return None


def requested_images(params) -> int:
    """How many images a simGetImages call asks for: its first argument is the list."""
    try:
        return max(1, len(params[0]))
    except (TypeError, IndexError):
        return 1


SCENE_IMAGE = 0
"""cosysairsim's ImageType.Scene: the ordinary colour picture."""


def capture_problem(params, raw_mode: bool) -> str | None:
    """Why a simGetImages call is not one the drone API makes, or None when it is.

    The API asks for one colour picture of one camera. A call for pixels, raw.py's look and
    drone.py's pixels, asks for that picture twice, as a PNG and as pixels. Anything else
    is refused: a depth or segmentation image shows what the mission hides, and a call for
    several views would cost one frame of the budget and return many. raw_mode is kept
    for callers and changes nothing: both sets of controls may now ask for pixels."""
    try:
        requests = params[0]
    except (TypeError, IndexError, KeyError):
        return "a capture must name its images"
    if not isinstance(requests, (list, tuple)) or not requests:
        return "a capture must name its images"
    if len(requests) > 2:
        return "a capture is one picture of one camera"
    for request in requests:
        if not isinstance(request, dict):
            return "a capture must name its images"
        if request.get("image_type") != SCENE_IMAGE or type(request.get("image_type")) is not int:
            return "only the colour camera image is allowed"
        if request.get("pixels_as_float") is not False:
            return "only the colour camera image is allowed"
        if not isinstance(request.get("compress"), bool):
            return "a capture must say whether it wants a PNG"
    if len(requests) == 2:
        first, second = requests
        if first.get("camera_name") != second.get("camera_name") or first["compress"] == second["compress"]:
            return "a capture is one picture of one camera"
    return None


def on_capture(msgid, wanted: int = 1, problem: str | None = None) -> str | None:
    """A camera capture: hold it until its image comes back, or refuse it. None lets it
    through. `wanted` is how many images the call asked for; all must come back.
    `problem` is capture_problem's answer; a call with one is refused in every flight.
    A flight with the camera off refuses every capture, so the frames withheld
    baseline is a program that cannot see, not only a grader that does not look."""
    with FLIGHT_LOCK:
        flight = current_flight()
        if flight.config is None:
            return problem
        if flight.config.get("frames") is False:
            write_log({"kind": "frame_refused", "after": flight.marks - 1})
            return "the camera is off for this flight"
        if problem:
            write_log({"kind": "frame_refused", "after": flight.marks - 1})
            return problem
        if flight.frames >= int(flight.config.get("frame_budget", 16)):
            write_log({"kind": "frame_refused", "after": flight.marks - 1})
            return "the frame budget is spent"
        n = flight.frames
        flight.frames += 1
        state = state_to_mission(read_state(), flight.config)
        flight.images[msgid] = {
            "kind": "frame",
            "n": n,
            "after": flight.marks - 1,
            "state": state,
            "sim_t": state["sim_t"],
            "cam_pitch": flight.camera[0],
            "cam_yaw": flight.camera[1],
            "wanted": wanted,
        }
        return None


def usable_image(response):
    """The image in one capture response, or None when the program could not use it.

    A PNG must have data. Raw pixels must be exactly width times height times three
    bytes, the same test raw.py makes before it hands them to the program."""
    if not isinstance(response, dict):
        return None
    data = response.get("image_data_uint8")
    if not isinstance(data, (bytes, bytearray)) or not data:
        return None
    if bytes(data[:4]) == b"\x89PNG":
        return bytes(data)
    width, height = response.get("width"), response.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width * height * 3 != len(data):
        return None
    return bytes(data)


def save_image(message) -> None:
    """The reply to a held capture. A frame is logged, and its image kept, only when the
    simulator sent back every image the call asked for, each one usable; otherwise the
    capture is logged as failed, so the grader never credits a view the program did not
    get. raw.py's look asks for a PNG and raw pixels and returns None when the pixels are
    bad, so a good PNG alone is not a frame."""
    if not isinstance(message, (list, tuple)) or len(message) != 4 or message[0] != RESPONSE:
        return
    with FLIGHT_LOCK:
        entry = FLIGHT.images.pop(message[1], None)
        if entry is None:
            return
        responses = message[3] if message[2] is None and isinstance(message[3], (list, tuple)) else []
        wanted = entry.pop("wanted", 1)
        images = [usable_image(r) for r in responses]
        if len(images) < wanted or not images or any(image is None for image in images):
            write_log({"kind": "frame_failed", "n": entry["n"], "after": entry["after"]})
            return
        png = next((image for image in images if image[:4] == b"\x89PNG"), None)
        if png is not None:
            # Only a PNG is kept to show in a flight report.
            os.makedirs(FRAME_DIR, mode=0o700, exist_ok=True)
            with open(os.path.join(FRAME_DIR, f"{entry['n']}.png"), "wb") as f:
                f.write(png)
        write_log(entry)


def local_reply(msgid, result) -> bytes:
    return msgpack.packb([RESPONSE, msgid, None, result], use_bin_type=True)


def local_error(msgid, text: str) -> bytes:
    return msgpack.packb([RESPONSE, msgid, text, None], use_bin_type=True)


class Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        client = self.request
        try:
            sim = socket.create_connection((SIM_HOST, SIM_PORT), timeout=30)
        except OSError:
            client.close()
            return
        stop = threading.Event()
        # A placed flight has a site origin in its config, which the environment writes
        # before the program starts. It is read once, here, and holds for the connection.
        try:
            with FLIGHT_LOCK:
                config = current_flight().config
                origin = flight_origin(config)
                # Set only for a placed mission whose text gives an area and no route:
                # without it the program could fly off the ground that was checked.
                box = (config or {}).get("box") if origin is not None else None
        except ValueError:
            print("DENIED the site origin is not readable", flush=True)
            sim.close()
            client.close()
            return
        turn = threading.Lock()
        awaited: dict = {}
        """On a placed flight, every call sent on and not yet answered: its message id,
        and its method when the reply holds a point, else None. A reply is passed on only
        when its id is here, so no reply can go by unread."""

        def placed_sim_to_client() -> None:
            # On a placed flight every reply is read whole before it goes on, so a reply
            # that holds a point can be packed again in the mission's coordinates. A
            # reply that cannot be read ends the connection: passing it on as it came
            # could hand the program a simulator position.
            replies = msgpack.Unpacker(raw=False, strict_map_key=False, max_buffer_size=64 << 20)
            pending = bytearray()
            base = 0
            try:
                while not stop.is_set():
                    data = sim.recv(65536)
                    if not data:
                        break
                    pending += data
                    replies.feed(data)
                    frames, base = split_frames(replies, pending, base)
                    for message, raw in frames:
                        # One reply at a time, from freeing its id to logging its frame,
                        # with the thread that reads the program held out. So an id is
                        # never free while its reply is still on the way, and the frame
                        # is in the log before any call that follows it.
                        with turn:
                            if not (
                                isinstance(message, (list, tuple))
                                and len(message) == 4
                                and message[0] == RESPONSE
                                and type(message[1]) is int
                                and message[1] in awaited
                            ):
                                raise ValueError("a reply to no call that was sent on")
                            method = awaited.pop(message[1])
                            if method is not None:
                                raw = reply_to_mission(method, message, origin)
                            # Sent first, logged after: a picture the program did not
                            # get is never credited.
                            client.sendall(raw)
                            try:
                                save_image(message)
                            except Exception:  # noqa: BLE001
                                pass
            except OSError:
                pass
            except Exception:  # noqa: BLE001
                print("DENIED unreadable reply on a placed flight", flush=True)
            finally:
                stop.set()
                # The program is blocked reading its reply. Closing its side is what
                # tells it the flight is over.
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def sim_to_client() -> None:
            # Replies go back byte for byte. A parser alongside picks out the images of
            # held captures; if it ever fails, it stops, no later frame is logged, and
            # the forwarding goes on.
            replies = msgpack.Unpacker(raw=False, strict_map_key=False, max_buffer_size=64 << 20)
            parsing = True
            try:
                while not stop.is_set():
                    data = sim.recv(65536)
                    if not data:
                        break
                    # Parsed before it goes on, so a frame is in the log before the
                    # program has its image and can make its next call.
                    if parsing:
                        try:
                            replies.feed(data)
                            for message in replies:
                                save_image(message)
                        except Exception:
                            parsing = False
                    client.sendall(data)
            except OSError:
                pass
            finally:
                stop.set()

        threading.Thread(target=sim_to_client if origin is None else placed_sim_to_client, daemon=True).start()

        unpacker = msgpack.Unpacker(raw=False, strict_map_key=False)
        pending = bytearray()
        base = 0
        try:
            while not stop.is_set():
                data = client.recv(65536)
                if not data:
                    break
                pending += data
                unpacker.feed(data)
                try:
                    frames, base = split_frames(unpacker, pending, base)
                except Exception:
                    print("DENIED unreadable stream", flush=True)
                    break
                for message, raw in frames:
                    ok, msgid, method = allowed_request(message, ALLOWED | LOCAL_CALLS)
                    if origin is not None:
                        # A reply on its way to the program is logged before the next
                        # call is looked at. See placed_sim_to_client.
                        with turn:
                            waiting = type(msgid) is int and msgid in awaited
                        if waiting:
                            # Any answer to this frame, a mark or a refusal as much as a
                            # reply from the simulator, would be a second reply with an
                            # id that is still waiting. The flight ends here.
                            print(f"DENIED {method}: its message id is still waiting for a reply", flush=True)
                            stop.set()
                            break
                    if ok and method in LOCAL_CALLS:
                        try:
                            client.sendall(local_reply(msgid, on_mark(message[3])))
                        except Exception as exc:  # noqa: BLE001
                            client.sendall(local_error(msgid, f"mark failed: {exc}"))
                        continue
                    if ok and origin is not None and type(msgid) is not int:
                        # A reply is matched to its call by this id. One that is not a
                        # whole number could let a reply with a simulator position go by
                        # unmatched.
                        print(f"DENIED {method}: message id", flush=True)
                        client.sendall(local_error(msgid, "a message id must be a whole number"))
                        continue
                    if ok and method == "simGetImages":
                        refused = on_capture(
                            msgid, requested_images(message[3]), capture_problem(message[3], ALLOWED is RAW_CALLS)
                        )
                        if refused:
                            print(f"DENIED {method}: {refused}", flush=True)
                            client.sendall(local_error(msgid, refused))
                            continue
                    if ok and method == "simSetCameraPose":
                        refused = pose_problem(message[3])
                        if refused:
                            print(f"DENIED {method}: {refused}", flush=True)
                            client.sendall(local_error(msgid, refused))
                            continue
                        on_camera_pose(message[3])
                    if ok and origin is not None and method in POINT_REQUESTS:
                        try:
                            if box is not None and outside_box(message, box):
                                refusal = (
                                    f"the move is outside the search area: keep x between {box[0][0]:g} and "
                                    f"{box[0][1]:g} and y between {box[1][0]:g} and {box[1][1]:g}"
                                )
                                print(f"DENIED {method}: outside the area", flush=True)
                                if msgid is not None:
                                    client.sendall(local_error(msgid, refusal))
                                continue
                            raw = request_to_world(message, origin)
                        except Exception:  # noqa: BLE001
                            print(f"DENIED {method}: not shaped as the drone API sends it", flush=True)
                            if msgid is not None:
                                client.sendall(local_error(msgid, f"{method} is not shaped as the drone API sends it"))
                            continue
                    if ok and origin is not None:
                        awaited[msgid] = method if method in POINT_REPLIES else None
                    if ok:
                        print(f"ALLOWED {method}", flush=True)
                        log_motors(message)
                        sim.sendall(raw)
                    else:
                        print(f"DENIED {method}", flush=True)
                        if msgid is not None:
                            client.sendall(deny(msgid, method))
                        else:
                            stop.set()
                            break
        except OSError:
            pass
        finally:
            stop.set()
            sim.close()
            client.close()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    global SIM_PORT, ALLOWED, MOTOR_OUT
    listen = int(sys.argv[1]) if len(sys.argv) > 1 else LISTEN_PORT
    if len(sys.argv) > 2:
        SIM_PORT = int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "api"
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode}")
    ALLOWED = MODES[mode]
    if mode == "raw":
        # Append, so the environment can empty the file between flights while it stays open.
        MOTOR_OUT = open(MOTOR_LOG, "a")
    with Server(("127.0.0.1", listen), Handler) as server:
        print(f"PROXY_READY listen={listen} sim={SIM_PORT} mode={mode}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
