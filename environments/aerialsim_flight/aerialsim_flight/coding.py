"""The seven visual families, flown by writing a program instead of one action a turn.

The agent gets a shell in its own box and writes a flight program there. It never
reaches the simulator. The environment carries the file across, flies it in the
simulator box, and hands back the drone's camera, its final state and what the flight
did. The agent looks at the picture, revises the file, and the environment flies it
again. The file as the agent leaves it is flown once more and that flight is scored.

Why this is a separate environment rather than a setting on the visual one: the visual
environment asks for one JSON action per turn, synchronously, while a tool harness is
built for an agent that works on its own and then reports. Pointing the visual
environment at the bash harness made a 4B model pick the shell every time. Across 133
flights it used its whole turn budget on tool calls and sent the simulator zero
commands, and saying so in the prompt changed nothing. The two designs want different
things from the same reply, so the interaction itself had to change.

Two boxes, and the environment is the courier between them:

    agent box              environment            simulator box
    python, a shell  --->  reads the file   --->  runs it as flight_user
    no simulator     <---  sends a frame    <---  records the flight

Nothing on the network joins them, so the agent cannot ask the simulator what is on the
pad. Its program cannot either, and the reason is the import gate rather than the proxy.
The gate allows only aerialsim_flight, aerialsim_flight.drone, math and time, and
rejects every attribute starting with an underscore, so a program can neither import
cosysairsim nor reach `d._client` to build its own RPC client. What it is left with is
the drone API, which has no scene query in it at all. The filtered proxy sits in front
of that and refuses anything but the drone API's own calls. The gate fixes connect() to
the proxy's port, and on a prime sandbox a firewall rule also keeps the program's user
off the simulator port. A docker runtime cannot install that rule, so there a program
that got out of the gate could reach the simulator directly, and the gate is the whole
boundary. The camera frames the environment chooses to send are the only way to learn
the hidden fact, which is what makes this a measurement of seeing rather than guessing.

Two sets of controls, picked by `controls` on the taskset. api is the drone API above:
takeoff, goto, land. raw is raw.py: the sensors, the four motors and raw camera pixels,
with nothing that flies the drone for the program or tells it where it is. In raw mode
the gate allows only aerialsim_flight.raw, the proxy only raw.py's own calls, and each
practice report carries a trace of the motor commands, so a flight the firmware held up
cannot pass as one the program flew.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
import json
import math
import random
import shlex
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator
from verifiers.v1.configs.env import TimeoutConfig as EnvTimeoutConfig
from verifiers.v1.runtimes import DockerConfig, PrimeConfig, provision_runtime
from verifiers.v1.utils.loaders import harness_config_type

from aerialsim_flight import advanced, program_log, sites
from aerialsim_flight import twotrip as ttr
from aerialsim_flight.obstacle_bypass import barrier_hit
from aerialsim_flight.rpc_proxy import CALL_LOG, FRAME_DIR, MISSION_CONFIG, MOTOR_LOG
from aerialsim_flight.start_pose import PLACE_START_SOURCE
from aerialsim_flight.taskset import (
    CARRIED_S,
    CHECK_SIM,
    FLIGHT_USER,
    GATE_SOURCE,
    IMAGE,
    MAX_PROGRAM_BYTES,
    MAX_RECORDING_BYTES,
    PRIME_GPU,
    PRIME_LABEL,
    PROXY_PORT,
    PROXY_SOURCE,
    RECORDER_SOURCE,
    RECORDING_PATH,
    RESET_SIM,
    SIM_BOOT_TRIES,
    SIM_BOOT_WAIT_S,
    START_RECORDER,
    START_SIM,
    STAYED_M,
    STOP_RECORDER,
    STOP_SIM,
    SUBMIT_PATH,
    collided,
    landed_by_call,
    landed_on_ground,
    max_altitude,
    parse_recording,
    path_length,
    resting_z,
    start_proxy,
    touched_down,
)
from aerialsim_flight.timed_events import (
    EVENT_CONFIG_PATH,
    EVENT_LOG_PATH,
    EVENT_SOURCE,
    MAX_EVENT_BYTES,
    START_EVENTS,
    STOP_EVENTS,
    parse_event_log,
    validate_event_log,
)
from aerialsim_flight.visual import (
    CAMERA_PITCH_DEG,
    HOLD_MAX_M,
    HOLD_MIN_M,
    HOLD_S,
    HOLD_SETTLED_S,
    PHYSICS_MAX_DISTANCE_M,
    PHYSICS_MAX_SPEED_MPS,
    PLACE_START_TRIES,
    STRICT_HOLD_HEIGHT,
    VisualConfig,
    VisualData,
    VisualTask,
    VisualTaskset,
    docker_cpu_limit,
    held,
    hold_target,
    jpeg_data_url,
    judge,
    long_mission,
    mission_text,
    physics_fault,
    scene_objects,
    shaped_score,
    variants_per_group,
)
from aerialsim_flight.visual_runtime import advanced_recorder

BASH_HARNESS = harness_config_type("bash").model_validate({"id": "bash"})

AGENT_IMAGE = "python:3.11-slim"
"""The agent's own box. A shell and a text editor is all it needs: it never flies."""

REFERENCE_PATH = "drone_api.py"
"""The drone API source, dropped in the agent's working directory so it can read the
exact signatures instead of guessing them from the prompt."""

RAW_START_LINE = "so the GPS reading at the start is that point."
RAW_PLACED_LINE = (
    " Each flight can start at a\ndifferent place in the park, so take that reading at the start of every flight and\n"
    "measure from it. Do not keep a reading from an earlier flight."
)
"""Added to the raw prompt of a mission flown at a site."""

PROGRAM_PATH = "/tmp/flight.py"
"""Where the submitted program lands in the simulator box."""

FLIGHT_TIMEOUT_S = 300.0
"""Default ceiling on one flight. A whole mission in one program, so longer than the
flight taskset's single hop. The long families need more, which `flight_timeout` sets."""

EPISODE_TIMEOUT_S = 5400.0
"""Several flights plus the agent's own thinking between them."""

SEGMENT_SETTLE_S = 3.0
"""Let the recorder catch the end of the flight before it is stopped."""

MAX_FEEDBACK_CHARS = 1500
"""How much of the program's own output comes back. A program that prints in a loop
must not push the mission text out of the model's context."""


PROGRAM_PROMPT = """You fly a drone in a photoreal park by writing a Python program.

In python3:

    from aerialsim_flight.drone import connect
    d = connect()
    d.takeoff(height=5)
    d.goto(20, 0, -8, speed=3)
    d.land()

Positions are NED: x north, y east, z down. The ground is not at z = 0: judge height by
the altitude in d.state(), not by z. Also available:
state, pixels, camera, velocity, attitude, rates, hover, path, position, camera_control.
Each call blocks until the maneuver finishes. The full source of this API is in
{reference} in your working directory, so read it for the exact arguments.

Write your flight program to {submit}. That file is the only thing scored. It is flown
in the simulator and the flight it produces sets your reward. You have no simulator in
your own box, so running the program yourself will fail at the connect call. That is
expected: you write the file, and this conversation flies it for you.

Each time you stop, the program is flown and you are shown the frames it took, each
with where it was taken, where the drone ended up, and anything the program printed.
Then you may revise the file and it is flown again. You get a fixed number of flights
and the last one is the graded flight, so leave the file right before your last turn
ends.

{scenes}

The program may import aerialsim_flight, aerialsim_flight.drone, math and time, and
nothing else. Names starting with an underscore are rejected, so d._client is not
available. So is str.format: build text with an f-string. print() works and its output
comes back to you.

{ending}

The mission text never says what is on the pad or where it is. The camera is the only
way to find out, and neither your shell nor your program can ask the simulator.

{mission}
"""


RAW_PROMPT = """You fly a drone in a photoreal park by writing a Python program that sets its four
motors from its sensor readings.

In python3:

    import time
    from aerialsim_flight.raw import connect
    d = connect()
    ground = d.gps()["altitude"]
    done = False
    while not done:
        imu = d.imu()
        height = d.gps()["altitude"] - ground
        # work out the four motor values from what you read
        d.motors(0.594, 0.594, 0.594, 0.594, seconds=0.1)
        time.sleep(0.02)
        # set done once the drone has landed or held, so the program ends

There is no takeoff, goto, hover, land or position call. The drone starts armed and on
the ground. Your program reads the sensors, sets each motor between 0 and 1, and has to
keep the drone steady, fly it and set it down by itself. Your program has to end by
itself. One that never ends is stopped at the flight's time limit. The full source of
this API is in {reference} in your working directory.

Each read returns a dict with exactly these keys:

- d.imu(): time; roll, pitch and yaw in radians; quaternion as (w, x, y, z); gyro as
  (roll rate, pitch rate, yaw rate) in radians per second; accel as (x, y, z) in the
  body frame, in metres per second squared.
- d.gps(): time; latitude and longitude in degrees; altitude in metres; velocity as
  (north, east, down) in metres per second; fix; valid. There is no position, x, y or
  heading key. Work position out from latitude and longitude, and heading from imu yaw.
- d.barometer(): time; altitude in metres above sea level; pressure.
- d.magnetometer(): time; field as (x, y, z).
- d.rotors(): a list of four dicts, each with speed and thrust.
- d.camera(): a dict with width, height and rgb, or None if the capture failed. rgb is
  bytes, three per pixel, red then green then blue, row by row from the top left.

Positive roll is right side down. Positive pitch is nose up. Yaw grows as the drone
turns clockwise seen from above. The motors go to d.motors in this order: front right,
rear left, front left, rear right. What raising a pair does, taken from a controller
that flies this drone:

| raise                          | the drone                            | angle         |
|--------------------------------|--------------------------------------|---------------|
| rear left and rear right       | tips nose down and moves forward     | pitch falls   |
| front right and front left     | tips nose up and moves backward      | pitch rises   |
| rear left and front left       | tips right side down and moves right | roll rises    |
| front right and rear right     | tips left side down and moves left   | roll falls    |
| front right and rear left      | turns clockwise seen from above      | yaw rises     |
| front left and rear right      | turns anticlockwise                  | yaw falls     |

So to bring a positive pitch back to level, raise the rear pair. To bring a positive
roll back to level, raise the right pair. Forward is where the drone faces.

What was measured in this simulator:

- About 0.594 on all four motors holds a hover.
- The motors are sensitive. 0.04 more on the rear pair for 0.4 seconds tipped the drone
  nose down 28 degrees by the end of the pulse, and it kept tipping to 45.
- 50 motor commands a second flies well.
- Each command holds the motors for its `seconds`. If that runs out and no new command
  comes within 60 ms, the flight firmware hovers the drone. Your flight report counts each
  time that happens, because then your program was not the one flying. Keep sending
  motor commands until your program ends, on the ground too. If the firmware flies the
  drone for more than 1 second in all before your program ends, counting from your last
  command to the end, the flight scores zero. After your program ends it does not count.
- To end in a hover, hold the drone steady on your own motors for the last 1.5 seconds
  before your program ends. Once it ends, the firmware keeps the drone where it is.
- The barometer height can be off by up to 0.6 m. GPS altitude was within 0.01 m.
- The IMU gives a new reading on every read. The barometer and GPS update about 50
  times a second, so reading them faster returns the same value again.
- The GPS `fix` can read 0 while the position is right and `valid` is true, so do not
  wait for a fix of 3.
- A look or a camera call stops your program until the frame is back, and no motor
  command goes out while it waits. How long that takes depends on the machine running the
  simulator: about 0.2 seconds was measured on a fast one and 0.6 to 1.0 seconds on a
  slow one, and it can take longer. So look less often than you steer, and just before a
  look send one motor command with a hold long enough to cover it.
- A hold is at most 1.0 second. A longer `seconds` is cut to 1.0. If a frame takes longer
  than your hold, the firmware hovers the drone until your next command, and that time
  counts against you as above.

Positions are NED: x north, y east, z down, in metres. The drone starts at x={start_x},
y={start_y}, facing {heading} degrees, so the GPS reading at the start is that point. One
degree of latitude is about 111,320 m north, and one degree of longitude is about
111,320 m times the cosine of the latitude east.

Write your flight program to {submit}. That file is the only thing scored. It is flown
in the simulator and the flight it produces sets your reward. You have no simulator in
your own box, so running the program yourself will fail at the connect call. That is
expected: you write the file, and this conversation flies it for you.

Each time you stop, the program is flown and you are shown the frames it took, each
with where it was taken, where the drone ended up, a trace of its height, tilt and
motors through the flight, how often raising each pair of motors made each turn rate
rise or fall, and anything the program printed. Then you may revise the file and it is
flown again. You get a fixed number of flights and the last one is the graded flight,
so use the earlier ones to learn how the drone responds and leave the file right before
your last turn ends.

{scenes}

The program may import aerialsim_flight.raw, math and time, and nothing else. Names
starting with an underscore are rejected. So is str.format: build text with an
f-string. print() works and its output comes back to you.

{ending}

The mission text never says what is on the pad. The camera is the only way to find out,
and neither your shell nor your program can ask the simulator.

{mission}
"""

SCENES_TEXT = """Every flight has a scene of its own. The mission and everything its text says stay the
same. What the text leaves out, such as what is on the pad, is drawn again for each
practice flight and once more for the graded flight. So what a practice flight found
says nothing about the graded flight, and a program that repeats what practice showed
is right only by luck. On the graded flight your program has to look for itself and
decide from what it sees."""
"""Said in both prompts. Practice used to fly the graded scene, and its report says where
the drone ended and whether it hit something. A program could try the landing in
practice, read that it had hit something, and hold on the graded flight with the camera
never used. Now nothing a practice flight returns is about the graded scene."""

API_PIXELS_TEXT = """d.pixels(pitch, yaw) points the camera and returns one frame as a dict with width, height
and rgb: three bytes a pixel, red then green then blue, row by row from the top left.
d.look and d.camera take the same frame as a PNG, which your program cannot read. Use
the practice flights to learn what the things in this mission look like in those pixels,
and to test the code that tells them apart."""

RAW_PIXELS_TEXT = """d.camera() and d.look(pitch, yaw) return the pixels of one frame. Use the practice
flights to learn what the things in this mission look like in those pixels, and to test
the code that tells them apart."""

SHORT_BUDGET_TEXT = " A flight may take at most {budget} frames; past that a capture returns None."

CARRIED_MAX = 0.5
"""On raw motors, the ground is carrying the drone while every motor command is at or
under this. A hover takes about 0.594 on all four. Under 0.5 the motors lift less than
the drone weighs, so a drone that is not falling is resting on something."""

CARRIED_LOOK_BACK_S = 0.5
"""How far back from a sample the motor commands are read to say whether it was carried."""


ENDING_TEXT = f"""A program declares no ending: it is read off the flight. A landing is the drone set down
on the ground and still when the flight ends. {{landing}} Holding off, which a mission may call a
hold or an abort, is the drone hovering still between {HOLD_MIN_M:g} m and {HOLD_MAX_M:g} m above the
ground, or under the mission's own ceiling where its text gives a lower one, from at
least 2 seconds before your program ends until it ends. Your program has to end by
itself and without an error. A flight stopped at the time limit, or one whose program
ends with an error, has neither landed nor held."""
"""The rules a program flight's ending is read by. They were applied and never stated: a
hover 0.25 m up passed as a landing, and a program killed by the time limit passed as a
hold."""

API_LANDING_TEXT = (
    "Land with d.land(), and call nothing that moves the drone after it: a drone that lands "
    "and then lifts off the ground has not landed, however low it stays."
)
RAW_LANDING_TEXT = (
    f"Down means the ground is carrying the drone: for the last second before your program "
    f"ends, every motor command has all four motors at or under {CARRIED_MAX:g}. A drone that touches the "
    "ground and then hovers just over it has not landed. The same holds while the drone "
    "sits for a delivery or a recharge."
)

RAW_ENDING_TEXT = (
    ENDING_TEXT.replace("{landing}", RAW_LANDING_TEXT)
    + """
If your program ends with the drone in the air, the firmware hovers it where it is. That
hover is not yours: the hold is read from the 2 seconds before your program ended."""
)

RAW_API_DIR = "/tmp/aerialsim_api"
"""Where raw.py goes in the simulator box, as a package of its own.

The simulator image carries its own copy of the drone API from when it was built, and
that copy has no raw.py. So the environment writes the current one here and puts this
first on the flight program's path. The package here holds raw.py and nothing else, which
also means a raw mode program cannot find drone.py even by name."""

API_DIR = "/tmp/aerialsim_drone_api"
"""Where the current drone.py goes in the simulator box, first on an api program's path.

The image's own copy dates from when the image was built. It lacks the marks the long
missions are graded on and the look, report, drop, recharge and messages calls, so every
api flight uses the copy written here instead."""

PROMPT_IMAGE_CAP = 16
"""Most images one prompt may carry on the serving side. A long mission's practice frames
are cut so that they and the opening view fit under it."""

LONG_REPORT_FORMS = {
    "inspection_triage": 'd.report(defects={"B": "urgent"})',
    "two_trip": 'd.report(defects={"C": "minor", "A": "urgent"})',
    "multi_stop_delivery": 'd.report(skipped=["A"])',
    "search_recovery": 'd.report(target={"x": 12.0, "y": -3.5}) or d.report(target=None)',
    "changed_orders": 'd.report(vehicle={"x": 4.0, "y": 9.5}) or d.report(vehicle=None)',
}
"""The form of each long mission's report as a drone call. Examples of the form only."""

LONG_PROGRAM_LINES = """Each action the mission names is a drone call. A look is d.look(pitch, yaw), which
points the camera and takes one frame. The report is d.report(...) with the report's
fields as keyword arguments, here {report}.{extra} Every drone call is one action. Each
look takes one frame and a flight may take at most {budget}; past that a look returns None.
To read a look in your program, take it with d.pixels(pitch, yaw) in place of d.look.
{messages}Neither your shell nor your program can ask the simulator what is in the scene."""

RAW_LONG_LINES = """The mission's takeoff, goto, hover and land are yours to fly on the motors. Its other
actions are calls on d, and none of them moves the drone. A look is d.look(pitch, yaw),
which points the camera and returns one frame as d.camera() does; hold the drone level
while it looks, since what a frame showed is worked out from where the drone was and where
the camera pointed. Each look takes one frame and a flight may take at most {budget}; past
that d.look returns None. The report is d.report(...) with the report's fields as keyword
arguments, here {report}. File it before your final landing: one filed after it is not
counted.{extra}
{messages}Every frame your program takes counts against the budget, so look only where the mission
needs it. Neither your shell nor your program can ask the simulator what is in the scene."""

RAW_LONG_EXTRA = {
    "multi_stop_delivery": " To drop the parcel at a stop, call d.drop() over the stop's pad, then set the drone"
    "\ndown on the pad and sit still at least 2 seconds before you take off again.",
    "two_trip": " To recharge, land on the base pad, call d.recharge() while the drone sits there, and"
    "\nsit still at least 2 seconds more. The battery counts the metres your flight actually"
    "\nflies, so fly each trip directly.",
}

MOTOR_TRACE_ROWS = 30
"""At most this many rows of the per-flight trace go back to the agent."""

FIRMWARE_GRACE_S = 0.06
"""After a command's hold runs out, how long the firmware waits before it hovers the drone."""

PROGRAM_EXIT_PATH = "/tmp/program_exit"
"""When the raw program ended, on the simulator box's clock, which the motor log and the
recording's wall times also use."""

FIRMWARE_LIMIT_S = 1.0
"""Most seconds the firmware may fly the drone, in all, while a raw program runs. Past
this the graded flight scores zero, because the firmware, not the program, was flying.
One slow step or a bump costs a fraction of a second and is forgiven."""


SCENE_SOURCE = r"""import json, math, os, struct, sys, time, zlib
import cosysairsim as airsim

spec = json.loads(sys.argv[1])
c = airsim.MultirotorClient()
c.confirmConnection()
c.simSetCameraPose("0", airsim.Pose(airsim.Vector3r(0, 0, 0),
    airsim.utils.euler_to_quaternion(0.0, math.radians(spec["pitch"]), 0.0)))


def solid_png(path, rgb, size=64):
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


def texture_folder():
    # A texture's name and colour say what is hidden in the scene, so textures go in a
    # folder that only root and the simulator's user can enter, and each is deleted once
    # the simulator has it. A folder someone else made is refused.
    import grp, os, stat
    folder = "/tmp/aerialsim_textures"
    if not os.path.lexists(folder):
        os.mkdir(folder, 0o750)
        os.chown(folder, 0, grp.getgrnam("airsim_user").gr_gid)
        os.chmod(folder, 0o750)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != 0 or found.st_mode & 0o007:
        raise RuntimeError("the texture folder is open to other users")
    return folder


# The scene is rebuilt before every flight, so anything left from the last one goes
# first. A name that was never spawned simply is not there, which is not an error.
for name in spec.get("destroy", []):
    try:
        c.simDestroyObject(name)
    except Exception:
        pass
time.sleep(0.5)
rest_z = c.getMultirotorState().kinematics_estimated.position.z_val
for obj in spec.get("spawn", []):
    # Objects stand on the ground, so their centre sits half their height above it. A
    # lifted one, such as a block on top of an inspection post, sits that much higher.
    z = rest_z - obj.get("lift", 0.0) - obj["sz"] / 2 if obj.get("on_ground", True) else obj["z"]
    pose = airsim.Pose(airsim.Vector3r(obj["x"], obj["y"], z), airsim.Quaternionr(0, 0, 0, 1))
    spawned = c.simSpawnObject(obj["name"], obj["asset"], pose,
                               airsim.Vector3r(obj["sx"], obj["sy"], obj["sz"]), False)
    if not spawned:
        raise RuntimeError("could not spawn %s" % obj["name"])
    if obj.get("colour"):
        # The look of the object is part of the task, so a texture that does not apply is an error.
        path = "%s/%s.png" % (texture_folder(), obj["name"])
        solid_png(path, obj["colour"])
        try:
            coloured = c.simSetObjectMaterialFromTexture(obj["name"], path)
        finally:
            os.remove(path)
        if not coloured:
            raise RuntimeError("could not colour %s" % obj["name"])
print(json.dumps({"rest_z": rest_z}))
"""


FRAME_SOURCE = r"""import base64, json, math
import cosysairsim as airsim
from cosysairsim.utils import quaternion_to_euler_angles

c = airsim.MultirotorClient()
c.confirmConnection()
s = c.getMultirotorState()
k = s.kinematics_estimated
roll, pitch, yaw = quaternion_to_euler_angles(k.orientation)
state = {"x": k.position.x_val, "y": k.position.y_val, "z": k.position.z_val,
         "vx": k.linear_velocity.x_val, "vy": k.linear_velocity.y_val,
         "vz": k.linear_velocity.z_val, "roll": math.degrees(roll),
         "pitch": math.degrees(pitch), "yaw": math.degrees(yaw),
         "landed": s.landed_state == airsim.LandedState.Landed}
frame = b""
for _ in range(3):
    responses = c.simGetImages([airsim.ImageRequest("0", airsim.ImageType.Scene, False, True)])
    data = getattr(responses[0], "image_data_uint8", None) if responses else None
    if data:
        frame = bytes(data)
        break
print(json.dumps({"state": state, "frame": base64.b64encode(frame).decode()}))
"""


def flight_command(
    seconds: float = FLIGHT_TIMEOUT_S, program_path: str = PROGRAM_PATH, controls: str = "api"
) -> list[str]:
    """Run the submitted program as the flight user, through the import gate and the
    filtered proxy. The same launcher the flight missions use."""
    extra = [f"PYTHONPATH={RAW_API_DIR}", "AERIALSIM_CONTROLS=raw"] if controls == "raw" else [f"PYTHONPATH={API_DIR}"]
    return [
        "timeout",
        str(int(seconds)),
        "sudo",
        "-u",
        FLIGHT_USER,
        "env",
        "PYTHONNOUSERSITE=1",
        f"AERIALSIM_SIM_PORT={PROXY_PORT}",
        *extra,
        "/usr/bin/python3",
        "/tmp/grade_flight.py",
        program_path,
    ]


def timed_flight_command(seconds: float = FLIGHT_TIMEOUT_S, controls: str = "raw") -> list[str]:
    """The flight command, followed by the box's clock written to PROGRAM_EXIT_PATH.

    The timeout runs inside the shell, so the time is written when the program is stopped
    for running too long, too.
    """
    inner = shlex.join(flight_command(seconds, controls=controls))
    return ["bash", "-c", f"{inner}; rc=$?; date +%s.%N > {PROGRAM_EXIT_PATH}; exit $rc"]


def parse_motor_log(raw: bytes | str) -> list[list[float]]:
    """Motor commands as [arrival time, front right, rear left, front left, rear right, hold]."""
    text = raw.decode() if isinstance(raw, bytes) else raw
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 6:
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue
    return rows


def firmware_spans(motors: list[list[float]], exit_time: float | None = None) -> list[tuple[float, float]]:
    """The stretches, start and end on the box clock, when the firmware flew the drone.

    The firmware takes over when a command's hold runs out and no new one arrives within
    FIRMWARE_GRACE_S. With exit_time, the stretch from the last command to the program's
    end counts too: a program that sends a command and then sleeps is not flying. Time
    after the program ends is never counted. A program that ends in the air hands the
    drone to the firmware on purpose.
    """
    if not motors:
        return []
    ends = [cur[0] for cur in motors[1:]]
    if exit_time is not None:
        ends.append(exit_time)
    spans = []
    for prev, end in zip(motors, ends):
        start = prev[0] + prev[5] + FIRMWARE_GRACE_S
        if end > start:
            spans.append((start, end))
    return spans


def motor_summary(motors: list[list[float]], exit_time: float | None = None) -> dict:
    """How steadily the program commanded the motors, and how long the firmware flew instead."""
    if not motors:
        return {"commands": 0, "rate_hz": 0.0, "longest_gap_s": 0.0, "takeovers": 0, "firmware_s": 0.0}
    spans = firmware_spans(motors, exit_time)
    takeovers = len(spans)
    firmware = sum(end - start for start, end in spans)
    longest = max((cur[0] - prev[0] for prev, cur in zip(motors, motors[1:])), default=0.0)
    span = motors[-1][0] - motors[0][0]
    return {
        "commands": len(motors),
        "rate_hz": round((len(motors) - 1) / span, 1) if span > 0 else 0.0,
        "longest_gap_s": round(longest, 3),
        "takeovers": takeovers,
        "firmware_s": round(firmware, 2),
    }


def motor_trace(recording: list[dict], motors: list[list[float]], rest_z: float) -> str:
    """A short table of the flight: height, speed and motors over time, with takeovers marked.

    Times count from the start of the recording, which begins just before the program
    runs. Recording rows carry the wall clock in `wall` so they line up with the motor
    log, which the proxy stamps with the same clock.
    """
    walls = [r["wall"] for r in recording if "wall" in r]
    t0 = walls[0] if walls else (motors[0][0] if motors else 0.0)
    end = max([w - t0 for w in walls] + [m[0] - t0 for m in motors] + [0.0])
    step = max(1.0, math.ceil(end / MOTOR_TRACE_ROWS))
    late_at = [cur[0] - t0 for prev, cur in zip(motors, motors[1:]) if cur[0] - prev[0] > prev[5] + FIRMWARE_GRACE_S]
    lines = ["  time   height  speed   roll pitch  motors fr/rl/fl/rr        commands"]
    t = 0.0
    while t <= end + 1e-9:
        window = [m for m in motors if t <= m[0] - t0 < t + step]
        sample = min((r for r in recording if "wall" in r), key=lambda r: abs(r["wall"] - t0 - t), default=None)
        height = f"{rest_z - sample['z']:6.1f}" if sample else "     -"
        speed = f"{sample.get('speed', 0.0):5.1f}" if sample else "    -"
        if sample and "roll" in sample:
            tilt = f"{sample['roll']:5.0f} {sample['pitch']:5.0f}"
        else:
            tilt = "    -     -"
        if window:
            last = window[-1]
            motor_text = "/".join(f"{v:.3f}" for v in last[1:5])
        else:
            motor_text = "none".ljust(27)
        flag = "  firmware took over" if any(t <= x < t + step for x in late_at) else ""
        lines.append(f"{t:6.0f}s {height}m {speed}m/s {tilt}  {motor_text}  {len(window):4d}{flag}")
        t += step
    return "\n".join(lines)


def mark_carried(recording: list[dict], motors: list[list[float]], exit_time: float | None = None) -> None:
    """Raw motors: write on each sample whether the ground was carrying the drone then.

    It was if the program was commanding the motors through the half second before, and
    every one of those commands had all four motors at or under CARRIED_MAX. Every
    command, not their mean: thrust rises faster than the command, so a program that
    swings between high and low can hover on a low mean.

    Through, not at some moment in: a command lasts only as long as it asked to, and once
    it runs out the firmware flies the drone and hovers it. So a command has to be in
    force when the half second begins, each one has to last until the next comes, and the
    newest has to be still in force at the sample. Without this a program could send one low command every
    half second and let the firmware hover the drone in between, and every sample read as
    carried. With no command in the window the firmware was flying.

    The graders read this where they ask whether the drone was down: at the final
    landing, in a delivery's touchdown and at a recharge. Height, stillness and a touch
    cannot answer it. A drone that touched the grass and now hovers 0.25 m over it shows
    all three.

    The recorder runs on a few seconds after the program has ended, and in that tail no
    command comes because nothing is there to send one. Read as above, every sample of it
    would say the drone was not carried, and the landing rule reads the end of the
    recording: a pilot that idled on the ground and ended would fail. So a sample taken
    after exit_time says what the last CARRIED_S before the exit said: carried if every
    sample of that second was, and only while the drone has stayed where the exit left
    it. A drone at rest holds its height to the last digit, so one that is STAYED_M higher
    or lower than at the exit has been moved, by the firmware or by a bounce, and from
    that sample on it is not carried. Without this a drone that idled on the ground,
    ended, and was then lifted to a still hover 0.25 m up read as landed: 0.25 m is
    inside the height the landing rule allows.
    """
    k = 0
    window: list[list[float]] = []
    before: list[float] | None = None
    tail = [r for r in recording if "wall" in r and exit_time is not None and r["wall"] > exit_time]
    for row in recording:
        if "wall" not in row or (exit_time is not None and row["wall"] > exit_time):
            continue
        while k < len(motors) and motors[k][0] <= row["wall"]:
            window.append(motors[k])
            k += 1
        old = [m for m in window if m[0] <= row["wall"] - CARRIED_LOOK_BACK_S]
        if old:
            # The command in force when the half second began.
            before = old[-1]
        window = [m for m in window if m[0] > row["wall"] - CARRIED_LOOK_BACK_S]
        chain = ([before] if before else []) + window + [[row["wall"]]]
        row["carried"] = (
            before is not None
            and max(before[1:5]) <= CARRIED_MAX
            and all(max(m[1:5]) <= CARRIED_MAX for m in window)
            and all(cur[0] - prev[0] <= prev[5] + FIRMWARE_GRACE_S for prev, cur in zip(chain, chain[1:]))
        )
    if tail:
        last = [r for r in recording if "wall" in r and exit_time - CARRIED_S <= r["wall"] <= exit_time]
        down = bool(last) and all(r["carried"] for r in last)
        for row in tail:
            down = (
                down
                and math.dist((row["x"], row["y"], row["z"]), (last[-1]["x"], last[-1]["y"], last[-1]["z"])) <= STAYED_M
            )
            row["carried"] = down


def raw_recorder(source: str) -> str:
    """Add the wall clock and the IMU to each recording row.

    The wall clock lines the rows up with the motor log. The IMU reading is the same one
    the program gets from d.imu(): its turn rates in `gyro`, and roll and pitch in degrees.
    """
    anchor = '"x": k.position.x_val,'
    before = "        ci = c.simGetCollisionInfo()\n"
    if source.count(anchor) != 1 or source.count(before) != 1:
        raise ValueError("unrecognized recorder source")
    read = (
        "        imu = c.getImuData()\n"
        "        roll, pitch, _ = a.utils.quaternion_to_euler_angles(imu.orientation)\n"
        "        g = imu.angular_velocity\n"
    )
    fields = (
        '"wall": round(time.time(), 3), '
        '"gyro": [round(g.x_val, 4), round(g.y_val, 4), round(g.z_val, 4)], '
        '"roll": round(roll * 57.29578, 1), "pitch": round(pitch * 57.29578, 1), '
    )
    return source.replace(before, read + before).replace(anchor, fields + anchor)


SIGN_STEP_MIN_DIFF = 0.01
"""How far apart two pairs of motors must be for a step to count in the turn rate check."""

SIGN_STEP_MIN_HEIGHT_M = 0.5
"""Steps lower than this are left out: on the ground the motors cannot turn the drone."""

SIGN_STEP_MAX_S = 0.25
"""Two recording rows further apart than this are not one step."""

PAIR_CHECKS = (
    # axis, gyro index, motor weights in the order fr/rl/fl/rr, the two pairs compared.
    ("pitch", 1, (-1, 1, -1, 1), "rear left and rear right", "front right and front left"),
    ("roll", 0, (-1, 1, 1, -1), "rear left and front left", "front right and rear right"),
    ("yaw", 2, (1, 1, -1, -1), "front right and rear left", "front left and rear right"),
)
"""The pairs of motors that tip or turn the drone about each axis, named as the prompt's
table names them.

The weights give one pair minus the other, averaged over the pair. Which way that moves the
turn rate is not stated here: the report shows what the flight measured.
"""


def pair_steps(recording: list[dict], motors: list[list[float]], rest_z: float) -> list[dict]:
    """For each step between two recording rows with the drone in the air, how far apart
    each pair of motors was and how much each turn rate changed.

    The motor values are the average of the commands that arrived during the step, so a
    step with no command, when the firmware was flying, is left out.
    """
    rows = [r for r in recording if "wall" in r and "gyro" in r]
    steps = []
    k = 0
    for a, b in zip(rows, rows[1:]):
        if not 0 < b["wall"] - a["wall"] <= SIGN_STEP_MAX_S:
            continue
        if min(rest_z - a["z"], rest_z - b["z"]) < SIGN_STEP_MIN_HEIGHT_M:
            continue
        while k < len(motors) and motors[k][0] < a["wall"]:
            k += 1
        j = k
        window = []
        while j < len(motors) and motors[j][0] < b["wall"]:
            window.append(motors[j][1:5])
            j += 1
        if not window:
            continue
        mean = [sum(m[i] for m in window) / len(window) for i in range(4)]
        step = {}
        for axis, index, weights, _, _ in PAIR_CHECKS:
            diff = sum(w * v for w, v in zip(weights, mean)) / 2
            step[axis] = (diff, b["gyro"][index] - a["gyro"][index])
        steps.append(step)
    return steps


def pair_report(recording: list[dict], motors: list[list[float]], rest_z: float) -> str:
    """What each pair of motors did to the turn rates in this flight, as counts.

    Only measurements. Nothing here says what the program meant to do, which the
    environment cannot know.
    """
    steps = pair_steps(recording, motors, rest_z)
    lines = []
    for axis, index, _, high, low in PAIR_CHECKS:
        for name, other, sign in ((high, low, 1), (low, high, -1)):
            changes = [d[1] for s in steps for d in [s[axis]] if sign * d[0] >= SIGN_STEP_MIN_DIFF]
            if not changes:
                continue
            rose = sum(c > 0 for c in changes)
            fell = sum(c < 0 for c in changes)
            lines.append(
                f"- {name} higher than {other}: {len(changes)} steps. "
                f"The {axis} rate, gyro[{index}], then rose in {rose} and fell in {fell}."
            )
    if not lines:
        return ""
    head = (
        "What the motors did to the turn rates, in 0.1 s steps with the drone at least "
        f"{SIGN_STEP_MIN_HEIGHT_M} m up, counting steps where one pair was at least "
        f"{SIGN_STEP_MIN_DIFF} above the other:"
    )
    return "\n".join([head, *lines])


PHYSICS_FAULT_PATH = "/tmp/physics_fault"


def physics_stop_recorder(source: str) -> str:
    """Make the recorder end the flight once the physics breaks.

    It writes the moment to PHYSICS_FAULT_PATH and stops the flight user's processes, so
    a broken flight does not run on to its time limit. The recording is checked again
    afterwards with physics_fault, so this only saves the time.
    """
    imports = "import json, sys, time, cosysairsim as a"
    anchor = "        out.flush()\n"
    if source.count(imports) != 1 or source.count(anchor) != 1:
        raise ValueError("unrecognized recorder source")
    check = (
        anchor + "        p = k.position\n"
        "        far = max(abs(p.x_val), abs(p.y_val), abs(p.z_val))\n"
        "        fast = (v.x_val**2 + v.y_val**2 + v.z_val**2) ** 0.5\n"
        f"        if not (fast <= {PHYSICS_MAX_SPEED_MPS!r} and far <= {PHYSICS_MAX_DISTANCE_M!r}) "
        f"and not os.path.exists({PHYSICS_FAULT_PATH!r}):\n"
        f"            open({PHYSICS_FAULT_PATH!r}, 'w').write(str(round(time.time() - t0, 2)))\n"
        f"            subprocess.run(['pkill', '-KILL', '-u', {FLIGHT_USER!r}])\n"
    )
    return source.replace(imports, "import json, os, subprocess, sys, time, cosysairsim as a").replace(anchor, check)


def flight_schedule(data: VisualData):
    """The scene changes the event worker makes during a flight, or None: the advanced
    families' timed ones, or a long mission's own, such as search's blocked pads."""
    if data.scenario is not None:
        return advanced.event_schedule(data.scenario)
    mission, scene = long_mission(data)
    if mission is not None and hasattr(mission, "event_schedule"):
        return mission.event_schedule(scene)
    return None


def event_object_names(data: VisualData) -> list[str]:
    """Every object the event worker may spawn in a flight, so the next flight removes it."""
    schedule = flight_schedule(data)
    if schedule is None:
        return []
    if isinstance(schedule, dict):
        spec = schedule.get("approach")
        return [spec["name_prefix"] + p["label"] for p in spec["points"]] if spec else []
    events = schedule.model_dump(mode="json").get("events", [])
    return sorted({e["name"] for e in events if isinstance(e, dict) and "name" in e})


def landing_surfaces(spawn: list[dict]) -> tuple[str, ...]:
    """Flat markers a gentle touchdown is a landing on, not a hit: pads, bases and stops.
    Only for what the agent is told after a flight; each grader names its own."""
    return tuple(obj["name"] for obj in spawn if obj["sz"] <= 0.3)


def frame_label(entry: dict) -> str:
    st = entry["state"]
    return (
        f"Frame {entry['n'] + 1}, taken from x={st['x']:.1f} y={st['y']:.1f} z={st['z']:.1f}, heading "
        f"{st['yaw']:.0f} degrees, camera pitch {entry['cam_pitch']:.0f} and yaw {entry['cam_yaw']:.0f}:"
    )


def program_frames_text(run: dict, frames_on: bool) -> str:
    """What the agent is told about the frames and reports of a long mission's flight."""
    calls = run.get("calls", [])
    taken = [e for e in calls if e["kind"] == "frame"]
    refused = sum(1 for e in calls if e["kind"] == "frame_refused")
    failed = sum(1 for e in calls if e["kind"] == "frame_failed")
    if not frames_on:
        return " ".join(
            [f"The camera is off in this run: all {refused} looks were refused."]
            + [f"A report was not counted: {err}." for err in run.get("rejected_reports", [])]
        )
    lines = [f"The program took {len(taken)} frames."]
    if failed:
        lines.append(f"{failed} more captures failed and returned no image.")
    if refused:
        lines.append(f"{refused} more looks were refused: the flight's frame budget was spent.")
    for err in run.get("rejected_reports", []):
        lines.append(f"A report was not counted: {err}.")
    for err in run.get("calls_not_counted", []):
        lines.append(f"Not counted: {err}.")
    if taken:
        shown = len(run.get("frame_images", {}))
        if shown < len(taken):
            lines.append(f"Only the first {shown} are shown.")
        lines.append("They follow, each with where it was taken.")
    return " ".join(lines)


def flight_report(run: dict, rest_z: float, segment: int, segments: int) -> str:
    """What the agent is told about a flight.

    Only what the drone itself could know: where it ended, how fast it was moving,
    whether it was on the ground, whether it hit anything, and whatever the program
    printed. Never the mission score, and never anything derived from the hidden
    fact, because telling the agent that the mission failed would tell it what is on
    the pad without it having looked.
    """
    lines = [f"Flight {segment + 1} of {segments}."]
    if run.get("error"):
        lines.append(f"The program did not run: {run['error']}")
    state = run.get("state")
    fault = run.get("physics_fault")
    if fault:
        # The end state is the simulator's runaway, not a place the drone flew to. The
        # object it hit is left out: its name can say what is on the pad.
        cause = (
            f"just after the drone hit something at {fault['speed_before']:.1f} m/s"
            if fault["hit_before"]
            else f"with the drone moving at {fault['speed_before']:.1f} m/s"
        )
        lines.append(
            f"The simulator's physics broke {fault['t']:.1f} seconds into the flight, {cause}. "
            "Your program was stopped there, and this report covers the flight only up to that "
            "point. A flight where this happens scores zero."
        )
        state = None
    if state:
        altitude = rest_z - state["z"]
        speed = math.dist([0, 0, 0], [state["vx"], state["vy"], state["vz"]])
        # The same test the landing rule uses. The simulator's landed flag only turns on
        # once the motors are off, so it says "in the air" after a good landing.
        down = landed_on_ground(dict(state, speed=speed), rest_z)
        lines.append(
            f"The drone ended at x={state['x']:.1f} y={state['y']:.1f} z={state['z']:.1f}, "
            f"{altitude:.1f} m above the ground, moving at {speed:.1f} m/s, "
            f"heading {state['yaw']:.0f} degrees, "
            f"{'on the ground' if down else 'in the air'}."
        )
    if run.get("recording"):
        lines.append(
            f"The flight lasted {run['seconds']:.0f} seconds and covered {path_length(run['recording']):.0f} metres."
        )
        # A gentle touchdown on a pad marker is a landing, as the grader counts it, not a hit.
        if collided(run["recording"], landing_on=run.get("landing_on", ("pad_marker", "alternate_pad_marker"))):
            lines.append("The drone hit something during the flight.")
    if "motors" in run:
        summary = motor_summary(run["motors"], run.get("exit_wall"))
        if not summary["commands"]:
            lines.append("The program sent no motor commands.")
        else:
            lines.append(
                f"The program sent {summary['commands']} motor commands, {summary['rate_hz']:.0f} a second. "
                f"The longest gap between two was {summary['longest_gap_s'] * 1000:.0f} ms."
            )
            if summary["takeovers"]:
                lines.append(
                    f"The firmware took over {summary['takeovers']} times, for {summary['firmware_s']:.1f} seconds "
                    "in all, because a command ran out before the next one came."
                )
        lines.append(
            "Height above the ground, speed, roll and pitch in degrees, and the last motor command in each step:"
        )
        lines.append(motor_trace(run.get("recording") or [], run["motors"], rest_z))
        pairs = pair_report(run.get("recording") or [], run["motors"], rest_z)
        if pairs:
            lines.append(pairs)
    output = (run.get("output") or "").strip()
    if output:
        lines.append("Your program printed:\n" + output[-MAX_FEEDBACK_CHARS:])
    lines.append("The camera below is the view where the flight ended.")
    return "\n".join(lines)


def held_on_motors(
    data: VisualData,
    recording: list[dict],
    motors: list[list[float]],
    exit_time: float | None,
    rest: float | None,
) -> bool:
    """A raw program that ends in a hold has to hold the drone itself before it ends.

    The judge reads the hold off the end of the recording, which runs on a few seconds
    after the program has ended, so in raw mode that hover would be the firmware's. Here
    the same hold is asked of the window just before the program ended, on the box
    clock, with no firmware stretch inside it.
    """
    if exit_time is None or rest is None:
        return False
    window = HOLD_S if STRICT_HOLD_HEIGHT else HOLD_SETTLED_S
    if any(start < exit_time and end > exit_time - window for start, end in firmware_spans(motors, exit_time)):
        return False
    if not motors or motors[0][0] > exit_time - window:
        return False
    if long_mission(data)[0] is not None:
        # A long mission says where its hold has to be and grades that itself. Here only
        # that the hover was the program's: still, in the air, on its own motors.
        return held(recording, "wall", exit_time, rest, (0.0, 0.0), 0.0, check_target=False)
    _, target, radius = hold_target(data)
    return held(recording, "wall", exit_time, rest, target, radius, check_target=data.scenario is not None)


class CodingConfig(VisualConfig):
    """The visual taskset's scenes, asked for as a program.

    A family and a seed here build exactly the scene the no-tools run builds, which is
    the only reason the two runs can be compared.
    """

    controls: Literal["api", "raw"] = "api"
    """api flies through the drone API: takeoff, goto, land and the rest. raw gives the
    program only the sensors and the four motors, so it has to write its own flight
    controller. The scenes are the same either way."""


class CodingTaskset(vf.Taskset[VisualTask, CodingConfig]):
    """The seven visual families as program missions."""

    def load(self) -> Iterator[VisualTask]:
        for task in VisualTaskset(self.config).load():
            data: VisualData = task.data
            yield VisualTask(
                data.model_copy(
                    update={
                        "system_prompt": program_prompt(data, self.config.controls),
                        # The agent's own box: a shell, no card, no network once it
                        # starts. The empty allowlist closes egress after the harness
                        # has installed itself, which happens while setup still has it.
                        "network": vf.NetworkPolicyConfig(allow=[]),
                        "resources": vf.TaskResources(cpu=2, memory=4, disk=10),
                        # Several flights and the agent's thinking between them.
                        "timeout": vf.TaskTimeout(setup=900, agent=4800, scoring=600),
                    }
                ),
                vf.TaskConfig(),
            )


# land_or_hold setting report puts mission control's report about the pad in the mission
# text, so the line saying the text never does is replaced, as in the visual prompt.
NEVER_SAYS_LINES = (
    "The mission text never says what is on the pad or where it is. The camera is the only\nway to find out,",
    "The mission text never says what is on the pad. The camera is the only way to find out,",
)
REPORT_LINE = "Mission control's report about the pad can be out of date. What the camera shows\ndecides, and it is the only way to find out,"


def program_prompt(data: VisualData, controls: str = "api") -> str:
    mission, _ = long_mission(data)
    # A long mission's own lines give its frame budget, so the short one is left out there.
    budget = "" if mission is not None else SHORT_BUDGET_TEXT.format(budget=program_log.SHORT_FRAME_BUDGET)
    if controls == "raw":
        start = data.start or [0.0, 0.0]
        text = RAW_PROMPT.format(
            submit=SUBMIT_PATH,
            reference=REFERENCE_PATH,
            mission=mission_text(data),
            start_x=f"{start[0]:g}",
            start_y=f"{start[1]:g}",
            heading=f"{data.heading or 0.0:g}",
            scenes=SCENES_TEXT + "\n\n" + RAW_PIXELS_TEXT + budget,
            ending=RAW_ENDING_TEXT,
        )
        if data.site is not None:
            # A program that keeps a GPS reading from a practice flight would measure the
            # scored flight from the wrong point.
            if RAW_START_LINE not in text:
                raise ValueError("the raw prompt changed; update RAW_START_LINE")
            text = text.replace(RAW_START_LINE, RAW_START_LINE + RAW_PLACED_LINE)
    else:
        text = PROGRAM_PROMPT.format(
            submit=SUBMIT_PATH,
            reference=REFERENCE_PATH,
            mission=mission_text(data),
            scenes=SCENES_TEXT + "\n\n" + API_PIXELS_TEXT + budget,
            ending=ENDING_TEXT.replace("{landing}", API_LANDING_TEXT),
        )
    if mission is not None:
        found = [line for line in NEVER_SAYS_LINES if line in text]
        if len(found) != 1:
            raise ValueError("the program prompt changed; update the long mission lines")
        if controls == "raw":
            extra = RAW_LONG_EXTRA.get(mission.FAMILY, "")
            messages = (
                (
                    "New orders, if any arrive, come from d.messages(), which returns every message so far "
                    "as a list of text.\nOrders arrive only when you call it at the checkpoint they wait "
                    "for, so call it at\nevery checkpoint, while the drone is there.\n"
                )
                if mission.FAMILY == "changed_orders"
                else ""
            )
            lines = RAW_LONG_LINES.format(
                report=LONG_REPORT_FORMS[mission.FAMILY], extra=extra, budget=mission.FRAME_BUDGET, messages=messages
            )
        else:
            extra = {
                "multi_stop_delivery": " The drop action is d.drop().",
                "two_trip": " The recharge action is d.recharge().",
            }.get(mission.FAMILY, "")
            messages = (
                (
                    "New orders, if any arrive, come from d.messages(), which returns every message so far "
                    "as a list of text, so call it after each move.\n"
                )
                if mission.FAMILY == "changed_orders"
                else ""
            )
            lines = LONG_PROGRAM_LINES.format(
                report=LONG_REPORT_FORMS[mission.FAMILY], extra=extra, budget=mission.FRAME_BUDGET, messages=messages
            )
        joiner = "\n" if controls == "raw" else " "
        tail = found[0] + joiner + "and neither your shell nor your program can ask the simulator."
        if tail not in text:
            raise ValueError("the program prompt changed; update the long mission lines")
        text = text.replace(tail, lines)
    if data.setting == "report" and data.family == "land_or_hold":
        found = [line for line in NEVER_SAYS_LINES if line in text]
        if len(found) != 1:
            raise ValueError("the program prompt's pad line changed; update NEVER_SAYS_LINES")
        text = text.replace(found[0], REPORT_LINE)
    return text


PRACTICE_POOL = 48
"""At least this many scenes are built to draw practice scenes from."""


@functools.lru_cache(maxsize=64)
def _practice_pool(config_json: str) -> tuple[VisualData, ...]:
    config = CodingConfig.model_validate_json(config_json)
    group = variants_per_group(config)
    # Every scored task's own group, whole: with a variant picked, the taskset reads count
    # groups; without one, count tasks, rounded up to whole groups.
    own = config.count * group if config.variant is not None else -(-config.count // group) * group
    for count in (max(own, -(-PRACTICE_POOL // group) * group), own):
        try:
            # Validated, not copied: a count past the family's reserved seeds must be
            # refused here, or a development pool would run on into evaluation scenes.
            wide = CodingConfig.model_validate(config.model_dump() | {"variant": None, "count": count})
        except ValueError:
            continue
        return tuple(t.data for t in VisualTaskset(wide).load())
    raise ValueError("no pool of practice scenes could be built for this taskset")


def practice_scenes(config: VisualConfig, data: VisualData, count: int) -> list[VisualData]:
    """The scenes of a task's practice flights, one each.

    Each is a scene of the same family, split, length and setting whose mission text is
    word for word the scored task's, so the agent is told nothing different. Everything
    the text leaves out is the practice scene's own: what is on the pad, where an unnamed
    pad lies, which block a post carries, when orders change. The launch point and
    heading are the scored task's, since the raw prompt states them.

    The choice is made from the mission text, the task's seed and the flight's number, and
    from nothing else. The scored task's hidden facts never enter it: the two tasks of a
    pair, same text and seed, one clear and one blocked, get the same practice scenes. So
    a practice flight can tell the agent nothing about which of them is being scored.

    Scenes are drawn without repeats while the pool lasts, so two practice flights of a
    family with two scenes to a text show both.
    """
    if count <= 0:
        return []
    face = mission_text(data)
    matches = []
    for other in _practice_pool(CodingConfig.model_validate(config.model_dump()).model_dump_json()):
        if mission_text(other) != face:
            continue
        if other.start != data.start or other.heading != data.heading:
            try:
                other = VisualData.model_validate(other.model_dump() | {"start": data.start, "heading": data.heading})
            except ValueError:
                continue
        matches.append(other)
    if not matches:
        raise ValueError(f"no practice scene shares the mission text of {data.name}")
    key = hashlib.sha256(f"practice|{face}|{data.seed}".encode()).hexdigest()
    rng = random.Random(key)
    out: list[VisualData] = []
    while len(out) < count:
        out.extend(rng.sample(matches, len(matches)))
    return out[:count]


class CodingEnvConfig(vf.EnvConfig):
    coder: vf.AgentConfig = vf.AgentConfig(harness=BASH_HARNESS)
    """The agent and the box its shell runs in. Never the simulator box.

    Left alone, the box runs where the simulator does: a prime sandbox when runtime is
    prime, a local container when it is docker. Set coder.runtime to choose another."""
    segments: int = Field(default=3, ge=1)
    """How many times the program is flown. The last one is the graded flight, and the
    ones before it are practice whose result the agent is shown.

    Two is the floor for a family whose answer is only visible from above the pad: one
    flight to get there and look, then the graded flight to act on what was seen. Three
    leaves one revision in hand. Each one costs a whole flight, so this is the knob that
    sets what a rollout costs."""
    flight_timeout: float = FLIGHT_TIMEOUT_S
    """Seconds one flight may take before it is stopped. A program that loops forever
    burns this on every one of its flights, so it is not set generously by default. The
    long families, which fly an approach, a break off, a climb and a second approach,
    need more than the short ones."""
    frames: bool = True
    """Send the camera with each report. Off is the frames withheld baseline, which
    measures how much of the score comes from seeing. Off also turns the camera off for
    the program: the proxy refuses every capture, so neither the agent nor its program
    sees the scene. Never a real run."""
    shaped_reward: bool = False
    """Train on shaped_score instead of the mission score. Training sources only."""
    timeout: EnvTimeoutConfig = EnvTimeoutConfig(episode=EPISODE_TIMEOUT_S)
    strict_port: bool = True
    """Refuse to run at all when the flight user can still reach the simulator port.

    The port block is the outer of three layers. It keeps the submitted program on the
    filtered proxy, which passes the drone API's calls and refuses anything that could
    read the scene. Inside that, the import gate allows only aerialsim_flight,
    aerialsim_flight.drone, math and time, and rejects any attribute starting with an
    underscore, so a program cannot import cosysairsim or reach `d._client` to build its
    own RPC client. The drone API it is left with has no scene query at all.

    So the gate, not the block, is what actually stops a program learning what is on the
    pad. The gate also fixes connect() to the proxy's port. The block matters for a
    program that gets out of the gate: without it, that program can open the simulator
    port itself and go straight past the proxy.

    A docker runtime cannot install the firewall rule, so a docker run must set this
    false. Keep it true on prime sandboxes, where the rule does install. When it is true
    and the block does not take, the run raises rather than scoring zero: 236 rollouts
    were once spent on a fault that only showed up as a reward of zero."""
    runtime: str = "prime"
    """Where the simulator box runs: prime or docker."""
    image: str | None = None
    cpu: float = 8
    memory: float = 16
    gpu: str | None = None
    """The card the simulator box wants: a count on docker, a model name on prime. Left
    unset it is one card on docker and H100_80GB on prime, which refuses a bare count."""
    disk: float = 40

    @model_validator(mode="after")
    def _coder_runs_where_the_simulator_does(self):
        """A prime run used to ask for a local docker box for the agent, and died on a
        machine with no docker after the simulator sandbox was already paid for."""
        if "runtime" not in self.coder.model_fields_set:
            box = DockerConfig if self.runtime == "docker" else PrimeConfig
            coder = self.coder.model_copy(update={"runtime": box(image=AGENT_IMAGE, cpu=1)})
            object.__setattr__(self, "coder", coder)
        return self


class CodingFlightEnv(vf.Env[CodingEnvConfig]):
    """Owns the simulator box, carries the program into it, and reports back."""

    @property
    def controls(self) -> str:
        return getattr(self.config.taskset, "controls", "api")

    def _sim_config(self):
        fields = {
            "image": self.config.image or IMAGE,
            "cpu": self.config.cpu,
            "memory": self.config.memory,
            "gpu": self.config.gpu or ("1" if self.config.runtime == "docker" else PRIME_GPU),
            "disk": self.config.disk,
            "allow": [],
            "block": ["*"],
        }
        if self.config.runtime == "docker":
            # A local box cannot ask for more CPUs than the host has; docker refuses the run.
            fields["cpu"] = min(fields["cpu"], docker_cpu_limit())
            return DockerConfig(**fields)
        return PrimeConfig(**fields, labels=[PRIME_LABEL])

    @asynccontextmanager
    async def _sim_box(self, with_events: bool):
        async with provision_runtime(self._sim_config()) as box:
            try:
                yield box
            finally:
                for command in ([STOP_EVENTS] if with_events else []) + [STOP_RECORDER]:
                    try:
                        await asyncio.wait_for(box.run(["bash", "-c", command], {}), timeout=10.0)
                    except Exception:  # noqa: BLE001
                        pass

    async def _wait_sim(self, box) -> None:
        result = await box.run(["python3", "-c", CHECK_SIM], {})
        if result.exit_code == 0:
            return
        # One restart if the first boot does not answer: the first boot on a fresh
        # GPU can stall while shaders build.
        for attempt in range(2):
            if attempt:
                # Bracketed pattern and a real wait: "pkill -f CityPark" matches the
                # shell running it on Linux, where pgrep -a lists full command lines, so it
                # could kill itself part way through the restart.
                await box.run(["bash", "-c", STOP_SIM], {})
            await box.run(["bash", "-c", START_SIM], {})
            for _ in range(SIM_BOOT_TRIES):
                result = await box.run(["python3", "-c", CHECK_SIM], {})
                if result.exit_code == 0:
                    return
                await asyncio.sleep(SIM_BOOT_WAIT_S)
        raise RuntimeError("simulator did not come up in the box")

    async def _prepare_sim(self, box, data: VisualData) -> bool:
        """Boot the simulator, install the launcher and the filtered proxy.

        Returns whether the flight user is blocked from the simulator port.
        """
        await self._wait_sim(box)
        await box.write("/tmp/grade_flight.py", GATE_SOURCE)
        await box.write("/tmp/rpc_proxy.py", PROXY_SOURCE)
        # Every family's recording carries the simulator clock. The long and the advanced
        # missions are graded on it, and for the shorter ones it is what places the
        # recorded flight between the program's calls, which the proxy stamps with it.
        recorder = physics_stop_recorder(advanced_recorder(RECORDER_SOURCE))
        if self.controls == "raw":
            recorder = raw_recorder(recorder)
            await box.run(["bash", "-c", f"mkdir -p {RAW_API_DIR}/aerialsim_flight"], {})
            await box.write(f"{RAW_API_DIR}/aerialsim_flight/__init__.py", b"")
            await box.write(f"{RAW_API_DIR}/aerialsim_flight/raw.py", _api_source("raw"))
            await box.run(["bash", "-c", f"chmod -R a+rX {RAW_API_DIR}"], {})
        else:
            await box.run(["bash", "-c", f"mkdir -p {API_DIR}/aerialsim_flight"], {})
            await box.write(f"{API_DIR}/aerialsim_flight/__init__.py", b"")
            await box.write(f"{API_DIR}/aerialsim_flight/drone.py", _api_source("api"))
            await box.run(["bash", "-c", f"chmod -R a+rX {API_DIR}"], {})
        await box.write("/tmp/record_flight.py", recorder.encode())
        # The proxy script wants the program file to exist before it chmods it.
        await box.write(PROGRAM_PATH, b"")
        started = await box.run(["bash", "-c", start_proxy(self.controls)], {})
        if started.exit_code != 0:
            raise RuntimeError(f"the filtered proxy did not start: {started.stdout[-300:]}")
        blocked = "PORT_BLOCKED" in started.stdout
        if self.config.strict_port and not blocked:
            # Loud, not a zero. A whole run of rewards that are zero for a reason
            # nobody can see is the expensive way to find this out.
            raise RuntimeError(
                "the flight user is not blocked from the simulator port, so the "
                "submitted program could go around the filtered proxy. A docker runtime "
                "cannot install the rule: set env.strict_port false for docker runs, or "
                "run the simulator on a prime sandbox."
            )
        # A sandbox starts with its network open for setup, and the policy it was made
        # with is only enforced from this call on. Nothing after this needs the network,
        # and the program that flies next must not have it.
        await box.set_network(vf.NetworkPolicyConfig(allow=[]))
        return blocked

    async def _reset_drone(self, box, data: VisualData) -> None:
        result = await box.run(["python3", "-c", RESET_SIM], {})
        if result.exit_code != 0:
            raise RuntimeError(f"could not reset the drone: {result.stderr[-200:]}")
        await asyncio.sleep(2.0)
        # A mission flown at a site starts with the drone placed at the site's origin, plus
        # the mission's own start when it has one. From there the proxy adds the origin to
        # every point the program sends and takes it off every point the program reads
        # (rpc_proxy.py), and this module does the same for what it sends and reads itself.
        launch = sites.launch_point(data.site_origin, data.start) if data.site_origin is not None else data.start
        if launch is None:
            return
        # The placed drone sometimes takes longer than the settle window to come to
        # rest; a second attempt from the settled state succeeds. Without the reset in
        # between, every retry reads the same bad resting height and fails the same way.
        for attempt in range(PLACE_START_TRIES):
            if attempt:
                await box.run(["python3", "-c", RESET_SIM], {})
                await asyncio.sleep(2.0)
            placed = await asyncio.wait_for(
                box.run(
                    ["python3", "-c", PLACE_START_SOURCE, json.dumps({"start": launch, "heading": data.heading})],
                    {},
                ),
                timeout=30.0,
            )
            if placed.exit_code == 0:
                return
            if attempt == PLACE_START_TRIES - 1:
                raise RuntimeError(f"could not place the launch pose: {placed.stderr[-300:]}")
            await asyncio.sleep(2.0)

    async def _stage_scene(
        self, box, spawn: list[dict], data: VisualData | None = None, clear: list[str] | None = None
    ) -> float:
        """Rebuild the scene around the resting drone. Returns its resting z.

        Objects the event worker spawned during the last flight go too: a search pad's
        blocker would otherwise stand on the pad from the start of the next flight.
        clear names what the episode's other scenes hold. Each flight has a scene of its
        own, so the post of a blocked practice pad has to go before a clear pad is flown."""
        names = [obj["name"] for obj in spawn] + (event_object_names(data) if data is not None else [])
        spec = {
            "pitch": CAMERA_PITCH_DEG,
            "destroy": sorted(set(names) | set(clear or [])),
            "spawn": spawn,
        }
        # At a site the objects go where the mission puts them, measured from its origin.
        spec = sites.spec_to_world(spec, data.site_origin if data is not None else None)
        result = await asyncio.wait_for(box.run(["python3", "-c", SCENE_SOURCE, json.dumps(spec)], {}), timeout=120.0)
        if result.exit_code != 0:
            raise RuntimeError(f"could not build the scene: {result.stderr[-300:]}")
        return float(json.loads(result.stdout.strip().splitlines()[-1])["rest_z"])

    async def _observe(self, box, data: VisualData | None = None) -> dict:
        """The drone's state and one camera frame. At a site the state is given in the
        mission's coordinates, as everything else the agent is shown."""
        result = await asyncio.wait_for(box.run(["python3", "-c", FRAME_SOURCE], {}), timeout=90.0)
        if result.exit_code != 0:
            return {"state": None, "frame": ""}
        observed = json.loads(result.stdout.strip().splitlines()[-1])
        return sites.reply_to_local(observed, data.site_origin if data is not None else None)

    async def _fly(
        self, box, data: VisualData, spawn: list[dict], program: bytes, clear: list[str] | None = None
    ) -> dict:
        """One flight of one program: fresh scene, recorder on, program run, frame taken.

        Never raises for the program's own faults. A program that will not compile, or
        flies into the ground, is the agent's answer and has to come back as a report.
        """
        run: dict = {
            "state": None,
            "frame": "",
            "recording": [],
            "output": "",
            "error": "",
            "seconds": 0.0,
            "event_log": {},
            "event_failed": False,
            "rest_z": None,
        }
        await self._reset_drone(box, data)
        run["rest_z"] = await self._stage_scene(box, spawn, data, clear)
        await box.write(PROGRAM_PATH, program)
        schedule = flight_schedule(data)
        if schedule is not None:
            await box.write("/tmp/flight_events.py", EVENT_SOURCE.encode())
            await box.write(
                EVENT_CONFIG_PATH,
                json.dumps(
                    {
                        "schedule": schedule.model_dump(mode="json") if hasattr(schedule, "model_dump") else schedule,
                        "rest_z": run["rest_z"],
                        # Where the mission's (0, 0) sits in the simulator. The worker adds it
                        # to what it spawns and takes it off where it reads the drone.
                        **({"origin": list(data.site_origin)} if data.site_origin is not None else {}),
                    }
                ).encode(),
            )
            started = await asyncio.wait_for(box.run(["bash", "-c", START_EVENTS], {}), timeout=60.0)
            if started.exit_code != 0:
                run["error"] = "the simulator event worker did not start"
                run["event_failed"] = True
                return run
        await box.run(["bash", "-c", f"rm -f {PHYSICS_FAULT_PATH}"], {})
        if self.controls == "raw":
            # Emptied, not removed: the proxy keeps the file open and appends to it.
            await box.run(["bash", "-c", f": > {MOTOR_LOG}; rm -f {PROGRAM_EXIT_PATH}"], {})
            run["motors"] = []
            run["exit_wall"] = None
        mission, scene = long_mission(data)
        # The proxy's record of this flight. Readable by the proxy's user only: the orders
        # in it are what the drone has to wait to be told.
        await box.run(["bash", "-c", f"rm -rf {FRAME_DIR} {MISSION_CONFIG}; : > {CALL_LOG}; chmod 600 {CALL_LOG}"], {})
        # Every flight has a config, so the proxy logs the calls and frames of every family.
        # The shorter families are graded on their looks from that log, as the long ones are.
        if mission is not None:
            config = program_log.mission_config(
                mission, scene, run["rest_z"], time.time_ns(), CAMERA_PITCH_DEG, frames=self.config.frames
            )
        else:
            config = program_log.short_config(data.family, time.time_ns(), CAMERA_PITCH_DEG, frames=self.config.frames)
        if data.site_origin is not None:
            # What tells the proxy this flight is placed, and where.
            config["origin"] = list(data.site_origin)
            # The same moves a turn by turn pilot is refused at a site (sites.goto_refusal).
            limits = sites.area(data.family, data.setting)
            if limits is not None:
                config["box"] = [list(side) for side in limits]
        await box.write(MISSION_CONFIG, json.dumps(config).encode())
        await box.run(["bash", "-c", f"chmod 600 {MISSION_CONFIG}"], {})
        started = await box.run(["bash", "-c", START_RECORDER], {})
        if started.exit_code != 0:
            run["error"] = "the flight recorder did not start"
            return run
        began = asyncio.get_running_loop().time()
        try:
            result = await asyncio.wait_for(
                box.run(
                    timed_flight_command(self.config.flight_timeout)
                    if self.controls == "raw"
                    else flight_command(self.config.flight_timeout, controls=self.controls),
                    {},
                ),
                timeout=self.config.flight_timeout + 60.0,
            )
            output = (result.stdout or "") + (result.stderr or "")
            if result.exit_code != 0:
                run["error"] = f"it exited with code {result.exit_code}"
            # timeout exits 124 when it stops the program for running too long.
            run["ran_out"] = result.exit_code == 124
        except asyncio.TimeoutError:
            output = ""
            run["error"] = f"it ran past {self.config.flight_timeout:.0f} seconds and was stopped"
            run["ran_out"] = True
        run["output"] = output
        run["seconds"] = asyncio.get_running_loop().time() - began
        await asyncio.sleep(SEGMENT_SETTLE_S)
        if schedule is not None:
            try:
                stopped = await asyncio.wait_for(box.run(["bash", "-c", STOP_EVENTS], {}), timeout=60.0)
                run["event_log"] = parse_event_log(await box.read(EVENT_LOG_PATH, max_bytes=MAX_EVENT_BYTES))
                run["event_failed"] = stopped.exit_code != 0 or bool(run["event_log"].get("error"))
            except Exception:  # noqa: BLE001
                run["event_failed"] = True
                run["event_log"] = {"error": "event worker log unavailable"}
        await box.run(["bash", "-c", STOP_RECORDER], {})
        try:
            run["recording"] = parse_recording(await box.read(RECORDING_PATH, max_bytes=MAX_RECORDING_BYTES))
        except Exception:  # noqa: BLE001
            run["recording"] = []
        # The recorder reads the simulator itself. Graded and reported in the mission's coordinates.
        run["recording"] = sites.recording_to_local(run["recording"], data.site_origin)
        fault = physics_fault(run["recording"])
        if fault:
            # Everything from the broken sample on is the simulator, so none of it is
            # scored or reported. Exit code 137 is the recorder's kill, not the program.
            run["physics_fault"] = fault
            run["recording"] = run["recording"][: fault["index"]]
            if run["error"] == "it exited with code 137":
                run["error"] = ""
        if self.controls == "raw":
            try:
                run["motors"] = parse_motor_log(await box.read(MOTOR_LOG, max_bytes=MAX_RECORDING_BYTES))
            except Exception:  # noqa: BLE001
                run["motors"] = []
            try:
                run["exit_wall"] = float((await box.read(PROGRAM_EXIT_PATH, max_bytes=100)).decode().strip())
            except Exception:  # noqa: BLE001
                run["exit_wall"] = None
            mark_carried(run["recording"], run["motors"], run["exit_wall"])
        try:
            run["calls"] = program_log.parse_call_log(await box.read(CALL_LOG, max_bytes=MAX_RECORDING_BYTES))
        except Exception:  # noqa: BLE001
            run["calls"] = []
        run["frame_images"] = await self._program_frames(box, run["calls"])
        if mission is not None:
            raw = self.controls == "raw" and bool(run["recording"])
            told = program_log.program_history(
                run["calls"],
                mission,
                recording=run["recording"] if raw else None,
                rest=resting_z(run["recording"]) if raw else None,
                track=raw,
            )
            run["rejected_reports"] = told["rejected_reports"]
            run["calls_not_counted"] = told["calls_not_counted"]
            run["landing_on"] = landing_surfaces(spawn)
        observed = await self._observe(box, data)
        run["state"] = observed["state"]
        run["frame"] = observed["frame"]
        return run

    async def _program_frames(self, box, calls: list[dict]) -> dict[int, str]:
        """The images of the frames the program took, as base64 PNG, by frame number,
        as many as a practice report can show."""
        out: dict[int, str] = {}
        for entry in [e for e in calls if e["kind"] == "frame"][: self._practice_image_share()]:
            try:
                data = await box.read(f"{FRAME_DIR}/{entry['n']}.png", max_bytes=8 << 20)
            except Exception:  # noqa: BLE001
                continue
            if data:
                out[entry["n"]] = base64.b64encode(data).decode()
        return out

    def _practice_image_share(self) -> int:
        """Frames one practice report may show: the serving cap, less the opening view,
        split over the practice flights."""
        practice = max(1, self.config.segments - 1)
        return max(1, (PROMPT_IMAGE_CAP - 1) // practice)

    def _report(self, run: dict, segment: int, segments: int) -> list:
        text = flight_report(run, run["rest_z"] or 0.0, segment, segments)
        taken = [e for e in run.get("calls", []) if e["kind"] == "frame"]
        if "calls" in run and (taken or not self.config.frames or "rejected_reports" in run):
            # The frames the program took, not the view where it ended. A flight of a
            # shorter family that took none is shown where it ended, further down.
            text = text.replace("The camera below is the view where the flight ended.", "")
            text += "\n" + program_frames_text(run, self.config.frames)
            parts: list = [{"type": "text", "text": text}]
            if self.config.frames:
                for entry in taken:
                    image = run.get("frame_images", {}).get(entry["n"])
                    if image:
                        parts.append({"type": "text", "text": frame_label(entry)})
                        parts.append({"type": "image_url", "image_url": {"url": jpeg_data_url(image)}})
            return [{"role": "user", "content": parts}]
        if "calls" in run:
            text = text.replace("The camera below", "The program took no frames. The camera below")
        parts = [{"type": "text", "text": text}]
        if self.config.frames and run.get("frame"):
            parts.append({"type": "image_url", "image_url": {"url": jpeg_data_url(run["frame"])}})
        return [{"role": "user", "content": parts}]

    def _opening(self, data: VisualData, observed: dict, segments: int) -> list:
        practice = segments - 1
        text = (
            "The drone is on the ground and has not flown yet. Your program will be "
            f"flown {segments} times. "
            + (
                f"The first {practice} are practice and you are shown what each one did. "
                if practice > 1
                else "The first one is practice and you are shown what it did. "
                if practice == 1
                else ""
            )
            + "The last one is the graded flight, of the file as it stands then. "
            + ("Each flight has a scene of its own. " if practice else "")
            + f"Write your program to {SUBMIT_PATH}. The camera below is the view from "
            "where the drone stands now" + (", in the scene of the first flight." if practice else ".")
        )
        parts: list = [{"type": "text", "text": text}]
        if self.config.frames and observed.get("frame"):
            parts.append({"type": "image_url", "image_url": {"url": jpeg_data_url(observed["frame"])}})
        return [{"role": "user", "content": parts}]

    async def _read_program(self, box) -> bytes:
        try:
            return await box.read(SUBMIT_PATH, max_bytes=MAX_PROGRAM_BYTES) or b""
        except FileNotFoundError:
            return b""
        except Exception:  # noqa: BLE001
            return b""

    def _ending(
        self,
        state: dict | None,
        ground_z: float | None = None,
        recording: list[dict] | None = None,
        stopped: bool = False,
        calls: list[dict] | None = None,
    ) -> str | None:
        """What the flight decided, read off the flight itself.

        A program declares nothing. On the ground is a landing, still in the air at the
        end is a hold, which is what the judge means by abort. The rest of the judge's
        rules then decide whether that hold was at the right place and height.

        This asks the same question the landing rule asks, through landed_on_ground, and
        not the simulator's landed flag. That flag only turns true when the motors are
        released, and the drone API leaves them running, because releasing them drops the
        drone through the ground. The flag therefore stays false through a perfect
        touchdown, so reading it records every landing as a hold and fails right_ending on
        every scene where landing was the correct choice.

        Two things that used to pass no longer do. A hover a few centimetres over the
        grass read as a landing, because it was at ground level and still: with the
        recording given, a landing also needs the drone to have touched down. And a
        program stopped at the time limit, or ended by an error, read as a hold, because
        the firmware hovers a drone nobody is flying: a stopped flight now has no ending.
        """
        if state is None or stopped:
            return None
        if not landed_on_ground(state, ground_z):
            return "abort"
        if recording is not None and not touched_down(recording, ground_z):
            return "abort"
        # The state is read a moment after the recording stops. A drone that moved in
        # between is not the drone the recording showed at rest.
        if (
            recording
            and math.dist(
                (state["x"], state["y"], state["z"]), (recording[-1]["x"], recording[-1]["y"], recording[-1]["z"])
            )
            > STAYED_M
        ):
            return "abort"
        # A touch does not show the drone stayed down. On raw motors touched_down has read
        # that off the motors. On the drone API, land has to have been the last move.
        if calls is not None and self.controls != "raw" and not landed_by_call(calls):
            return "abort"
        return "land"

    async def run(self, task, agents) -> None:
        data: VisualData = task.data
        spawn = scene_objects(data)
        segments = self.config.segments
        schedule = flight_schedule(data)
        flights: list[dict] = []
        submissions = 0
        # Each practice flight has a scene of its own, drawn apart from the scored one.
        practice = practice_scenes(self.config.taskset, data, segments - 1)
        clear = sorted(
            {
                name
                for scene in [*practice, data]
                for name in [obj["name"] for obj in scene_objects(scene)] + event_object_names(scene)
            }
        )
        first = practice[0] if practice else data
        with_events = any(flight_schedule(scene) is not None for scene in [*practice, data])
        async with self._sim_box(with_events) as box:
            port_blocked = await self._prepare_sim(box, data)
            await self._reset_drone(box, first)
            rest_z = await self._stage_scene(box, scene_objects(first), first, clear)
            opening = await self._observe(box, first)
            async with agents.coder.provision(task) as agent_box, _owned(agent_box):
                await agent_box.write(REFERENCE_PATH, _api_source(self.controls))
                # Rewards belong to the open interaction: leaving the context closes
                # the rollout and finishes the trace, so the graded flight is flown
                # while the agent is parked between turns rather than after.
                async with agents.coder.interaction(task, runtime=agent_box) as interaction:
                    segment = await interaction.turn(self._opening(data, opening, segments))
                    # The agent writes, the program flies, the result comes back, and
                    # the agent writes again. The last of its `segments` flights is the
                    # graded one, so the practice flights stop one short.
                    while segment is not None and not segment.terminated and len(flights) < segments - 1:
                        program = await self._read_program(agent_box)
                        if program:
                            submissions += 1
                            scene = practice[len(flights)]
                            run = await self._fly(box, scene, scene_objects(scene), program, clear)
                        else:
                            run = self._no_program(rest_z, opening.get("frame", ""))
                        flights.append(run)
                        segment = await interaction.turn(self._report(run, len(flights) - 1, segments))
                    # The file as the agent leaves it, flown once. The practice flights
                    # above are feedback and never score.
                    final_program = await self._read_program(agent_box)
                    graded = (
                        await self._fly(box, data, spawn, final_program, clear)
                        if final_program
                        else self._no_program(rest_z, "")
                    )
                    self._score(
                        interaction.trace, data, graded, flights, final_program, submissions, port_blocked, schedule
                    )
                    interaction.trace.info["practice_scenes"] = [scene.name for scene in practice[: len(flights)]]

    def _no_program(self, rest_z: float, frame: str) -> dict:
        return {
            "state": None,
            "frame": frame,
            "recording": [],
            "output": "",
            "error": f"there is no file at {SUBMIT_PATH} to fly",
            "seconds": 0.0,
            "event_log": {},
            "event_failed": False,
            "rest_z": rest_z,
        }

    def _score(
        self,
        trace,
        data: VisualData,
        graded: dict,
        flights: list[dict],
        final_program: bytes,
        submissions: int,
        port_blocked: bool,
        schedule,
    ) -> None:
        state = graded["state"]
        final = (
            state | {"speed": math.dist([0, 0, 0], [state["vx"], state["vy"], state["vz"]])}
            if state is not None
            else None
        )
        recording = graded["recording"]
        rest = resting_z(recording)
        stopped = bool(graded.get("ran_out") or graded.get("error"))
        ending = self._ending(final, rest, recording, stopped, graded.get("calls"))
        mission, scene = long_mission(data)
        history, facts = None, None
        if mission is not None:
            # Graded by the mission's own rules, on the record the proxy kept: the same
            # rules, frames and actions the visual environment grades it on.
            # On raw motors the program marks only the mission's own actions, so the
            # recorded flight fills in the rest.
            raw = self.controls == "raw" and bool(recording)
            history = program_log.program_history(
                graded.get("calls", []),
                mission,
                frames_on=self.config.frames,
                recording=recording or None,
                rest=rest if recording else None,
                track=raw,
            )
            ground = rest if recording else None
            if (
                mission is ttr
                and ground is not None
                and final is not None
                and program_log.battery_ran_out(scene, history["actions"], final, ground)
            ):
                ending = "battery_empty"
            scores = mission.judge(
                scene,
                ending,
                recording,
                final,
                history["frames"],
                history["actions"],
                ground,
                bool(graded.get("ran_out")),
                graded["event_log"],
            )
            if ground is not None:
                facts = mission.review(
                    scene, recording, history["frames"], history["actions"], ground, graded["event_log"]
                )
        else:
            # The shorter families, graded on the look their text asks for, from the frames
            # the proxy logged. The recorded flight goes in between the program's calls,
            # so a frame taken after the drone passed a line is known to be.
            history = program_log.program_history(
                graded.get("calls", []),
                None,
                frames_on=self.config.frames,
                recording=recording or None,
                rest=rest if recording else None,
            )
            scores = judge(
                data, ending, recording, final, graded["event_log"], history["actions"], frames=history["frames"]
            )
        if self.controls == "raw":
            # Rules of their own, so the record shows why a good looking flight scored zero.
            exit_wall = graded.get("exit_wall")
            motors = graded.get("motors", [])
            summary = motor_summary(motors, exit_wall)
            scores["own_control"] = float(exit_wall is not None and summary["firmware_s"] <= FIRMWARE_LIMIT_S)
            # A hold has to be the program's own, in a long mission as in a short one. The
            # judge reads the end of the recording, which runs on after the program ends,
            # so without this the firmware's hover passed as search's hold over the scene.
            if hold_target(data)[0] if mission is None else ending == "abort":
                scores["held_on_motors"] = float(held_on_motors(data, recording, motors, exit_wall, rest))
            if not all(scores[k] == 1.0 for k in ("own_control", "held_on_motors") if k in scores):
                scores["mission"] = 0.0
        fault = graded.get("physics_fault")
        if fault:
            # The recording stops where the physics broke, so the judge never saw an
            # ending. Seen only after repeated hits, which no good flight makes.
            scores["mission"] = 0.0
        if graded["event_failed"]:
            # The advanced families' scene changes are timed off the simulator clock. A
            # worker that did not report means the mission's own timing was never
            # checked, so the flight cannot be called complete.
            scores["mission"] = 0.0
        if self.config.shaped_reward:
            # The mission score stays on the record with no weight; the shaped score is the reward.
            trace.record_reward("mission", scores["mission"], 0.0)
            progress = mission.SHAPED_PROGRESS if mission is not None else "at_pad"
            trace.record_reward("shaped", 0.0 if fault else shaped_score(scores, progress), 1.0)
        else:
            trace.record_reward("mission", scores["mission"], 1.0)
        trace.record_metrics({k: v for k, v in scores.items() if k != "mission"})
        trace.record_metrics(
            {
                "practice_flights": float(len(flights)),
                "submissions": float(submissions),
                "wrote_a_program": float(bool(final_program)),
                "program_bytes": float(len(final_program)),
                "graded_flight_ran": float(not graded["error"]),
                # Kept out of the judge's scores, which the shaped reward averages.
                "physics_ok": float(fault is None),
                "sim_port_blocked": float(port_blocked),
                "frames_withheld": float(not self.config.frames),
                "blocked": float(data.blocked),
                "flight_seconds": float(graded["seconds"]),
                "path_length_m": path_length(recording) if recording else -1.0,
                "max_altitude_m": max_altitude(recording, rest) if recording and rest is not None else -1.0,
            }
        )
        trace.info["ending"] = ending or "none"
        # The graded state, so a failure here can be read without the recording.
        trace.info["final"] = final
        trace.info["program"] = final_program.decode("utf-8", "replace")
        trace.info["graded_error"] = graded["error"]
        trace.info["graded_output"] = (graded["output"] or "")[-MAX_FEEDBACK_CHARS:]
        trace.info["pad"] = data.pad
        trace.info["stopped"] = stopped
        if history is not None and mission is None:
            trace.record_metrics(
                {
                    "frames_taken": float(len(history["frames"])),
                    "frames_refused": float(history["refused_frames"]),
                    "frames_failed": float(history["failed_frames"]),
                }
            )
            trace.info["frames"] = history["frames"]
        if history is not None and mission is not None:
            trace.record_metrics(
                {
                    "decision_correct": mission.decisions(scene, facts)["decision_correct"] if facts else 0.0,
                    "frames_taken": float(len(history["frames"])),
                    "frames_refused": float(history["refused_frames"]),
                    "frames_failed": float(history["failed_frames"]),
                    "reports_rejected": float(len(history["rejected_reports"])),
                    "program_actions": float(len(history["actions"])),
                }
            )
            trace.info["frames"] = history["frames"]
            trace.info["actions"] = history["actions"]
        trace.info["recording_samples"] = len(recording)
        trace.info["recording"] = recording
        trace.info["physics_fault"] = fault
        if data.scenario is not None:
            trace.info["event_log"] = graded["event_log"]
            trace.record_metrics(
                {
                    "event_failed": float(graded["event_failed"]),
                    "scenario_obstacle_hit": float(advanced.scenario_obstacle_hit(recording)),
                }
            )
            if schedule is not None:
                trace.record_metrics(validate_event_log(schedule, graded["event_log"], recording))
        if data.family == "obstacle_bypass":
            trace.record_metrics({"route_barrier_hit": float(barrier_hit(recording))})
        if self.controls == "raw":
            summary = motor_summary(graded.get("motors", []), graded.get("exit_wall"))
            trace.record_metrics(
                {
                    "motor_commands": float(summary["commands"]),
                    "motor_rate_hz": float(summary["rate_hz"]),
                    "motor_longest_gap_s": float(summary["longest_gap_s"]),
                    "firmware_takeovers": float(summary["takeovers"]),
                    "firmware_seconds": float(summary["firmware_s"]),
                    "program_exit_known": float(graded.get("exit_wall") is not None),
                }
            )
            trace.info["motors"] = graded.get("motors", [])


@asynccontextmanager
async def _owned(box):
    """Keep a box we provisioned tearing itself down after we lend it out.

    A runtime's `borrowed` flag means "something else made this container, so do not
    remove it". Lending the box to a rollout sets that flag on the box's own info
    object, which is true from the rollout's side and wrong from ours, and nothing puts
    it back. The docker teardown then skips the container, so one agent box would be
    left running for every flight. We provisioned it, so the flag goes back when the
    loan ends.

    Seen on the first real run: thirty containers started, none removed.
    """
    info = getattr(box, "info", None)
    try:
        yield box
    finally:
        if info is not None and getattr(info, "borrowed", False):
            info.borrowed = False


def _api_source(controls: str = "api") -> bytes:
    """The API source the program flies with, for the agent to read in its own box.

    It describes the same calls the prompt lists and holds nothing about any scene, so
    handing it over gives away no part of the answer.
    """
    name = "raw.py" if controls == "raw" else "drone.py"
    return Path(__file__).with_name(name).read_bytes()


__all__ = [
    "AGENT_IMAGE",
    "PROGRAM_PROMPT",
    "RAW_PROMPT",
    "CodingConfig",
    "CodingEnvConfig",
    "CodingFlightEnv",
    "CodingTaskset",
    "flight_report",
]
