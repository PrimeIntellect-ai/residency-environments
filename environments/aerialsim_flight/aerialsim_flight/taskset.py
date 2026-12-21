"""Flight missions scored by re-running the submitted program on a fresh simulator."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shlex
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1.runtimes import (
    DockerConfig,
    PrimeConfig,
    provision_runtime,
)

IMAGE = "prime/nahidalam/aerialsim-city-park:v4"
PRIME_GPU = "H100_80GB"
"""The card a prime sandbox is asked for. Prime refuses a GPU count with no model name.
Create takes A100_80GB, H100_80GB, H200_141GB and RTX_PRO_6000. On 2026-12-17 only the
first two would start. The A100 renders about 6 frames a second, too slow to fly. On the
H100 all 30 program flights passed on 2026-12-18."""

PRIME_SPOT_ENV = "AERIALSIM_PRIME_SPOT"
# Our simulator boxes carry this label. Only a sandbox with it is asked for as spot.
PRIME_LABEL = "aerialsim"


def ask_prime_for_spot() -> None:
    """Make our own prime GPU sandboxes spot ones. Set AERIALSIM_PRIME_SPOT=0 to turn it off.

    Prime refuses an on-demand GPU sandbox on accounts without that grant and takes a
    spot one. verifiers 0.5.1 has no setting for it, so the request is changed here. Only a
    request carrying PRIME_LABEL is changed: another environment in the same process keeps
    what it asked for. A spot sandbox can be taken away during a flight, and that flight
    then ends in an error.
    """
    from verifiers.v1.runtimes.backends.prime import PrimeBackend

    if getattr(PrimeBackend, "_aerialsim_spot", False):
        return
    build = PrimeBackend._create_request

    def create_request(self, scope):
        request = build(self, scope)
        if request.gpu_count and PRIME_LABEL in (request.labels or []) and os.environ.get(PRIME_SPOT_ENV, "1") != "0":
            request.spot = True
        return request

    PrimeBackend._create_request = create_request
    PrimeBackend._aerialsim_spot = True


ask_prime_for_spot()

PREPARE_SIM = r"""
N=/usr/local/nvidia/lib64
if [ -e $N/libGLX_nvidia.so.0 ]; then
    echo $N > /etc/ld.so.conf.d/prime-nvidia.conf && ldconfig
    mkdir -p /etc/vulkan/icd.d
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s/libGLX_nvidia.so.0","api_version":"1.3"}}\n' $N \
        > /etc/vulkan/icd.d/nvidia_icd.json
    T='GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX2,-AVX,-AVX2_Usable,-AVX_Usable,-AVX_Fast_Unaligned_Load,-ERMS,-FSRM'
    grep -q GLIBC_TUNABLES /usr/local/bin/start_sim.sh \
        || sed -i "s|XDG_RUNTIME_DIR=/tmp/runtime-airsim_user|& $T|" /usr/local/bin/start_sim.sh
fi
"""
"""Two fixes a prime GPU sandbox needs before the simulator starts. Found 2026-12-17.

A prime sandbox mounts the NVIDIA driver at /usr/local/nvidia and registers nothing for
Vulkan, so the game would draw on the CPU. This names the driver to Vulkan. The image's
own fallback downloads a driver, which a grading sandbox with no network cannot do.

The game then died within ten seconds with an illegal instruction, inside a memory copy
to GPU memory. The sandbox's virtual machine cannot run the C library's AVX copy on that
memory. The tunable makes the C library pick its plain copy for the game.

Neither applies where the driver is not mounted there, so docker is untouched."""

START_SIM = PREPARE_SIM + "nohup /usr/local/bin/start_sim.sh > /tmp/start_sim.out 2>&1 &"
# A tag is mutable: whoever owns the image can repush a tag over a different world, and a
# graded flight would silently come to mean something else. What the registry records about
# the build that was graded is written down here, from
# `prime images list --search aerialsim-city-park --output json`, whose table output omits
# these fields.
#
# Neither id nor path is known to be a content hash. Whether a repush changes them has not
# been tested, so treat them as identifiers of this registry row rather than a pin on the
# world inside it. `rootfs-cas` hints at content-addressed storage, which is a hint and not
# evidence. If a content digest becomes available, pin that instead.
IMAGE_ID = "ov1vu1inu0nnnjmupzwgvz5f"
IMAGE_PATH = "cmowyasi8001x12c336jqujs6/tyubizbabbzxkqkfxks5vhb3/linux-amd64/rootfs-cas"
IMAGE_SIZE_BYTES = 3_456_186_777
IMAGE_PUSHED_UTC = "2026-12-19T18:48:30Z"
SIM_BOOT_TRIES = 90
SIM_BOOT_WAIT_S = 5.0
SUBMIT_PATH = "/app/flight.py"
MAX_PROGRAM_BYTES = 200_000
FLIGHT_TIMEOUT_S = 240.0
SIM_PORT_DEFAULT = 41451
GRADE_CACHE_KEEP = 8

GOAL_HOLD_S = 2.0
"""A hover or a reach has to hold its place for the last this many seconds of the flight,
not only be there at the one moment the final state is read."""
HOLD_TEXT = f"Hold it there for at least {GOAL_HOLD_S:g} seconds before your program ends."
LAND_TEXT = (
    "Make d.land() the last call that moves the drone. A landing is read from that call and "
    "from the drone touching the ground."
)

MISSIONS = [
    {
        "name": "hover_at_height",
        "kind": "hover",
        "target": [0.0, 0.0, 10.0],
        "text": "Take off and hover 10 meters above the ground, over the point you took off from. " + HOLD_TEXT,
    },
    {
        "name": "reach_position",
        "kind": "reach",
        "target": [25.0, 10.0, 8.0],
        "text": "Fly to position x=25, y=10 at 8 meters height and hover there. " + HOLD_TEXT,
    },
    {
        "name": "reach_and_land",
        "kind": "land",
        "target": [20.0, -5.0, 0.0],
        "text": "Fly to position x=20, y=-5 and land there. " + LAND_TEXT,
    },
]

GOAL_KINDS = ("hover", "reach", "land")
GOAL_NAMES = {"hover": "hover_at_height", "reach": "reach_position", "land": "reach_and_land"}
GOAL_X = (12, 24)
GOAL_Y = (-6, 6)
"""Where a varied reach or land target can be: the strip of the park the visual families
fly over, in whole metres."""
GOAL_HOVER_M = (6, 11)
GOAL_REACH_M = (5, 9)
GOAL_RADIUS_M = 2.5
"""How far sideways from its target a flight may end. It applies to the hover as well,
whose target is the launch point: a hover 80 m away used to pass."""


def varied_missions(start_seed: int, count: int, only: str | None = None) -> list[dict]:
    """Flight goals with a target drawn for each seed, three kinds in turn.

    The three fixed goals never change, so three memorised programs pass them forever.
    These ask for the same three things at a height and a place that changes. With `only`
    every goal is of that one kind, a seed each, and they are the same goals that kind
    gets when the three fly in turn."""
    import random

    out = []
    for i in range(count):
        kind, seed = (only, start_seed + i) if only else (GOAL_KINDS[i % 3], start_seed + i // 3)
        rng = random.Random(f"flight_goal_v1:{kind}:{seed}")
        x, y = rng.randint(*GOAL_X), rng.randint(*GOAL_Y)
        if kind == "hover":
            h = rng.randint(*GOAL_HOVER_M)
            target, text = (
                [0.0, 0.0, float(h)],
                (f"Take off and hover {h} meters above the ground, over the point you took off from. {HOLD_TEXT}"),
            )
        elif kind == "reach":
            h = rng.randint(*GOAL_REACH_M)
            target, text = (
                [float(x), float(y), float(h)],
                (f"Fly to position x={x}, y={y} at {h} meters height and hover there. {HOLD_TEXT}"),
            )
        else:
            target, text = [float(x), float(y), 0.0], f"Fly to position x={x}, y={y} and land there. {LAND_TEXT}"
        out.append({"name": f"{GOAL_NAMES[kind]}_{seed:04d}", "kind": kind, "target": target, "text": text})
    return out


PROMPT = """You control a drone in a photoreal simulator through Python.

In python3:

    from aerialsim_flight.drone import connect
    d = connect()
    d.takeoff(height=8)
    d.goto(20, 0, -8, speed=3)
    d.state()
    d.camera()
    d.land()

Positions are NED: x north, y east, z down. The ground is not at z = 0:
in this world it sits about 1.8 meters below it. So read heights from
d.state()["altitude"], which is meters above the ground, and d.takeoff
takes a height above the ground too. d.state()["ground_z"] gives the
ground in simulator z, so 10 meters up is z = ground_z - 10.

Any height a mission asks for is a height above the ground.

Also available: velocity, attitude, rates, hover, path, camera_control.
Each call blocks until the maneuver finishes. Use d.state() to check
where you are.

You must write your flight program to /app/flight.py before you finish.
That file is the only thing scored: it is re-run on a fresh simulator
and the whole flight there sets your reward. The drone must finish the
mission without hitting anything, and a landing means wheels on the
ground, not a hover. Flying in your own sandbox is practice and earns
nothing. If /app/flight.py is missing or does not fly, you score zero.

The graded program can import aerialsim_flight, math, and time. Other
imports are rejected.

Mission: {text}
"""

READ_STATE = (
    "import json, cosysairsim as a\n"
    "c = a.MultirotorClient()\n"
    "c.confirmConnection()\n"
    "s = c.getMultirotorState()\n"
    "k = s.kinematics_estimated\n"
    "v = k.linear_velocity\n"
    "print(json.dumps({'x': k.position.x_val, 'y': k.position.y_val,"
    " 'z': k.position.z_val,"
    " 'landed': s.landed_state == a.LandedState.Landed,"
    " 'speed': (v.x_val**2 + v.y_val**2 + v.z_val**2) ** 0.5}))\n"
)

RESET_SIM = "import cosysairsim as a\nc = a.MultirotorClient()\nc.confirmConnection()\nc.reset()\n"

COLLISION_HOLD_FRAMES = 3
"""After a collision read that cleared a hit, how many game frames the recorder waits
before it reads again. See COLLISION_READS."""

COLLISION_READS = (
    '''
# How the recorder reads collisions without making the drone fall through the ground.
#
# The simulator keeps one collision record. Reading it clears its flag, and the physics
# only hears of a hit when the flag is still set at the start of the next game frame. So
# a read between a hit and the next frame hides that hit from the physics. On a machine
# that runs ten frames a second, a read every 0.1 s hides nearly every one, and the drone
# sinks through whatever stopped it. Found on a Prime H100 sandbox, 2026-12-18.
#
# A read that finds no new hit clears nothing. So the recorder reads on every sample as
# before, and only after a read that did clear a hit it waits HOLD_FRAMES game frames.
# The drone is still pressing on the surface, so the hit repeats on the next frame and
# reaches the physics. The length of a frame is measured from how often the simulator
# moves the drone.
#
# A hit read late still goes on the sample it belongs to: the hit and the sample are
# both stamped by the simulator's clock, and samples wait in memory until the next read.
#
# Known limit: the simulator keeps only the latest hit. Two hits on different things
# between two reads leave only the second in the recording. Between two reads there is
# one sample, about 0.1 s, or HOLD_FRAMES frames after a read that found a hit.
import signal
HOLD_FRAMES = %d
_pose = {"last": None, "at": 0.0, "gaps": []}
_hits = {"now": None, "before": None, "new": False, "wait_until": 0.0, "shown": 0.0, "sample_ns": 0, "stop": False}
_read_state, _read_collision = c.getMultirotorState, c.simGetCollisionInfo

def frame_seconds():
    gaps = sorted(_pose["gaps"])
    return gaps[len(gaps) // 4] if len(gaps) >= 5 else 0.2

def wait(seconds):
    """Sleep, and meanwhile time how often the simulator moves the drone."""
    end = time.time() + seconds
    while not _hits["stop"]:
        left = end - time.time()
        if left <= 0:
            return
        try:
            p = c.simGetVehiclePose().position
        except Exception:
            time.sleep(left)
            return
        key, now = (p.x_val, p.y_val, p.z_val), time.time()
        if key != _pose["last"]:
            if _pose["last"] is not None and now - _pose["at"] < 1.0:
                _pose["gaps"] = (_pose["gaps"] + [now - _pose["at"]])[-50:]
            _pose["last"], _pose["at"] = key, now
        time.sleep(min(0.003, left))

def state(*args, **kwargs):
    s = _read_state(*args, **kwargs)
    _hits["sample_ns"] = int(getattr(s, "timestamp", 0) or 0)
    return s

def collision(*args, **kwargs):
    """The latest collision record. Reads the simulator unless a hit was just cleared."""
    if _hits["now"] is None or time.time() >= _hits["wait_until"]:
        first = _hits["now"] is None
        _hits["before"], _hits["now"], _hits["new"] = _hits["now"], _read_collision(*args, **kwargs), True
        if _hits["now"].has_collided:
            _hits["wait_until"] = time.time() + min(1.0, HOLD_FRAMES * frame_seconds())
        elif first:
            _hits["shown"] = float(_hits["now"].time_stamp)
    return _hits["now"]

class Samples:
    """Holds samples back until a collision read has covered them, then writes them."""

    def __init__(self, file):
        self.file, self.waiting = file, []

    def write(self, line):
        self.waiting.append((_hits["sample_ns"], json.loads(line)))
        if _hits["new"]:
            self.release(True)

    def release(self, read_this_sample):
        now, before = _hits["now"], _hits["before"]
        for i, (sample_ns, row) in enumerate(self.waiting):
            current = read_this_sample and i == len(self.waiting) - 1
            hit = now if current or before is None or now.time_stamp <= sample_ns else before
            stamp = float(hit.time_stamp)
            row["collision_t"], row["hit"] = stamp, str(hit.object_name)
            row["collided"] = stamp > _hits["shown"] or bool(current and hit.has_collided)
            _hits["shown"] = max(_hits["shown"], stamp)
            self.file.write(json.dumps(row) + "\\n")
        self.waiting, _hits["new"] = [], False
        self.file.flush()

    def flush(self):
        pass

    def finish(self):
        """Write what is still waiting, after one last read."""
        try:
            last = _read_collision()
            _hits["before"], _hits["now"] = _hits["now"] or last, last
        except Exception:
            pass
        if _hits["now"] is not None:
            self.release(False)
        self.file.flush()

def _stop(*_):
    _hits["stop"] = True

c.getMultirotorState, c.simGetCollisionInfo = state, collision
out = Samples(out)
signal.signal(signal.SIGTERM, _stop)
'''
    % COLLISION_HOLD_FRAMES
)

# Samples the drone ten times a second for the whole graded flight.
RECORDER_SOURCE = (
    """import json, sys, time, cosysairsim as a
c = a.MultirotorClient()
c.confirmConnection()
out = open(sys.argv[1], "w")
t0 = time.time()
"""
    + COLLISION_READS
    + """while not _hits["stop"]:
    try:
        s = c.getMultirotorState()
        k = s.kinematics_estimated
        v = k.linear_velocity
        ci = c.simGetCollisionInfo()
        out.write(json.dumps({"t": round(time.time() - t0, 2), "x": k.position.x_val,
            "y": k.position.y_val, "z": k.position.z_val,
            "speed": (v.x_val**2 + v.y_val**2 + v.z_val**2) ** 0.5,
            "collided": bool(ci.has_collided), "collision_t": float(ci.time_stamp), "hit": str(ci.object_name),
            "landed": s.landed_state == a.LandedState.Landed}) + "\\n")
        out.flush()
    except Exception as exc:
        print("sample failed:", repr(exc), file=sys.stderr, flush=True)
    wait(0.1)
out.finish()
"""
)
RECORDING_PATH = "/tmp/recording.jsonl"
MAX_RECORDING_BYTES = 4_000_000
LANDING_TOLERANCE_M = 0.3
TOUCHDOWN_SPEED_MPS = 0.5
"""Slow enough at ground level to count as down.

One number, so the landing rule and the touchdown rule cannot drift apart. It is not the
settling speed used to find ground level: that one detects a drone sitting perfectly
still, and it is too strict here, failing a drone already resting on the grass."""
CRASH_SPEED_MPS = 2.0
SETTLE_SPEED_MPS = 0.3
SETTLE_WINDOW_S = 3.0
TAKEOFF_CLEARANCE_M = 1.0
TAKEOFF_SETTLE_M = 3.0
"""How high the drone has to get before a ground touch counts as a crash.

The simulator drops the drone out of its own takeoff: it climbs to about 1.5 m, where
takeoffAsync hands the climb over, falls back to the ground at around 2.3 m/s, and then
flies the rest of the mission normally. That is 0.3 m/s over the crash limit, so the
flight failed no_collision and scored zero however well it was flown. The drone did
nothing wrong and could do nothing about it.

The rate is hardware sensitive, from a few percent of flights on one machine to almost
all of them on another, so it can wipe out a whole run.

Three metres is above every drop recorded, 142 of 144 of which peaked between 1.50 and
1.60 m, and far below the 5 to 8 m these missions cruise at, so a dive out of cruise
still counts."""
TAKEOFF_BOUNCE_SPEED_MPS = 4.0
"""Fastest a touch may be and still be read as the takeoff drop. Falling 3 m reaches
about 7.7 m/s, so this keeps a genuinely hard impact during takeoff counted."""
MAX_SAMPLE_GAP_S = 1.0
END_MATCH_M = 1.0
START_RECORDER = (
    f"umask 077; rm -f {RECORDING_PATH}; nohup /usr/bin/python3 /tmp/record_flight.py {RECORDING_PATH} "
    "> /tmp/recorder.log 2>&1 & echo $! > /tmp/recorder.pid; sleep 0.5; test -s /tmp/recorder.pid"
)
STOP_RECORDER = "kill $(cat /tmp/recorder.pid) 2>/dev/null; sleep 0.3; true"

CHECK_SIM = "import cosysairsim as a; a.MultirotorClient().confirmConnection()"

AIRSIM_LOG = "/tmp/airsim.log"
"""Where the launcher writes. Its existence is what separates a simulator that has not
been launched yet from one that was launched and died."""
START_SIM_OUT = "/tmp/start_sim.out"

LAUNCHER_PATTERN = "[s]tart_sim.sh"
"""The launcher script's command line, bracketed for the same reason as SIM_PATTERN."""

SIM_PATTERN = "[C]ityPark.*(Shipping|Development|-RenderOffScreen)"
"""The game's command line, bracketed so the pattern never matches the shell running it.

`pgrep -f` and `pkill -f` read full command lines, and on Linux `pgrep -a` lists them, so an
unbracketed pattern finds the very process doing the search. `pkill -f CityPark` could kill
its own shell part way through a restart sequence. The regex `[C]ityPark` matches CityPark
but not the literal text "[C]ityPark", so the searcher stops finding itself."""

SIM_ALIVE = rf"""
running=$(pgrep -f '{SIM_PATTERN}' 2>/dev/null | grep -cv '^$' || true)
[ "${{running:-0}}" -gt 0 ] && exit 0
[ -s {AIRSIM_LOG} ] || exit 2
exit 1
"""
"""Is the simulator alive, dead, or not started yet?

start_sim.sh ends in `sleep infinity`, so the container stays up whether or not the
simulator lives, and without this check the outer poll waits its whole budget on a corpse.
A boot that works answers in about 30 seconds. A boot that fails never answers, so the
wait is pure waste and a run of failures costs simulator-hours."""


SAVE_SIM_LOGS = rf"""
for f in {AIRSIM_LOG} {START_SIM_OUT}; do
    [ -s "$f" ] && cp -f "$f" "$f.attempt1" 2>/dev/null
done
true
"""
"""Keep the first attempt's evidence before anything can destroy it.

Copy only. Clearing is a separate step that happens after the first game is actually dead,
because a game that is alive but silent can write to its log between a clear and a kill,
and the next attempt would read that line as its own launch.

Relaunching truncates the launcher's output and the game truncates its own log, so without
this the only logs that survive a restart are the second attempt's, and the cause written
during the first is gone."""

STOP_SIM = rf"""
pkill -f '{LAUNCHER_PATTERN}' 2>/dev/null || true
pkill -f '{SIM_PATTERN}' 2>/dev/null || true
for _ in $(seq 1 20); do
    pgrep -f '{SIM_PATTERN}' >/dev/null 2>&1 && {{ sleep 0.5; continue; }}
    pgrep -f '{LAUNCHER_PATTERN}' >/dev/null 2>&1 && {{ sleep 0.5; continue; }}
    exit 0
done
pkill -9 -f '{LAUNCHER_PATTERN}' 2>/dev/null || true
pkill -9 -f '{SIM_PATTERN}' 2>/dev/null || true
sleep 1
true
"""
"""Stop the whole first attempt and wait for it to be gone.

**The body carries no comments on purpose.** `bash -c` puts the entire script on the
shell's own command line, and `pkill -f` searches command lines, so any prose in the body
that a pattern matches makes the script kill the shell running it. The bracketing is not
enough: an earlier version explained itself in comments that contained the literal text
"start_sim.sh", which `[s]tart_sim.sh` matches, so it would have killed itself on the first
line. Everything explanatory lives here instead, and a test asserts that no pattern in any
of these scripts matches the script it sits in.

The launcher has to go too, not just the game. The launcher script starts the game near its
top and then polls for ten minutes before ending in a sleep, so it always outlives its game.
That is harmless once it has launched. It is not harmless if the first attempt died while
still installing NVIDIA userspace: its launch line is still ahead of it, so it would start a
second game beside the second attempt's, both fighting for port 41451, and write to the log
the next alive check reads.

An orphaned wget from that install may survive this. That is harmless here: it writes only
to /tmp/nvidia.run, binds no port and touches neither log."""

CLEAR_SIM_LOGS = rf"""
: > {AIRSIM_LOG} 2>/dev/null || true
: > {START_SIM_OUT} 2>/dev/null || true
true
"""
"""Clear the live logs immediately before relaunching, once the old game is dead.

This has to happen, because the game truncates its log when it launches, not when the
launcher starts, and the launcher can spend minutes installing NVIDIA userspace first.
Leaving the first attempt's log in place would leave a non-empty file sitting there, and the
alive check reads a non-empty log as "the game launched". It would answer "launched and
died" while the second attempt was still preparing.

And it has to happen after the stop, not before, or a game that is alive but silent can
write again between the clear and the kill."""

SIM_DIAGNOSTICS = rf"""
echo "--- game process"
pgrep -af '{SIM_PATTERN}' || echo "(no game process)"
echo "--- port 41451"
(echo > /dev/tcp/localhost/41451) 2>/dev/null && echo open || echo closed
echo "--- tail of /tmp/airsim.log"
tail -n 25 /tmp/airsim.log 2>/dev/null || echo "(no airsim.log)"
echo "--- tail of /tmp/start_sim.out"
tail -n 15 /tmp/start_sim.out 2>/dev/null || echo "(no start_sim.out)"
echo "--- first attempt, kept before the restart overwrote these"
tail -n 25 /tmp/airsim.log.attempt1 2>/dev/null || echo "(none)"
tail -n 15 /tmp/start_sim.out.attempt1 2>/dev/null || echo "(none)"
echo "--- memory"
free -m 2>/dev/null | head -2
echo "--- gpu"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "(no nvidia-smi)"
echo "--- disk"
df -h /tmp 2>/dev/null | tail -1
"""
"""What to read off the box when the simulator will not start.

The simulator already writes /tmp/airsim.log and start_sim.sh writes /tmp/start_sim.out.
Discarding them on failure leaves no evidence of why. Nothing here is new
instrumentation; it is reading what was already there."""

EXCUSE_TAKEOFF_BOUNCE = True
"""Whether the takeoff drop is excused. Set false for the older rule, which is the only way
to compare against runs scored under it."""

GATE_SOURCE = (Path(__file__).with_name("grade_flight.py")).read_bytes()
PROXY_SOURCE = (Path(__file__).with_name("rpc_proxy.py")).read_bytes()
PROXY_PORT = 41452
FLIGHT_USER = "flight_user"


BLOCK_SIM_PORT = f"""# Keep the flight user off the simulator port, so its program can only use the proxy.
# nft goes first: the kernel of a Prime sandbox has no iptables owner match, so the
# iptables rule cannot install there. iptables is the fallback for a box without nft.
# Blocked is only said after it is seen: a connection as the flight user has to fail
# while root's still gets through. A rule that installed and does nothing says not blocked.
flight_uid=$(id -u {FLIGHT_USER})
if nft add table inet aerialsim >/dev/null 2>&1 \\
  && nft add chain inet aerialsim output '{{ type filter hook output priority 0 ; policy accept ; }}' >/dev/null 2>&1 \\
  && nft flush chain inet aerialsim output >/dev/null 2>&1 \\
  && nft add rule inet aerialsim output meta skuid $flight_uid tcp dport {SIM_PORT_DEFAULT} reject >/dev/null 2>&1
then :
else
  iptables -A OUTPUT -p tcp --dport {SIM_PORT_DEFAULT} -m owner --uid-owner $flight_uid -j REJECT >/dev/null 2>&1 || true
fi
reaches_sim() {{
  sudo -u "$1" python3 -c "import socket; socket.create_connection(('127.0.0.1', {SIM_PORT_DEFAULT}), 3)" >/dev/null 2>&1
}}
if reaches_sim root && ! reaches_sim {FLIGHT_USER}; then echo PORT_BLOCKED; else echo PORT_NOT_BLOCKED; fi
"""


def start_proxy(controls: str = "api") -> str:
    """The script that starts the filtered proxy with the allowlist for these controls."""
    return f"""set -e
id -u {FLIGHT_USER} >/dev/null 2>&1 || useradd -M -s /usr/sbin/nologin {FLIGHT_USER}
chmod 644 /tmp/flight.py /tmp/grade_flight.py /tmp/rpc_proxy.py
# The simulator's own logs are not the program's to read.
chmod 600 /tmp/airsim.log /tmp/start_sim.out 2>/dev/null || true
chmod -R o-rwx /opt/*/Linux/*/Saved 2>/dev/null || true
# What the proxy writes holds the flight's hidden record: root only.
umask 077
nohup python3 /tmp/rpc_proxy.py {PROXY_PORT} {SIM_PORT_DEFAULT} {controls} > /tmp/proxy.log 2>&1 &
for i in $(seq 1 20); do
  grep -q PROXY_READY /tmp/proxy.log && break
  sleep 0.5
done
grep -q PROXY_READY /tmp/proxy.log || {{ echo PROXY_DEAD; cat /tmp/proxy.log; exit 1; }}
{BLOCK_SIM_PORT}"""


START_PROXY = start_proxy("api")

GOAL_RECORDER = RECORDER_SOURCE.replace(
    '"x": k.position.x_val,', '"wall": round(time.time(), 3), "x": k.position.x_val,'
)
"""The goal flights' recorder: each row also carries the box's clock, so the rows the
program flew can be told from the three seconds the recorder runs on after it ends."""
assert GOAL_RECORDER != RECORDER_SOURCE
GOAL_EXIT_PATH = "/tmp/goal_program_exit"
"""When the goal program ended, on the simulator box's clock."""
GOAL_API_DIR = "/tmp/aerialsim_goal_api"
"""Today's drone API, put in front of the copy in the image for the graded flight, so
every call that moves the drone is logged by the proxy whatever the image holds."""
GOAL_FRAME_BUDGET = 1000


def goal_flight_command(seconds: float = FLIGHT_TIMEOUT_S) -> list[str]:
    """Run the submitted program as the flight user, then write the box's clock to
    GOAL_EXIT_PATH. The timeout runs inside the shell, so the time is written when the
    program is stopped for running too long, too."""
    inner = shlex.join(
        [
            "timeout",
            str(int(seconds)),
            "sudo",
            "-u",
            FLIGHT_USER,
            "env",
            "PYTHONNOUSERSITE=1",
            f"AERIALSIM_SIM_PORT={PROXY_PORT}",
            f"PYTHONPATH={GOAL_API_DIR}",
            "/usr/bin/python3",
            "/tmp/grade_flight.py",
            "/tmp/flight.py",
        ]
    )
    return ["bash", "-c", f"{inner}; rc=$?; date +%s.%N > {GOAL_EXIT_PATH}; exit $rc"]


GRADES: dict[str, "asyncio.Future[dict]"] = {}


def landed_on_ground(state: dict, ground_z: float | None, tolerance: float = LANDING_TOLERANCE_M) -> bool:
    """A landing is the drone sitting still at ground level.

    The simulator's own landed flag is not enough on its own, and not required either.
    While the altitude hold is commanding the drone the simulator reports it as flying
    even once it is resting on the grass, so the flag stays False through a perfect
    touchdown. It flips only when the motors are released, and releasing them also
    stops the simulator holding the drone up, so it falls through the ground. Those two
    happen in the same tenth of a second, which is why no landing could satisfy a rule
    that wanted the flag and ground level together. Read the evidence instead: the
    drone is at ground level and it has stopped. Either the flag or a speed at or
    below the touchdown speed shows it has stopped.
    """
    if ground_z is None:
        return False
    if abs(state["z"] - ground_z) > tolerance:
        return False
    return bool(state.get("landed", False)) or state.get("speed", 1.0) <= TOUCHDOWN_SPEED_MPS


CARRIED_S = 1.0
"""How long the ground has to have been carrying the drone, at the end, for it to be down."""
RESTING_M = 0.05
"""A drone this close to ground level is resting on the grass. See touched_down."""


def set_down(stretch: list[dict], before: dict | None, ground_z: float) -> bool:
    """Whether a stretch of samples at ground level is the drone resting there, not
    hovering just over the grass. before is the last sample ahead of the stretch, None
    when the drone had not left the ground.

    Height alone cannot tell the two apart. A drone resting on a base pad sits 0.2 m above
    the grass, and a hover 0.25 m up is as low and as still. What a landing has and a hover
    has not is a touch: the simulator stamps a contact when the drone meets the ground or
    a pad. So the stretch has to hold one.

    The simulator does not always stamp a soft touchdown on bare grass: 6 of 378 saved
    landings have none, and each of those ended within 0.01 m of ground level. So a drone
    that comes within RESTING_M of the ground is down too, touch or no touch.
    """
    if not stretch:
        return False
    if before is None or any(abs(ground_z - r["z"]) <= RESTING_M for r in stretch):
        return True
    stamp = before.get("collision_t", 0.0)
    return any(r.get("collided") or r.get("collision_t", 0.0) > stamp for r in stretch)


STAYED_M = 0.03
"""How far a resting drone may be from where it was and still be the same drone at rest.
A drone on the ground holds its place to the last digit."""

MOVING_CALLS = frozenset(
    {"takeoff", "goto", "position", "velocity", "attitude", "rates", "hover", "path", "drop", "recharge", "land"}
)
"""The drone API calls that move the drone. See landed_by_call."""


def landed_by_call(calls: list[dict]) -> bool:
    """Drone API: whether land was the last call that moved the drone.

    The drone API keeps no motor record, so nothing shows whether a drone at ground level
    is resting or hovering. A program could land, lift 0.25 m and end there. What the
    proxy does log is every call. land brings the drone down until the ground stops it,
    so if nothing moved the drone after it, the drone is where land left it."""
    moves = [e["do"] for e in calls if e.get("kind") == "mark" and e.get("do") in MOVING_CALLS]
    return bool(moves) and moves[-1] == "land"


def touched_down(recording: list[dict], ground_z: float | None, tolerance: float = LANDING_TOLERANCE_M) -> bool:
    """Whether the recording ends with the drone set down: its last stretch at ground
    level passes set_down, and through the last CARRIED_S of it nothing held the drone up.

    A touch does not show the drone stayed down. One that touches the grass and then
    hovers 0.25 m over it has the stamp and the height, and a hover in this simulator is
    as still as a drone at rest: in the saved flights both hold z to the last digit. So
    the recording alone cannot tell them apart. What can is what held the drone up. On
    raw motors each sample says whether the ground was carrying it, worked out from the
    motor commands, and a sample that says no is not the drone at rest. The drone API has
    no such record. There the environment asks that land was the program's last move.
    """
    if ground_z is None or not recording:
        return False
    stretch = []
    before = None
    for row in reversed(recording):
        if ground_z - row["z"] > tolerance:
            before = row
            break
        stretch.append(row)
    if not set_down(stretch, before, ground_z):
        return False
    end = stretch[0].get("t")
    last = [r for r in stretch if end is None or r.get("t", end) >= end - CARRIED_S]
    return all(r.get("carried", True) for r in last)


def resting_z(recording: list[dict]) -> float | None:
    """Ground level under the drone: where it sat still after the reset drop hit the ground."""
    window = [r for r in recording if r.get("t", 0.0) <= SETTLE_WINDOW_S]
    impact = next(
        (
            i
            for i, (a, b) in enumerate(zip(window, window[1:]), start=1)
            if a.get("collision_t", 0.0) == 0.0 and b.get("collision_t", 0.0) > 0.0
        ),
        None,
    )
    after = window[impact:] if impact is not None else window
    settled = sorted(r["z"] for r in after if r.get("speed", 1.0) < SETTLE_SPEED_MPS)
    if settled:
        return settled[len(settled) // 2]
    return window[impact]["z"] if impact is not None else None


def takeoff_index(recording: list[dict]) -> int | None:
    """First sample a metre above the resting height, once the drone has hit the ground or sat still."""
    rest = resting_z(recording)
    if rest is None:
        return None
    anchored = False
    for i, r in enumerate(recording):
        anchored = anchored or r.get("collision_t", 0.0) > 0.0 or r.get("speed", 1.0) < SETTLE_SPEED_MPS
        if anchored and r["z"] < rest - TAKEOFF_CLEARANCE_M:
            return i
    return None


def reset_end_index(recording: list[dict]) -> int | None:
    """Where the reset drop is over: the first still sample after its impact, else the sample after it."""
    window = [r for r in recording if r.get("t", 0.0) <= SETTLE_WINDOW_S]
    impact = next(
        (
            i
            for i, (a, b) in enumerate(zip(window, window[1:]), start=1)
            if a.get("collision_t", 0.0) == 0.0 and b.get("collision_t", 0.0) > 0.0
        ),
        None,
    )
    if impact is None:
        return next((i for i, r in enumerate(window) if r.get("speed", 1.0) < SETTLE_SPEED_MPS), None)
    for i in range(impact, len(window)):
        if window[i].get("speed", 1.0) < SETTLE_SPEED_MPS:
            return i
    return min(impact + 1, len(recording) - 1)


def collided(recording: list[dict], crash_speed: float = CRASH_SPEED_MPS, landing_on: tuple[str, ...] = ()) -> bool:
    """A new collision once the reset drop is over, unless it is a gentle touchdown on the ground.

    landing_on names other objects a gentle touchdown is allowed on, such as a pad marker.

    The simulator drops the drone onto the ground at reset, so that impact and
    its bounces are expected. From the moment the drone first sits still after
    it, any new collision time stamp counts, except hitting the ground slower
    than crash speed, which is a landing. A drone that lifts off without ever
    sitting still may still bump the ground on the way up, so before takeoff
    only hits on something other than the ground count. The stamp shows up one
    sample after the impact, so impact speed is read from the sample before it.

    A ground touch while the drone has still not climbed TAKEOFF_SETTLE_M is read as the
    simulator's own takeoff drop, not a crash: the drone is still taking off and the drop
    is not something it chose. Once it has been that high, a ground touch is judged on
    speed as before, so a dive out of cruise still counts.
    """
    start = reset_end_index(recording)
    takeoff = takeoff_index(recording)
    if start is None:
        start = takeoff
    if start is None:
        return False
    rest = resting_z(recording)
    ground = next((r.get("hit", "") for r in recording[: start + 1] if r.get("hit")), "")
    last = max((r.get("collision_t", 0.0) for r in recording[: start + 1]), default=0.0)
    # Highest point reached so far, as altitude above the resting height.
    climbed = 0.0
    if rest is not None:
        climbed = max((rest - r["z"] for r in recording[: start + 1]), default=0.0)
    for i, (prev, r) in enumerate(zip(recording[start:], recording[start + 1 :]), start=start + 1):
        if rest is not None:
            climbed = max(climbed, rest - r["z"])
        stamp = r.get("collision_t", last)
        if stamp > last:
            on_ground = r.get("hit", "") == ground or r.get("hit", "") in landing_on
            before_takeoff = takeoff is None or i < takeoff
            taking_off = (
                EXCUSE_TAKEOFF_BOUNCE
                and rest is not None
                and climbed < TAKEOFF_SETTLE_M
                and prev.get("speed", 0.0) <= TAKEOFF_BOUNCE_SPEED_MPS
            )
            excused = on_ground and (before_takeoff or taking_off or prev.get("speed", 0.0) <= crash_speed)
            if not excused:
                return True
            last = stamp
    return False


def covers_flight(recording: list[dict], state: dict) -> bool:
    """The recording runs from before takeoff to where the drone ended, with no holes."""
    if takeoff_index(recording) is None:
        return False
    if any(b.get("t", 0.0) - a.get("t", 0.0) > MAX_SAMPLE_GAP_S for a, b in zip(recording, recording[1:])):
        return False
    end = recording[-1]
    return math.dist([end["x"], end["y"], end["z"]], [state["x"], state["y"], state["z"]]) <= END_MATCH_M


def path_length(recording: list[dict]) -> float:
    total = 0.0
    for a, b in zip(recording, recording[1:]):
        total += math.dist([a["x"], a["y"], a["z"]], [b["x"], b["y"], b["z"]])
    return round(total, 3)


def max_altitude(recording: list[dict], ground_z: float | None) -> float:
    if not recording:
        return -1.0
    base = ground_z if ground_z is not None else 0.0
    return round(max(base - r["z"] for r in recording), 3)


def parse_recording(raw: bytes | str) -> list[dict]:
    text = raw.decode() if isinstance(raw, bytes) else raw
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


class FlightData(vf.TaskData):
    kind: str
    target: list[float]
    strict_port: bool = True
    """Refuse to grade when the flight user can still reach the simulator port. Off only for docker practice runs."""


class FlightTask(vf.Task[FlightData, vf.State, vf.TaskConfig]):
    async def _wait_sim(self, runtime: vf.Runtime) -> None:
        result = await runtime.run(["python3", "-c", CHECK_SIM], {})
        if result.exit_code == 0:
            return
        await runtime.run(
            ["bash", "-c", START_SIM],
            {},
        )
        for _ in range(SIM_BOOT_TRIES):
            result = await runtime.run(["python3", "-c", CHECK_SIM], {})
            if result.exit_code == 0:
                return
            await asyncio.sleep(SIM_BOOT_WAIT_S)
        raise RuntimeError("simulator did not come up inside the sandbox")

    async def setup(self, runtime: vf.Runtime) -> None:
        """Start the simulator, wait until it answers, reset the drone."""
        await self._wait_sim(runtime)
        result = await runtime.run(["python3", "-c", RESET_SIM], {})
        if result.exit_code != 0:
            raise RuntimeError(f"could not reset the drone: {result.stderr}")

    def _grader_config(self, runtime: vf.Runtime):
        res = self.data.resources
        fields = {
            "image": self.data.image,
            "cpu": res.cpu,
            "memory": res.memory,
            "gpu": res.gpu,
            "disk": res.disk,
            "allow": [],
            "block": ["*"],
        }
        if runtime.type == "prime":
            return PrimeConfig(**fields, labels=[PRIME_LABEL])
        if runtime.type == "docker":
            return DockerConfig(**fields)
        raise RuntimeError("grading needs a docker or prime runtime")

    async def _read_state(self, runtime: vf.Runtime) -> dict | None:
        result = await runtime.run(["env", "PYTHONNOUSERSITE=1", "/usr/bin/python3", "-c", READ_STATE], {})
        if result.exit_code != 0:
            return None
        return json.loads(result.stdout.strip().splitlines()[-1])

    async def _grade(self, trace: vf.Trace, runtime: vf.Runtime) -> dict:
        pending = GRADES.get(trace.id)
        if pending is None:
            pending = asyncio.ensure_future(self._grade_once(runtime))
            GRADES[trace.id] = pending
            for old in [k for k, v in GRADES.items() if v.done()][:-GRADE_CACHE_KEEP]:
                GRADES.pop(old, None)
        return await asyncio.shield(pending)

    async def _fly_once(self, grader: vf.Runtime) -> tuple[dict | None, str, list[dict], dict]:
        """One graded flight: the final state, a note if it failed, the recording, and the
        facts the recording cannot show: when the program ended and what it called."""
        from aerialsim_flight import program_log
        from aerialsim_flight.rpc_proxy import CALL_LOG, FRAME_DIR, MISSION_CONFIG

        facts: dict = {"exit": None, "calls": []}
        result = await grader.run(["python3", "-c", RESET_SIM], {})
        if result.exit_code != 0:
            return None, f"reset failed: {result.stderr[-200:]}", [], facts
        # A config for this flight, so the proxy logs the program's calls. Without one it
        # logs nothing, and nothing would show whether land was the last move.
        await grader.run(
            [
                "bash",
                "-c",
                f"rm -rf {FRAME_DIR} {MISSION_CONFIG} {GOAL_EXIT_PATH}; : > {CALL_LOG}; chmod 600 {CALL_LOG}",
            ],
            {},
        )
        config = {
            "flight": time.time_ns(),
            "family": None,
            "frame_budget": GOAL_FRAME_BUDGET,
            "camera": [0.0, 0.0],
            "orders": None,
            "frames": True,
        }
        await grader.write(MISSION_CONFIG, json.dumps(config).encode())
        await grader.run(["bash", "-c", f"chmod 600 {MISSION_CONFIG}"], {})
        started = await grader.run(["bash", "-c", START_RECORDER], {})
        if started.exit_code != 0:
            return None, "flight recorder did not start", [], facts
        try:
            result = await asyncio.wait_for(grader.run(goal_flight_command(), {}), timeout=FLIGHT_TIMEOUT_S + 60.0)
        except asyncio.TimeoutError:
            await grader.run(["bash", "-c", STOP_RECORDER], {})
            return None, f"flight ran past {FLIGHT_TIMEOUT_S:.0f} seconds", [], facts
        await asyncio.sleep(3.0)
        await grader.run(["bash", "-c", STOP_RECORDER], {})
        try:
            recording = parse_recording(await grader.read(RECORDING_PATH, max_bytes=MAX_RECORDING_BYTES))
        except Exception as exc:  # noqa: BLE001
            return None, f"could not read the flight recording: {exc}", [], facts
        if not recording:
            log = await grader.run(["bash", "-c", "tail -c 300 /tmp/recorder.log 2>/dev/null"], {})
            return None, f"the flight recording is empty: {log.stdout.strip()[-300:]}", [], facts
        try:
            facts["exit"] = float((await grader.read(GOAL_EXIT_PATH, max_bytes=100)).decode().strip())
        except Exception:  # noqa: BLE001
            facts["exit"] = None
        try:
            facts["calls"] = program_log.parse_call_log(await grader.read(CALL_LOG, max_bytes=MAX_RECORDING_BYTES))
        except Exception:  # noqa: BLE001
            facts["calls"] = []
        if result.exit_code != 0:
            return None, f"flight failed: {result.stdout[-200:]}{result.stderr[-200:]}", recording, facts
        return await self._read_state(grader), "", recording, facts

    async def _grade_once(self, runtime: vf.Runtime) -> dict:
        grade: dict = {
            "state": None,
            "repeat_state": None,
            "note": "",
            "port_blocked": False,
            "ground_z": None,
            "recording": [],
            "repeat_recording": [],
            "facts": {"exit": None, "calls": []},
            "repeat_facts": {"exit": None, "calls": []},
        }
        # Ask first: a prime box reports a missing file as a sandbox error, not a missing
        # file, and a flight with no program is a zero, not a failed rollout.
        there = await runtime.run(["test", "-f", SUBMIT_PATH], {})
        try:
            program = await runtime.read(SUBMIT_PATH, max_bytes=MAX_PROGRAM_BYTES) if there.exit_code == 0 else None
        except FileNotFoundError:
            program = None
        if not program:
            grade["note"] = f"no program at {SUBMIT_PATH}"
            return grade
        async with provision_runtime(self._grader_config(runtime)) as grader:
            await self._wait_sim(grader)
            await grader.write("/tmp/flight.py", program)
            await grader.write("/tmp/grade_flight.py", GATE_SOURCE)
            await grader.write("/tmp/rpc_proxy.py", PROXY_SOURCE)
            await grader.write("/tmp/record_flight.py", GOAL_RECORDER.encode())
            await grader.run(["bash", "-c", f"mkdir -p {GOAL_API_DIR}/aerialsim_flight"], {})
            await grader.write(f"{GOAL_API_DIR}/aerialsim_flight/__init__.py", b"")
            await grader.write(
                f"{GOAL_API_DIR}/aerialsim_flight/drone.py", Path(__file__).with_name("drone.py").read_bytes()
            )
            await grader.run(["bash", "-c", f"chmod -R a+rX {GOAL_API_DIR}"], {})
            ground = await self._read_state(grader)
            if ground is None:
                grade["note"] = "could not read the drone's resting position"
                return grade
            grade["ground_z"] = ground["z"]
            started = await grader.run(["bash", "-c", START_PROXY], {})
            if started.exit_code != 0:
                grade["note"] = f"proxy did not start: {started.stdout[-200:]}"
                return grade
            grade["port_blocked"] = "PORT_BLOCKED" in started.stdout
            if self.data.strict_port and not grade["port_blocked"]:
                grade["note"] = "the simulator port is not isolated from the flight user, not graded"
                return grade
            await grader.set_network(vf.NetworkPolicyConfig(allow=[]))
            grade["state"], grade["note"], grade["recording"], grade["facts"] = await self._fly_once(grader)
            if grade["state"] is None:
                return grade
            grade["repeat_state"], _, grade["repeat_recording"], grade["repeat_facts"] = await self._fly_once(grader)
        return grade

    def _mission_ok(self, state: dict, ground_z: float | None = None) -> bool:
        """Did the flight end where the mission asked?

        Heights are measured above the ground, because that is what the missions ask for:
        "hover 10 meters above the ground". Measured from the simulator origin instead,
        which on the City Park map sits 1.78 m above the grass, a drone hovering correctly
        at 10 m reads as 8.22 m and misses the hover tolerance of 1.5 m every time, while
        the reach tolerance of 2.0 m lets the same error through.
        """
        tx, ty, tz = self.data.target
        xy_miss = math.dist([state["x"], state["y"]], [tx, ty])
        height = (ground_z - state["z"]) if ground_z is not None else -state["z"]
        if self.data.kind == "hover":
            return xy_miss <= GOAL_RADIUS_M and abs(height - tz) <= 1.5 and state["speed"] <= 1.0
        if self.data.kind == "reach":
            return xy_miss <= 2.5 and abs(height - tz) <= 2.0 and state["speed"] <= 1.0
        return xy_miss <= 2.5 and landed_on_ground(state, ground_z) and state["speed"] <= TOUCHDOWN_SPEED_MPS

    def _flight_ok(
        self, state: dict | None, recording: list[dict], ground_z: float | None, facts: dict | None = None
    ) -> bool:
        """The mission is met at the end and nothing was hit on the way.

        facts is what a recording cannot show: when the program ended, and the calls it
        made. A graded flight always has them, and one whose ending time could not be
        read fails. Without them only the recording is judged, which is how the tests of
        the recording rules call this.
        """
        if state is None or not recording or not covers_flight(recording, state):
            return False
        if facts is not None and facts.get("exit") is None:
            return False
        ground = resting_z(recording)
        if ground is None:
            ground = ground_z
        if not self._mission_ok(state, ground) or collided(recording):
            return False
        if self.data.kind == "land":
            return self._set_down(state, recording, ground, facts)
        return self._held(recording, ground, None if facts is None else facts["exit"])

    def _set_down(self, state: dict, recording: list[dict], ground_z: float | None, facts: dict | None) -> bool:
        """A landing is the drone set down, not a drone low and still. At ground level a
        hover and a drone at rest look the same in a recording, and 0.25 m up is inside
        the height the landing rule allows. So the drone has to have touched the ground,
        land has to be the last call that moved it, and it has to be where the recording
        left it when the final state is read.

        It also has to stay where the program left it. The recorder runs three seconds
        past the program's end, and a command sent before land can still be flying the
        drone then. A drone that lifted in those seconds and came back down ended on the
        ground with land as its last call, and passed. So every sample after the program
        ended has to be within STAYED_M of the last one before it."""
        if not touched_down(recording, ground_z):
            return False
        last = recording[-1]
        if math.dist((state["x"], state["y"], state["z"]), (last["x"], last["y"], last["z"])) > STAYED_M:
            return False
        if facts is None:
            return True
        flown = [r for r in recording if r.get("wall", math.inf) <= facts["exit"]]
        if not flown:
            return False
        at_exit = (flown[-1]["x"], flown[-1]["y"], flown[-1]["z"])
        if any(math.dist((r["x"], r["y"], r["z"]), at_exit) > STAYED_M for r in recording[len(flown) :] + [state]):
            return False
        return landed_by_call(facts.get("calls") or [])

    def _held(self, recording: list[dict], ground_z: float | None, exit_wall: float | None = None) -> bool:
        """A hover or a reach held its place for the last GOAL_HOLD_S before the program
        ended: every sample in that stretch meets the rule the final state is held to.

        The recorder runs on for three seconds after the program ends, and in those
        seconds the simulator holds the drone where it was left. Read to the end of the
        recording, a program that arrived and ended at once passed on a hold it never
        flew. With exit_wall given, only the samples up to it count."""
        if exit_wall is not None:
            recording = [r for r in recording if r.get("wall", math.inf) <= exit_wall]
        if not recording:
            return False
        end = recording[-1]["t"]
        # From the last sample at or before the start of the stretch, so the whole stretch
        # is covered. Taking only the samples inside it passed a flight that was out of
        # place when the stretch began and arrived half a second into it.
        before = [r for r in recording if r["t"] <= end - GOAL_HOLD_S]
        if not before:
            return False
        last = [r for r in recording if r["t"] >= before[-1]["t"]]
        return all(
            self._mission_ok(
                {"x": r["x"], "y": r["y"], "z": r["z"], "speed": r.get("speed", 0.0), "landed": False}, ground_z
            )
            for r in last
        )

    @vf.reward(weight=1.0)
    async def mission_complete(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        grade = await self._grade(trace, runtime)
        flights = [
            (grade["state"], grade["recording"], grade["facts"]),
            (grade["repeat_state"], grade["repeat_recording"], grade["repeat_facts"]),
        ]
        return 1.0 if all(self._flight_ok(s, r, grade["ground_z"], f) for s, r, f in flights) else 0.0

    @vf.metric
    async def success(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        grade = await self._grade(trace, runtime)
        return float(self._flight_ok(grade["state"], grade["recording"], grade["ground_z"], grade["facts"]))

    @vf.metric
    async def distance_to_target(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        grade = await self._grade(trace, runtime)
        if grade["state"] is None:
            return -1.0
        tx, ty, _ = self.data.target
        return math.dist([grade["state"]["x"], grade["state"]["y"]], [tx, ty])

    @vf.metric
    async def final_speed(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        grade = await self._grade(trace, runtime)
        if grade["state"] is None:
            return -1.0
        return grade["state"]["speed"]

    @vf.metric
    async def collision(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Whether the drone hit anything in either graded flight."""
        grade = await self._grade(trace, runtime)
        if not grade["recording"]:
            return -1.0
        return float(collided(grade["recording"]) or collided(grade["repeat_recording"]))

    @vf.metric
    async def path_length_m(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        grade = await self._grade(trace, runtime)
        return path_length(grade["recording"]) if grade["recording"] else -1.0

    @vf.metric
    async def max_altitude_m(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Highest point above the resting position during the first graded flight."""
        grade = await self._grade(trace, runtime)
        rest = resting_z(grade["recording"])
        return max_altitude(grade["recording"], rest if rest is not None else grade["ground_z"])

    def _ground_used(self, grade: dict) -> float | None:
        """The ground level the rules measure heights from, as _flight_ok picks it."""
        ground = resting_z(grade["recording"])
        return grade["ground_z"] if ground is None else ground

    @vf.metric
    async def ground_level_m(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """The ground the rules measured heights from, in simulator z."""
        grade = await self._grade(trace, runtime)
        ground = self._ground_used(grade)
        return -99.0 if ground is None else ground

    @vf.metric
    async def final_altitude_m(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """How high the drone ended above that ground."""
        grade = await self._grade(trace, runtime)
        ground = self._ground_used(grade)
        if grade["state"] is None or ground is None:
            return -99.0
        return ground - grade["state"]["z"]

    @vf.metric
    async def recording_covers_flight(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Whether the recording runs from before takeoff to where the drone ended.

        Reported on its own because a mission that reads as failed can fail here instead
        of on the flight, and the three rules were indistinguishable from the outside.
        """
        grade = await self._grade(trace, runtime)
        if grade["state"] is None or not grade["recording"]:
            return -1.0
        return float(covers_flight(grade["recording"], grade["state"]))

    @vf.metric
    async def end_of_flight_rule_met(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """The mission's own end condition, with coverage and collisions set aside."""
        grade = await self._grade(trace, runtime)
        if grade["state"] is None:
            return -1.0
        return float(self._mission_ok(grade["state"], self._ground_used(grade)))

    @vf.metric
    async def sim_port_blocked(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Whether the platform let us block the flight user from the simulator port."""
        grade = await self._grade(trace, runtime)
        return float(grade.get("port_blocked", False))

    @vf.metric
    async def repeat_spread_m(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """How far apart the same program ends when flown twice."""
        grade = await self._grade(trace, runtime)
        if grade["state"] is None or grade["repeat_state"] is None:
            return -1.0
        return math.dist(
            [grade["state"]["x"], grade["state"]["y"], grade["state"]["z"]],
            [grade["repeat_state"]["x"], grade["repeat_state"]["y"], grade["repeat_state"]["z"]],
        )

    @vf.metric
    async def repeat_agrees(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Whether both flights of the same program score the same."""
        grade = await self._grade(trace, runtime)
        if grade["state"] is None or grade["repeat_state"] is None:
            return -1.0
        return float(
            self._flight_ok(grade["state"], grade["recording"], grade["ground_z"], grade["facts"])
            == self._flight_ok(
                grade["repeat_state"], grade["repeat_recording"], grade["ground_z"], grade["repeat_facts"]
            )
        )


class FlightConfig(vf.TasksetConfig):
    image: str | None = None
    """Override the sandbox image for every mission."""
    strict_port: bool = True
    """Set false only for docker practice runs, where the port block cannot be installed."""
    variants: int = Field(default=0, ge=0, le=3000)
    """0 flies the three fixed goals. A number above 0 flies that many goals with a target
    drawn for each, the three kinds in turn, from start_seed on."""
    start_seed: int = Field(default=0, ge=0)
    kind: Literal["all", "hover", "reach", "land"] = "all"
    """One kind of goal only, so a run can be of one catalog mission."""
    gpu: str = PRIME_GPU
    """The card a mission wants: a model name for prime sandboxes, a count for docker.

    A prime sandbox must be given a model name and refuses a bare count. A docker
    runtime already has whatever card the box has, and refuses a model name the box does
    not carry: on an A100 box every rollout died with "Requested 'RTX_PRO_6000', but
    Docker exposed: NVIDIA A100-SXM4-80GB". Set a count like "1" for docker."""


class FlightTaskset(vf.Taskset[FlightTask, FlightConfig]):
    def load(self) -> Iterator[FlightTask]:
        only = None if self.config.kind == "all" else self.config.kind
        if self.config.variants:
            missions = varied_missions(self.config.start_seed, self.config.variants, only)
        else:
            missions = [m for m in MISSIONS if only in (None, m["kind"])]
        for idx, mission in enumerate(missions):
            yield FlightTask(
                FlightData(
                    idx=idx,
                    name=mission["name"],
                    prompt=PROMPT.format(text=mission["text"]),
                    image=self.config.image or IMAGE,
                    network=vf.NetworkPolicyConfig(allow=[]),
                    kind=mission["kind"],
                    target=mission["target"],
                    strict_port=self.config.strict_port,
                    timeout=vf.TaskTimeout(setup=900, agent=1800, scoring=600),
                    resources=vf.TaskResources(cpu=8, memory=16, gpu=self.config.gpu, disk=40),
                ),
                vf.TaskConfig(),
            )


__all__ = ["FlightTaskset"]
