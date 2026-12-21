"""Drone control API over Cosys-AirSim.

Positions are NED: x north, y east, z down.

The simulator origin is not the ground. In the City Park world the grass under the launch
point sits about 1.8 m below z = 0, so z = -8 is nearly 10 m in the air. Heights in a
mission mean height above the ground, so `takeoff` and `state` work in those terms and
`ground_level` says where the ground is. Positions passed to `goto` and `path` stay in
plain simulator coordinates.

Angles are degrees at this layer. Positive pitch moves forward.
Each call maps to one RPC and blocks until the maneuver finishes.
"""

from __future__ import annotations

import math
import time
from typing import Optional

DEFAULT_SPEED = 3.0
HOVER_THROTTLE = 0.594
LAND_STEP_SECONDS = 1.0
LAND_STEP_M = 1.0
LAND_STABLE_M = 0.05
LAND_MAX_STEPS = 60
LAND_NEAR_GROUND_M = 0.4
"""Within this of the ground, a step that moves nothing means the ground stopped the drone."""
LAND_STALLS_ALLOWED = 4
"""Higher up, that many steps in a row moving nothing before giving up. One second of an
altitude hold does not always cover a metre, and treating the first short step as a
landing stopped a descent 2.09 m up while the program reported "Landing completed"."""
GROUND_CONFIRM_S = 1.5
GROUND_AGREE_M = 0.25
GROUND_TRIES = 8
TOUCHDOWN_S = 2.0
"""How long drop and recharge sit on the ground with the motors running, as the visual
missions do, so the touchdown is long enough to read."""
COAST_S = 0.45
COAST_M = 0.3
"""A fast move returns with the drone still at speed, and the drone then coasts about this
many seconds of travel plus this many metres. The fast leg of a move stops that far short."""
FINE_SPEED = 1.0
FINE_LOOKAHEAD_M = 0.5
FINE_MOVE_S = 15.0
"""The slow last leg of a move. The simulator's default lookahead treats a move of a metre
or so as already done, so the last leg sets a small one, and it carries a time limit so a
target the drone cannot quite reach does not hang the program."""
STILL_SPEED = 0.3
STILL_WAIT_S = 5.0
"""The drone counts as stopped below this speed, and a wait for that gives up after this long."""
MARK = "aerialsimMark"
CAMERAS = ("0",)
"""The cameras the drone has. Kept equal to the proxy's list."""
NO_PROXY = "aerialsim_no_proxy"
"""Set on a client once the far end has said it does not know the mark call."""


def _mark(client, do: str, **args):
    """Tell the filtered proxy what the drone is about to do, and return its answer.

    The proxy logs it with where the drone is, read on its own connection, and the long
    missions are graded from that log. Every public method that acts sends exactly one.
    A client with no RPC connection of its own, as in tests, has nothing to send it through.
    """
    call = getattr(getattr(client, "client", None), "call", None)
    if not callable(call) or getattr(client, NO_PROXY, False) is True:
        return None
    try:
        return call(MARK, do, args)
    except Exception as exc:  # noqa: BLE001
        # Turn by turn flights talk to the simulator itself, which has no such call and
        # says so. Nothing grades those flights from marks, so the mark is dropped and not
        # sent again. Any other failure is real and is raised.
        if MARK in str(exc) and "could not find function" in str(exc):
            setattr(client, NO_PROXY, True)
            return None
        raise


def connect(host: str = "127.0.0.1", port: int = 41451) -> "Drone":
    """Connect to a running simulator and return a ready drone."""
    import cosysairsim as airsim

    client = airsim.MultirotorClient(ip=host, port=port)
    return Drone(client)


class Drone:
    """One drone in the simulator."""

    def __init__(self, client):
        self._client = client
        self._client.confirmConnection()
        self._client.enableApiControl(True)
        self._client.armDisarm(True)
        self.trace: list[dict] = []
        # Measured now, while the drone is still on the ground. Measuring it lazily on
        # first use would record wherever the drone happened to be: a program whose first
        # state() call comes after takeoff would have taken the air as ground level.
        self._ground: Optional[float] = None
        self._ground = self._measure_ground()

    def reset(self):
        """Back to the start pose, on the ground, armed."""
        self._client.reset()
        self._client.enableApiControl(True)
        self._client.armDisarm(True)
        self.trace.clear()
        self._ground = self._measure_ground()
        self._record("reset")

    def ground_level(self) -> float:
        """Where the ground under the launch point is, in simulator z."""
        if self._ground is None:
            self._ground = self._measure_ground()
        return self._ground

    def _measure_ground(self) -> float:
        """Read the resting height twice and require the readings to agree.

        The reset drop can leave the drone inside the ground for about a second before
        the simulator ejects it back to the surface. A single read taken in that window
        is metres out, and every height in the flight is measured from this number.
        """
        previous = None
        for _ in range(GROUND_TRIES):
            z = self._z()
            if previous is not None and abs(z - previous) <= GROUND_AGREE_M:
                return z
            previous = z
            time.sleep(GROUND_CONFIRM_S)
        return previous if previous is not None else 0.0

    def state(self) -> dict:
        """Position, velocity, attitude in degrees, landed flag, height above ground.

        `altitude` is the one to check a mission height against. `z` is the simulator's
        own coordinate and the ground is not at zero, so `z` and `altitude` differ by
        about 1.8 m in this world.
        """
        import cosysairsim as airsim
        from cosysairsim.utils import quaternion_to_euler_angles

        ground = self.ground_level()
        s = self._client.getMultirotorState()
        k = s.kinematics_estimated
        roll, pitch, yaw = quaternion_to_euler_angles(k.orientation)
        return {
            "x": k.position.x_val,
            "y": k.position.y_val,
            "z": k.position.z_val,
            "altitude": ground - k.position.z_val,
            "ground_z": ground,
            "vx": k.linear_velocity.x_val,
            "vy": k.linear_velocity.y_val,
            "vz": k.linear_velocity.z_val,
            "roll": math.degrees(roll),
            "pitch": math.degrees(pitch),
            "yaw": math.degrees(yaw),
            "landed": s.landed_state == airsim.LandedState.Landed,
        }

    def camera(self, camera_id: str = "0") -> Optional[bytes]:
        """One PNG frame at the camera's current angle, or None if capture fails or the
        mission's frame budget is spent. It counts as a look."""
        _mark(self._client, "look")
        return self._capture(camera_id)

    def _capture(self, camera_id: str) -> Optional[bytes]:
        import cosysairsim as airsim

        req = airsim.ImageRequest(camera_id, airsim.ImageType.Scene, False, True)
        try:
            responses = self._client.simGetImages([req])
        except Exception:
            # The proxy refuses a capture past the frame budget.
            return None
        if not responses:
            return None
        data = getattr(responses[0], "image_data_uint8", None)
        return bytes(data) if data else None

    def takeoff(self, height: float = 3.0):
        """Take off, then climb to the asked height in meters above the ground.

        The height is above the ground, not below the simulator origin. Those differ by
        about 1.8 m in this world, so measuring from the origin puts the drone at 11.8 for
        a mission that wanted 10.
        """
        ground = self.ground_level()
        _mark(self._client, "takeoff", height=height)
        self._client.takeoffAsync().join()
        self._client.moveToZAsync(ground - abs(height), 2.0).join()
        self._record("takeoff", height=height)

    def goto(self, x: float, y: float, z: float, speed: float = DEFAULT_SPEED):
        """Fly to a position and stop there. The call returns once the drone is still."""
        _mark(self._client, "goto", x=x, y=y, z=z, speed=speed)
        self._fly_to(x, y, z, speed)
        self._record("goto", x=x, y=y, z=z, speed=speed)

    def position(self, x: float, y: float, z: float, yaw: float):
        """Fly to a position, face the given yaw in degrees, and stop there."""
        import cosysairsim as airsim

        _mark(self._client, "position")
        self._fly_to(x, y, z, DEFAULT_SPEED, yaw_mode=airsim.YawMode(False, yaw))
        self._record("position", x=x, y=y, z=z, yaw=yaw)

    def velocity(
        self,
        vx: float,
        vy: float,
        vz: float,
        seconds: float,
        yaw: Optional[float] = None,
        yaw_rate: Optional[float] = None,
    ):
        """Fly at a velocity for a duration. Default holds heading."""
        import cosysairsim as airsim

        if yaw is not None:
            yaw_mode = airsim.YawMode(False, yaw)
        elif yaw_rate is not None:
            yaw_mode = airsim.YawMode(True, yaw_rate)
        else:
            yaw_mode = airsim.YawMode(True, 0.0)
        _mark(self._client, "velocity")
        self._client.moveByVelocityAsync(
            vx,
            vy,
            vz,
            seconds,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=yaw_mode,
        ).join()
        self._record("velocity", vx=vx, vy=vy, vz=vz, seconds=seconds)

    def attitude(
        self,
        roll: float,
        pitch: float,
        yaw: float,
        throttle: float = HOVER_THROTTLE,
        seconds: float = 1.0,
    ):
        """Hold a body attitude in degrees. Throttle 0 to 1, default near hover."""
        _mark(self._client, "attitude")
        self._client.moveByRollPitchYawThrottleAsync(
            math.radians(roll),
            math.radians(pitch),
            math.radians(yaw),
            throttle,
            seconds,
        ).join()
        self._record("attitude", roll=roll, pitch=pitch, yaw=yaw, throttle=throttle, seconds=seconds)

    def rates(
        self,
        roll_rate: float,
        pitch_rate: float,
        yaw_rate: float,
        throttle: float = HOVER_THROTTLE,
        seconds: float = 1.0,
    ):
        """Turn each axis at its own rate in degrees per second."""
        _mark(self._client, "rates")
        self._client.moveByAngleRatesThrottleAsync(
            math.radians(roll_rate),
            math.radians(pitch_rate),
            math.radians(yaw_rate),
            throttle,
            seconds,
        ).join()
        self._record(
            "rates", roll_rate=roll_rate, pitch_rate=pitch_rate, yaw_rate=yaw_rate, throttle=throttle, seconds=seconds
        )

    def hover(self):
        """Stop and hold the current position."""
        _mark(self._client, "hover")
        self._client.hoverAsync().join()
        self._record("hover")

    def land(self):
        """Stop, then descend to the ground and stay there.

        The drone is brought to a stop first. A descent begun while it still carried
        speed from a move touched down 3 to 4 m further on, off the pad.

        The descent is on height targets and never aims below the ground. A plain
        downward velocity with only "the drone stopped moving" to end it had no floor at
        all, so a descent that never registered contact kept asking for more and ended
        metres under the park.

        The motors stay on. Releasing them stops the simulator holding the drone up and
        it falls through the ground, which reads as a crash on a flight that landed.
        """
        _mark(self._client, "land")
        self._stop()
        self._descend()
        self._record("land")

    def drop(self):
        """Delivery: land here to drop the parcel, sit a moment, and stay ready to fly on."""
        _mark(self._client, "drop")
        self._stop()
        self._descend()
        time.sleep(TOUCHDOWN_S)
        self._record("drop")

    def recharge(self):
        """Two-trip: land here and swap the battery. It counts only on the base pad."""
        _mark(self._client, "recharge")
        self._stop()
        self._descend()
        time.sleep(TOUCHDOWN_S)
        self._record("recharge")

    def report(self, **findings):
        """File the mission's report, for example report(defects={"B": "urgent"}),
        report(target={"x": 12.0, "y": -3.5}) or report(skipped=["A"]). The drone stays
        where it is. A report that does not match the mission's form is not counted."""
        _mark(self._client, "report", **findings)
        self._record("report", **findings)

    def messages(self) -> list:
        """Any messages that have arrived for the drone, such as new orders. They are
        kept, so every later call returns them again."""
        got = _mark(self._client, "messages")
        return list(got or [])

    def look(self, pitch: float, yaw: float = 0.0, camera_id: str = "0") -> Optional[bytes]:
        """Point the camera, in degrees, and take one frame. Negative pitch looks down.
        Frames count against the mission's frame budget. This returns None past the
        budget, when the capture fails, or when the camera is off for the flight."""
        _mark(self._client, "look", pitch=pitch, yaw=yaw)
        self._point(pitch, yaw, camera_id)
        return self._capture(camera_id)

    def pixels(self, pitch: Optional[float] = None, yaw: float = 0.0, camera_id: str = "0") -> Optional[dict]:
        """One frame as pixels a program can read, where look and camera return a PNG.

        Given a pitch it points the camera first, as look does. It returns a dict with
        `width`, `height` and `rgb`: three bytes a pixel, red then green then blue, row by
        row from the top left. So the pixel in column c of row r starts at
        rgb[3 * (r * width + c)]. It counts as a look and takes one frame of the budget.
        None past the budget, when the capture fails, or when the camera is off."""
        import cosysairsim as airsim

        if pitch is None:
            _mark(self._client, "look")
        else:
            _mark(self._client, "look", pitch=pitch, yaw=yaw)
            self._point(pitch, yaw, camera_id)
        # A PNG first, which the flight report shows, then the pixels for the program.
        requests = [
            airsim.ImageRequest(camera_id, airsim.ImageType.Scene, False, True),
            airsim.ImageRequest(camera_id, airsim.ImageType.Scene, False, False),
        ]
        try:
            responses = self._client.simGetImages(requests)
        except Exception:
            # The proxy refuses a capture past the frame budget, or with the camera off.
            return None
        if not responses or len(responses) < 2:
            return None
        r = responses[1]
        data = getattr(r, "image_data_uint8", None)
        if not data or r.width * r.height * 3 != len(data):
            return None
        return {"width": r.width, "height": r.height, "rgb": bytes(data)}

    def _fly_to(self, x: float, y: float, z: float, speed: float, **how):
        """A fast leg that ends short of the target, a slow leg onto it, then a stop.

        One fast move alone returns with the drone at about the asked speed. It then
        swings wide at a corner, and a landing begun at once comes down metres away.
        """
        speed = abs(speed)
        near = self._short_of(x, y, z, COAST_S * speed + COAST_M)
        if near is not None and speed > FINE_SPEED:
            self._client.moveToPositionAsync(near[0], near[1], near[2], speed, **how).join()
        self._client.moveToPositionAsync(
            x,
            y,
            z,
            min(speed, FINE_SPEED),
            timeout_sec=FINE_MOVE_S,
            lookahead=FINE_LOOKAHEAD_M,
            adaptive_lookahead=0,
            **how,
        ).join()
        self._stop()

    def _short_of(self, x: float, y: float, z: float, back: float) -> Optional[tuple]:
        """The point `back` metres before the target on the way there, or None when the
        whole move is about that short."""
        p = self._client.getMultirotorState().kinematics_estimated.position
        dx, dy, dz = x - p.x_val, y - p.y_val, z - p.z_val
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= back + 0.5:
            return None
        f = (dist - back) / dist
        return (p.x_val + f * dx, p.y_val + f * dy, p.z_val + f * dz)

    def _stop(self):
        """Wait for the drone to stop moving, then hold it where it is. The wait comes
        first: a hold asked for while the drone is still moving lets it coast on."""
        end = time.time() + STILL_WAIT_S
        while time.time() < end:
            v = self._client.getMultirotorState().kinematics_estimated.linear_velocity
            if math.sqrt(v.x_val**2 + v.y_val**2 + v.z_val**2) < STILL_SPEED:
                break
            time.sleep(0.1)
        self._client.hoverAsync().join()

    def _descend(self):
        ground = self.ground_level()
        prev_z = self._z()
        stalls = 0
        for _ in range(LAND_MAX_STEPS):
            if prev_z >= ground - LAND_STABLE_M:
                break
            target = min(prev_z + LAND_STEP_M, ground)
            # A fixed duration, not a position move. moveToZAsync has no timeout by
            # default, so a step that cannot quite reach its target never returns: the
            # first version of this loop hung a mission for nine minutes.
            self._client.moveByVelocityZAsync(0.0, 0.0, target, LAND_STEP_SECONDS).join()
            z = self._z()
            if abs(z - prev_z) < LAND_STABLE_M:
                # Nothing moved. Near the ground that is the ground holding the drone up,
                # which is the landing. Metres above it, it only means one second of an
                # altitude hold did not cover the step, so keep asking. Giving up on the
                # first short step left a descent 2.09 m up with the program reporting
                # "Landing completed", and the flight was then judged a hold.
                stalls += 1
                if z >= ground - LAND_NEAR_GROUND_M or stalls >= LAND_STALLS_ALLOWED:
                    break
            else:
                stalls = 0
            prev_z = z

    def path(self, waypoints: list[tuple], speed: float = DEFAULT_SPEED):
        """Fly through a list of x, y, z waypoints in one command, and stop at the last.
        The drone does not stop at the waypoints in between."""
        import cosysairsim as airsim

        points = [airsim.Vector3r(x, y, z) for x, y, z in waypoints]
        _mark(self._client, "path", waypoints=[list(w) for w in waypoints], speed=speed)
        self._client.moveOnPathAsync(points, speed).join()
        self._stop()
        self._record("path", waypoints=list(waypoints), speed=speed)

    def camera_control(self, pitch: float, yaw: float = 0.0, camera_id: str = "0"):
        """Point the camera in degrees. Negative pitch looks down."""
        _mark(self._client, "camera", pitch=pitch, yaw=yaw)
        self._point(pitch, yaw, camera_id)
        self._record("camera_control", pitch=pitch, yaw=yaw)

    def _point(self, pitch: float, yaw: float, camera_id: str):
        import cosysairsim as airsim
        from cosysairsim.utils import euler_to_quaternion

        pose = airsim.Pose(
            airsim.Vector3r(0.0, 0.0, 0.0),
            euler_to_quaternion(0.0, math.radians(pitch), math.radians(yaw)),
        )
        # The simulator crashes when asked to point a camera it does not have.
        if camera_id in CAMERAS:
            self._client.simSetCameraPose(camera_id, pose)

    def result(self) -> dict:
        """Command trace plus final state."""
        return {"commands": list(self.trace), "final_state": self.state()}

    def _z(self) -> float:
        k = self._client.getMultirotorState().kinematics_estimated
        return k.position.z_val

    def _record(self, command: str, **args):
        self.trace.append({"command": command, "args": args})
