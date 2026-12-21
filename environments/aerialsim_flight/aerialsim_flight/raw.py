"""Sensors and motors only: the low-level drone API.

There is no takeoff, no goto, no hover, no land and no position here. The drone can only
be flown by reading its sensors and setting each motor, so a program that flies it has
written its own controller.

Units are the simulator's own: metres, seconds, radians and radians per second. Frames
are NED: x north, y east, z down. Sensor readings in the body frame use x forward,
y right, z down.

Measured on the City Park build on 2026-10-29:

- The drone hovers at about 0.594 on all four motors.
- A motor command takes 10 to 35 ms to show in the rotor speeds.
- 50 commands a second flew cleanly. At 100 a second reads sometimes stalled for 90 ms.
- Each motor command holds for its `seconds`. If that runs out and no new command arrives
  within 60 ms, the flight firmware takes over and hovers the drone. A flight that leans
  on that is not flown by the program, and the flight report counts each time.
- A camera frame stops the program until it is back. It took about 170 ms here. On a slow
  machine it takes longer: 0.6 to 1.0 seconds on a Prime H100 sandbox on 2026-12-18. A
  motor command with a long hold, sent just before the look, keeps the motors the
  program's through it. A hold is at most 1.0 second.

Measured on 2026-11-09:

- The barometer height can be off by up to 0.6 m. GPS altitude was within 0.01 m.
- The IMU gives a new reading on every read. The barometer and GPS update about 50
  times a second, so reading them faster returns the same value again.
- The GPS `fix` can read 0 while the position is right and `valid` is true, so do not
  wait for a fix of 3.

Reads return at once. `motors` returns at once too: it sets the motors and does not wait.

The long missions add the calls their rules name: look, report, messages, drop and
recharge. None of them flies the drone. Each one tells the filtered proxy what the
program is doing, and the proxy notes where the drone is, so the mission can be graded.
"""

from __future__ import annotations

import math
from typing import Optional

HOVER_PWM = 0.594
"""Motor value that holds the drone level in the air, measured, not exact."""
MOTOR_MIN_SECONDS = 0.02
MOTOR_MAX_SECONDS = 1.0
FIRMWARE_TAKEOVER_S = 0.06
"""Once a command's hold runs out, the flight firmware hovers the drone after this long."""
MARK = "aerialsimMark"
"""Answered by the filtered proxy, never by the simulator. Kept equal to drone.MARK."""
CAMERAS = ("0",)
"""The cameras the drone has. Kept equal to the proxy's list."""


def _mark(client, do: str, **args):
    """Tell the filtered proxy what the program is doing, and return its answer. A client
    with no RPC connection of its own, as in tests, has nothing to send it through."""
    call = getattr(getattr(client, "client", None), "call", None)
    return call(MARK, do, args) if callable(call) else None


def connect(host: str = "127.0.0.1", port: int = 41451) -> "RawDrone":
    """Connect to a running simulator and return an armed drone.

    Safe on a drone that is already flying: API control is only turned on if it is off.
    """
    import cosysairsim as airsim

    client = airsim.MultirotorClient(ip=host, port=port)
    return RawDrone(client)


def _seconds(stamp) -> float:
    return int(stamp) / 1e9


def _xyz(v) -> tuple[float, float, float]:
    return (v.x_val, v.y_val, v.z_val)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _pixels(r) -> Optional[dict]:
    data = getattr(r, "image_data_uint8", None)
    if not data or r.width * r.height * 3 != len(data):
        return None
    return {"width": r.width, "height": r.height, "rgb": bytes(data)}


class RawDrone:
    """One drone, flown through its sensors and its four motors."""

    def __init__(self, client):
        self._client = client
        self._client.confirmConnection()
        # Turning API control on drops a hovering drone in near free fall, even when it
        # is already on: measured on 2026-11-09. So only turn it on when it is off.
        if not self._client.isApiControlEnabled():
            self._client.enableApiControl(True)
        self._client.armDisarm(True)

    def imu(self) -> dict:
        """Attitude, turn rates and acceleration from the inertial sensor.

        `roll`, `pitch` and `yaw` are radians. Positive roll is right side down, positive
        pitch is nose up. `gyro` is the turn rate about the body x, y and z axes in
        radians per second. `accel` is what an accelerometer reads in the body frame, in
        metres per second squared, so a drone sitting still reads about (0, 0, -9.81).
        `time` is the sensor clock in seconds.
        """
        from cosysairsim.utils import quaternion_to_euler_angles

        data = self._client.getImuData()
        roll, pitch, yaw = quaternion_to_euler_angles(data.orientation)
        q = data.orientation
        return {
            "time": _seconds(data.time_stamp),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "quaternion": (q.w_val, q.x_val, q.y_val, q.z_val),
            "gyro": _xyz(data.angular_velocity),
            "accel": _xyz(data.linear_acceleration),
        }

    def barometer(self) -> dict:
        """Height above sea level in metres from air pressure, and the pressure in pascals.

        This is not height above the ground. Read it once on the ground and subtract.
        """
        data = self._client.getBarometerData()
        return {"time": _seconds(data.time_stamp), "altitude": data.altitude, "pressure": data.pressure}

    def magnetometer(self) -> dict:
        """The magnetic field in the body frame, in gauss. Useful for heading."""
        data = self._client.getMagnetometerData()
        return {"time": _seconds(data.time_stamp), "field": _xyz(data.magnetic_field_body)}

    def gps(self) -> dict:
        """Latitude and longitude in degrees, altitude in metres, velocity north, east, down.

        GPS position lags the drone by a fraction of a second. One degree of latitude is
        about 111 km. `fix` can read 0 while the position is right, so trust `valid`.
        """
        data = self._client.getGpsData()
        g = data.gnss
        return {
            "time": _seconds(data.time_stamp),
            "latitude": g.geo_point.latitude,
            "longitude": g.geo_point.longitude,
            "altitude": g.geo_point.altitude,
            "velocity": _xyz(g.velocity),
            "fix": int(g.fix_type),
            "valid": bool(data.is_valid),
        }

    def rotors(self) -> list[dict]:
        """Speed and thrust of each rotor, in the simulator's own rotor order."""
        data = self._client.getRotorStates()
        return [{"speed": rotor.get("speed"), "thrust": rotor.get("thrust")} for rotor in data.rotors]

    def motors(
        self,
        front_right: float,
        rear_left: float,
        front_left: float,
        rear_right: float,
        seconds: float = 0.1,
    ) -> None:
        """Set the four motors, each 0 to 1, and hold them for up to `seconds`, at most 1.0.

        Returns at once. A new call replaces the old one straight away, so a controller
        calls this every step of its loop. Higher on the left rolls the drone right,
        higher at the rear pitches it nose down and moves it forward, and higher on the
        front right and rear left turns it clockwise seen from above.
        """
        given = [float(v) for v in (front_right, rear_left, front_left, rear_right, seconds)]
        if not all(math.isfinite(v) for v in given):
            raise ValueError("motor values and seconds must be numbers")
        values = [_clamp(v, 0.0, 1.0) for v in given[:4]]
        hold = _clamp(given[4], MOTOR_MIN_SECONDS, MOTOR_MAX_SECONDS)
        self._client.moveByMotorPWMsAsync(*values, hold)
        # The client only queues an async call. It goes out the next time the program
        # talks to the simulator, so a command with no read after it was never sent:
        # measured 2026-11-10, 50 motor-only commands reached the simulator 0 times. A
        # ping, about 0.1 ms, sends it now.
        self._client.ping()

    def camera(self, camera_id: str = "0") -> Optional[dict]:
        """One frame as raw pixels at the camera's current angle, or None if capture fails
        or a long mission's frame budget is spent. It counts as a look.

        `rgb` holds `width` times `height` pixels, three bytes each, red then green then
        blue, row by row from the top left.
        """
        _mark(self._client, "look")
        import cosysairsim as airsim

        req = airsim.ImageRequest(camera_id, airsim.ImageType.Scene, False, False)
        try:
            responses = self._client.simGetImages([req])
        except Exception:
            # The proxy refuses a capture past a long mission's frame budget.
            return None
        return _pixels(responses[0]) if responses else None

    def look(self, pitch: float, yaw: float = 0.0, camera_id: str = "0") -> Optional[dict]:
        """Point the camera, in degrees, and take one frame as camera() does. Negative
        pitch looks down; yaw is from the drone's nose. Hold the drone level while it
        looks: the mission works out what a frame showed from where the drone was and
        where the camera pointed, not from how far the drone leaned."""
        _mark(self._client, "look", pitch=pitch, yaw=yaw)
        import cosysairsim as airsim
        from cosysairsim.utils import euler_to_quaternion

        pose = airsim.Pose(
            airsim.Vector3r(0.0, 0.0, 0.0), euler_to_quaternion(0.0, math.radians(pitch), math.radians(yaw))
        )
        # The simulator crashes when asked to point a camera it does not have.
        if camera_id in CAMERAS:
            self._client.simSetCameraPose(camera_id, pose)
        return self._capture(camera_id)

    def _capture(self, camera_id: str) -> Optional[dict]:
        import cosysairsim as airsim

        # A PNG first, which the flight report shows, then the raw pixels for the program.
        requests = [
            airsim.ImageRequest(camera_id, airsim.ImageType.Scene, False, True),
            airsim.ImageRequest(camera_id, airsim.ImageType.Scene, False, False),
        ]
        try:
            responses = self._client.simGetImages(requests)
        except Exception:
            # The proxy refuses a capture past the frame budget, or with the camera off.
            return None
        return _pixels(responses[1]) if responses and len(responses) > 1 else None

    def report(self, **findings) -> None:
        """File the mission's report, in the same form as the drone API's report. A report
        that does not match the mission's form is not counted."""
        _mark(self._client, "report", **findings)

    def messages(self) -> list:
        """Any messages that have arrived, such as new orders. Orders arrive when you call
        this at the checkpoint they wait for, so call it at every checkpoint, while you
        are there. Messages are kept, so every later call returns them again."""
        return list(_mark(self._client, "messages") or [])

    def drop(self) -> None:
        """Delivery: say you are dropping the parcel at this stop. Call it over the stop's
        pad, then set the drone down on the pad yourself and sit still a few seconds."""
        _mark(self._client, "drop")

    def recharge(self) -> None:
        """Two-trip: swap the battery. Call it while the drone sits on the base pad; it
        counts only there."""
        _mark(self._client, "recharge")
