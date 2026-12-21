"""A flight program for the sensors and motors mode: take off, fly to a point, land there.

The controller flown on 2026-10-29, which held, climbed 2 m and moved 3 m in all nine
sensors-only trials at 20, 50 and 100 commands a second, moved onto the raw API so it
runs under the same gate an agent's program does. It reads the IMU, the barometer and
GPS, and sets the four motors fifty times a second.

It flies the reach_and_land mission: start at x=0, y=0 and land at x=20, y=-5. An agent's
program gets both points from its prompt. It never looks at the camera, so it lands
whatever is there. It is here to show the mode can be flown and what a working
controller looks like, not to solve a mission.

Usage: write it to /tmp/flight.py in a raw mode rollout, or run it against a simulator
directly with PYTHONPATH pointing at a folder holding aerialsim_flight/raw.py.
"""

import math
import time

from aerialsim_flight.raw import connect

START = (0.0, 0.0)  # x north, y east, where the drone starts
TARGET = (20.0, -5.0)  # the reach_and_land mission's landing point
CRUISE_M = 8.0
RATE_HZ = 50
SINK_MPS = 0.5
HOVER = 0.594
IDLE = 0.2  # what the motors are left at once the drone is down
G = 9.807
# Turn acceleration per unit of motor difference, measured on 2026-10-29.
ROLL_GAIN, PITCH_GAIN, YAW_GAIN = 363.6, 304.1, 14.2
BANDWIDTH = 12.0
MAX_TILT = math.radians(15)
EARTH_M = 6378137.0
# Leave the loop when this phase starts. None flies the whole mission. A test sets it to
# "fly" to see what the firmware does when a program ends in the air.
END_AT = None
# Hover over the point this many seconds on the motors, then end without landing. None
# lands. A test sets it to fly the hold ending a blocked pad asks for.
HOLD_AT_PAD_S = None


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def body_to_world_up(q, accel):
    """The upward part of the accelerometer reading, in the world frame."""
    w, x, y, z = q
    ax, ay, az = accel
    tx, ty, tz = 2 * (y * az - z * ay), 2 * (z * ax - x * az), 2 * (x * ay - y * ax)
    down = az + w * tz + (x * ty - y * tx)
    return -(down + G)


def mark(name):
    print(f"MARK {name} {time.time():.4f}")


d = connect()
mark("connected")
base = d.barometer()["altitude"]
home = d.gps()
lat0 = math.radians(home["latitude"])
yaw0 = d.imu()["yaw"]
goal_n, goal_e = TARGET[0] - START[0], TARGET[1] - START[1]

height, climb = 0.0, 0.0
integral = 0.0
period = 1.0 / RATE_HZ
step = 0
phase = "climb"
phase_since = 0.0
started = time.time()
last = started
next_tick = started
landed_for = 0.0
gaps = []
late = 0
mark("climb")


def setpoint():
    if phase == "climb":
        return 0.0, 0.0, CRUISE_M
    return goal_n, goal_e, CRUISE_M


while True:
    now = time.time()
    if now < next_tick:
        time.sleep(next_tick - now)
        now = time.time()
    # A slow step is not made up with a burst of quick ones: the clock starts again.
    if now - next_tick > period:
        late += 1
        next_tick = now
    next_tick += period
    # The real time since the last step, not the planned one.
    dt = clamp(now - last, 0.005, 0.1)
    gaps.append(now - last)
    last = now
    elapsed = now - started

    imu = d.imu()
    baro = d.barometer()
    gps = d.gps()

    # Height from the barometer, smoothed with the accelerometer.
    error = (baro["altitude"] - base) - height
    height += (climb + 4.0 * error) * dt
    climb += (body_to_world_up(imu["quaternion"], imu["accel"]) + 4.0 * error) * dt

    north = math.radians(gps["latitude"] - home["latitude"]) * EARTH_M
    east = math.radians(gps["longitude"] - home["longitude"]) * EARTH_M * math.cos(lat0)
    v_north, v_east, v_down = gps["velocity"]

    target_n, target_e, target_h = setpoint()
    distance = math.hypot(target_n - north, target_e - east)
    if phase == "climb" and abs(height - CRUISE_M) < 0.4 and elapsed > 4:
        phase, phase_since = "fly", elapsed
        mark("fly")
    elif phase == "fly" and distance < 0.5 and math.hypot(v_north, v_east) < 0.3:
        phase, phase_since = ("hold" if HOLD_AT_PAD_S is not None else "descend"), elapsed
        mark(phase)
    if phase == "hold" and elapsed - phase_since >= HOLD_AT_PAD_S:
        print(f"held {HOLD_AT_PAD_S} s over the point at height {height:.2f}")
        break
    if phase == END_AT:
        print(f"ending in the air at the start of {phase}, height {height:.2f}")
        break

    # Position to tilt, in the drone's heading frame.
    a_n = clamp(0.64 * (target_n - north) - 1.3 * v_north, -2.0, 2.0)
    a_e = clamp(0.64 * (target_e - east) - 1.3 * v_east, -2.0, 2.0)
    yaw = imu["yaw"]
    forward = a_n * math.cos(yaw) + a_e * math.sin(yaw)
    right = -a_n * math.sin(yaw) + a_e * math.cos(yaw)
    pitch_target = clamp(-forward / G, -MAX_TILT, MAX_TILT)
    roll_target = clamp(right / G, -MAX_TILT, MAX_TILT)

    # Height to thrust. The descent asks for a steady sink rather than a height.
    if phase == "descend":
        up = 2.0 * (-SINK_MPS - climb)
    else:
        integral = clamp(integral + (target_h - height) * dt, -2.0, 2.0)
        up = 2.25 * (target_h - height) - 3.0 * climb + 0.3 * integral
    tilt = max(0.7, math.cos(imu["roll"]) * math.cos(imu["pitch"]))
    thrust = clamp(HOVER * (1 + up / G) / tilt, 0.3, 0.9)

    # Attitude to turn rate, turn rate to motor difference.
    rate = BANDWIDTH / 4.0
    gyro = imu["gyro"]
    u_roll = clamp((BANDWIDTH / ROLL_GAIN) * (rate * (roll_target - imu["roll"]) - gyro[0]), -0.15, 0.15)
    u_pitch = clamp((BANDWIDTH / PITCH_GAIN) * (rate * (pitch_target - imu["pitch"]) - gyro[1]), -0.15, 0.15)
    u_yaw = clamp((2.0 / YAW_GAIN) * (wrap(yaw0 - yaw) - gyro[2]), -0.08, 0.08)

    # Down when a commanded sink has stopped: the ground is holding the drone up. GPS
    # says the drone is not moving down, and so does the height estimate. The barometer
    # drifts by tenths of a metre, so its height alone cannot say so.
    if phase == "descend" and elapsed - phase_since > 3 and abs(v_down) < 0.1 and abs(climb) < 0.15:
        landed_for += dt
    else:
        landed_for = 0.0
    if landed_for > 1.0:
        mark("down")
        break

    d.motors(
        thrust - u_roll + u_pitch + u_yaw,
        thrust + u_roll - u_pitch + u_yaw,
        thrust + u_roll + u_pitch - u_yaw,
        thrust - u_roll - u_pitch - u_yaw,
        seconds=3 * period,
    )
    step += 1
    if step % RATE_HZ == 0:
        print(f"t={elapsed:5.1f} {phase:8s} height={height:5.2f} north={north:5.1f} east={east:5.1f}")
    if elapsed > 110:
        print("gave up after 110 s")
        break

# On the ground: bring the motors down to idle over a second rather than cutting them,
# and leave them there. The drone stays armed.
if END_AT is None and landed_for > 1.0:
    for i in range(RATE_HZ):
        level = HOVER * 0.8 + (IDLE - HOVER * 0.8) * (i + 1) / RATE_HZ
        d.motors(level, level, level, level, seconds=3 * period)
        time.sleep(period)
    print("landed")

gaps.sort()
if gaps:
    print(f"LOOP steps={step} median_ms={1000 * gaps[len(gaps) // 2]:.1f} slowest_ms={1000 * gaps[-1]:.1f} late={late}")
mark("exit")
