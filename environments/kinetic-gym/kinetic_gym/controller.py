"""Run a solver controller: act(obs) is called at the family control rate while realtime physics advances.

Usage: python run_controller.py solution.py [--rehearse]
obs = {"t", "tick", "task", "sensors", "images": {camera: HxWx3 uint8}, "image_t": {camera: capture sim time}}.
act returns one action list, or None to hold the previous action. Physics never waits for act(); an exception in act
is printed once and the previous action is held. Before the episode starts, act() is called once on the frozen scene;
if that call fails the episode is not started, so fix the controller and run again. --rehearse runs a practice
episode, when the session offers them, and prints its verdict; without it the scored episode runs.
"""

import json
import math
import sys
import time
import traceback
from pathlib import Path


def load_policy(path):
    namespace = {"__name__": "policy", "__file__": str(path)}
    exec(compile(Path(path).read_text(), str(path), "exec"), namespace)
    if not callable(namespace.get("act")):
        raise TypeError(f"{path} must define act(obs)")
    return namespace["act"]


def _report(errors):
    """One bad tick must not end the episode: print the first failure and keep holding the previous action."""
    if not errors:
        traceback.print_exc()
    return errors + 1


def preflight(policy, robot, spec, cameras):
    """Try a throwaway copy of the controller on the frozen scene, so its state never leaks into the episode."""
    state = robot.state()
    images = {name: robot.image(name) for name in cameras}
    obs = {
        "t": state["t"],
        "tick": state["tick"],
        "task": spec["task"],
        "sensors": state["sensors"],
        "images": images,
        "image_t": dict.fromkeys(images, state["t"]),
    }
    size = len(spec["action"]["names"])
    try:
        if (action := load_policy(policy)(obs)) is not None:
            values = [float(value) for value in action]
            if len(values) != size or not all(map(math.isfinite, values)):
                raise ValueError(f"act(obs) must return {size} finite numbers or None, got {action!r}")
    except Exception:
        traceback.print_exc()
        raise SystemExit(
            "Preflight failed: act(obs) did not work on the frozen scene (traceback above). "
            "The episode was NOT started; fix the controller and run again."
        )


def run(policy, robot=None, rehearse=False, check=True):
    from robot import Robot, RobotError

    robot = robot or Robot()
    # A scored run always returns to the scored episode, even if a rehearsal was left loaded.
    robot.rehearse() if rehearse else robot.score()
    spec = robot.spec()
    act = load_policy(policy)
    cameras = [camera["name"] for camera in spec["cameras"]] if spec["cameras_enabled"] else []
    images, image_t, seen = {}, {}, {}
    period = spec["control_dt_s"] * spec.get("time_scale", 1.0)  # wall seconds per control tick
    if check:
        preflight(policy, robot, spec, cameras)
    robot.start()
    next_tick = time.monotonic()
    loops, busy, slowest, errors = 0, 0.0, 0.0, 0
    while True:
        began = time.monotonic()
        if (state := robot.state())["stopped"]:
            break
        for name in cameras:
            if state["frames"].get(name) != seen.get(name):
                images[name] = robot.image(name)
                seen[name], image_t[name] = robot.last_camera_meta["frame"], robot.last_camera_meta["sim_time_s"]
        obs = {
            "t": state["t"],
            "tick": state["tick"],
            "task": spec["task"],
            "sensors": state["sensors"],
            "images": images,
            "image_t": image_t,
        }
        try:
            if (action := act(obs)) is not None:
                robot.act([float(value) for value in action])
        except RobotError as error:
            # The horizon can end between reading state and sending the action.
            if error.status == 400 and robot.state()["stopped"]:
                break
            if error.status != 400:
                raise
            errors = _report(errors)
        except Exception:
            errors = _report(errors)
        elapsed = time.monotonic() - began
        loops, busy, slowest = loops + 1, busy + elapsed, max(slowest, elapsed)
        next_tick += period
        time.sleep(max(0.0, next_tick - time.monotonic()))
    summary = {"t": state["t"], "loops": loops, "mean_loop_s": busy / max(loops, 1), "max_loop_s": slowest}
    summary["act_errors"] = errors
    if rehearse:
        summary["rehearsal"] = robot.rehearsal()
        robot.score()
    return summary


if __name__ == "__main__":
    flags = {"--rehearse", "--no-preflight"}
    policies = [argument for argument in sys.argv[1:] if argument not in flags]
    if len(policies) != 1:
        raise SystemExit(__doc__)
    # The owner computes the scored verdict; a rehearsal's verdict is printed here.
    print(json.dumps(run(policies[0], rehearse="--rehearse" in sys.argv, check="--no-preflight" not in sys.argv)))
