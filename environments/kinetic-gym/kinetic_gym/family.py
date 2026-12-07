"""Workshop family plugin contract, shared by the owner service, the qualification gate and local checks.

A candidate package exposes one module with SPEC, sample(level, seed), instruction(params) and Episode(params).
sample() returns hidden owner parameters; instruction() is the only per-instance text the solver sees.
Kinetic Gym owns the clock, action validation, cameras, actor isolation and verdict collection.
"""

import argparse
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

QUALIFY_SEED_BASE = 9_000_000
VIDEO = "__video__"
VIDEO_SIZE = (1280, 720)
VIDEO_MAX_FPS = 25
SEED_SPLITS = {"train": (0, 1_000_000), "dev": (1_000_000, 2_000_000), "test": (2_000_000, 3_000_000)}
Scalar = bool | int | float | str


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Camera(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    width: int = Field(ge=32, le=640)
    height: int = Field(ge=32, le=480)


class ActionSpec(Strict):
    names: list[str] = Field(min_length=1, max_length=64)
    low: list[FiniteFloat]
    high: list[FiniteFloat]

    @model_validator(mode="after")
    def bounds(self):
        if not len(self.names) == len(self.low) == len(self.high):
            raise ValueError("Action names and bounds must have equal length")
        if any(lo >= hi for lo, hi in zip(self.low, self.high)):
            raise ValueError("Every action lower bound must be below its upper bound")
        return self


class Level(Strict):
    level: int = Field(ge=1, le=8)
    summary: str = Field(min_length=1, max_length=500)


class FamilySpec(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")
    title: str = Field(min_length=1, max_length=200)
    instructions: str = Field(min_length=1, max_length=8000)
    success_criteria: str = Field(min_length=1, max_length=4000)
    control_dt_s: FiniteFloat = Field(ge=0.005, le=0.2)
    duration_s: FiniteFloat = Field(gt=0, le=120)
    camera_fps: FiniteFloat = Field(gt=0, le=30)
    action: ActionSpec
    cameras: list[Camera] = Field(min_length=1, max_length=4)
    sensors: dict[str, int] = Field(max_length=32)
    levels: list[Level] = Field(min_length=1, max_length=8)
    video_camera: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,31}$")
    """Optional wide model camera for owner recordings only; it is never served to the solver."""

    @field_validator("sensors")
    @classmethod
    def sensor_sizes(cls, value):
        if any(not 1 <= size <= 256 for size in value.values()):
            raise ValueError("Sensor vectors must have 1-256 values")
        return value

    @model_validator(mode="after")
    def consistent(self):
        if len({camera.name for camera in self.cameras}) != len(self.cameras):
            raise ValueError("Camera names must be unique")
        levels = [level.level for level in self.levels]
        if levels != list(range(1, len(levels) + 1)):
            raise ValueError("Implemented levels must be consecutive from 1")
        if abs(self.duration_s / self.control_dt_s - round(self.duration_s / self.control_dt_s)) > 1e-6:
            raise ValueError("duration_s must be a whole number of control periods")
        return self

    @property
    def ticks(self):
        return round(self.duration_s / self.control_dt_s)


class Verdict(Strict):
    success: bool
    reason: str = Field(min_length=1, max_length=200)
    metrics: dict[str, Scalar] = Field(default_factory=dict, max_length=64)


class FamilyManifest(Strict):
    """Candidate-level declaration; the gate, not this file, decides qualification."""

    engine: str = Field(pattern=r"^mujoco$")
    foundation: str = Field(pattern=r"^mujoco$")
    module: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    reference_policy: str = "reference.py"
    action_interface: Literal["raw_actuators", "built_in_controller"]
    action_interface_notes: str = Field(min_length=1, max_length=2000)
    sources: list[str] = Field(default_factory=list, max_length=24)
    limitations: list[str] = Field(default_factory=list, max_length=24)

    @field_validator("reference_policy")
    @classmethod
    def relative_file(cls, value):
        path = PurePosixPath(value)
        if not value or "\\" in value or path.is_absolute() or ".." in path.parts:
            raise ValueError("reference_policy must be a relative path inside the candidate")
        return value


class PhysicsFault(RuntimeError):
    """The plugin broke the runtime contract; the episode is unscorable, not a native failure."""


def load_family(candidate, module):
    root = str(Path(candidate).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    plugin = importlib.import_module(module)
    spec = plugin.SPEC if isinstance(plugin.SPEC, FamilySpec) else FamilySpec.model_validate(plugin.SPEC)
    if not all(callable(getattr(plugin, name, None)) for name in ("sample", "instruction", "Episode")):
        raise TypeError("A family module must define sample(level, seed), instruction(params) and Episode")
    return plugin, spec


def _scalar_params(params):
    if not isinstance(params, dict) or not params or not all(isinstance(key, str) for key in params):
        raise PhysicsFault("sample() must return a non-empty dict with string keys")
    for value in params.values():
        if not isinstance(value, Scalar) or (isinstance(value, float) and not math.isfinite(value)):
            raise PhysicsFault("sample() values must be finite scalars")
    return json.loads(json.dumps(params, sort_keys=True))


class Run:
    """One episode driven one control period at a time; the caller owns wall-clock pacing."""

    def __init__(self, plugin, spec, level, seed):
        import mujoco
        import numpy as np

        if level not in {item.level for item in spec.levels}:
            raise ValueError("Level is not implemented by this family")
        self.np, self.mujoco = np, mujoco
        self.spec, self.level, self.seed = spec, level, seed
        self.params = _scalar_params(plugin.sample(level, seed))
        self.instruction = plugin.instruction(dict(self.params))
        if not isinstance(self.instruction, str) or not 0 < len(self.instruction) <= 2000:
            raise PhysicsFault("instruction(params) must return 1-2000 characters of public task text")
        self.episode = plugin.Episode(dict(self.params))
        model, data = self.episode.model, self.episode.data
        if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
            raise PhysicsFault("Episode must expose MuJoCo model and data")
        substeps = spec.control_dt_s / model.opt.timestep
        if abs(substeps - round(substeps)) > 1e-6:
            raise PhysicsFault("control_dt_s must be a whole number of physics timesteps")
        self.low, self.high = np.array(spec.action.low), np.array(spec.action.high)
        self.ticks = 0
        self.fingerprint = self._fingerprint()
        self.check_sensors(self.episode.sensors())

    def _fingerprint(self):
        data = self.episode.data
        digest = hashlib.sha256(json.dumps(self.params, sort_keys=True).encode())
        for array in (data.qpos, data.qvel, data.ctrl, data.act):
            digest.update(self.np.round(array, 9).tobytes())
        return digest.hexdigest()

    @property
    def done(self):
        return self.ticks >= self.spec.ticks

    def check_sensors(self, sensors):
        if not isinstance(sensors, dict) or set(sensors) != set(self.spec.sensors):
            raise PhysicsFault("sensors() must return exactly the declared sensor names")
        clean = {}
        for name, values in sensors.items():
            vector = self.np.asarray(values, dtype=float).reshape(-1)
            if vector.size != self.spec.sensors[name] or not self.np.isfinite(vector).all():
                raise PhysicsFault(f"Sensor {name} has the wrong size or non-finite values")
            clean[name] = vector.tolist()
        return clean

    def apply(self, action):
        vector = self.np.asarray(action, dtype=float).reshape(-1)
        if vector.size != self.low.size or not self.np.isfinite(vector).all():
            raise ValueError(f"Action must contain {self.low.size} finite numbers")
        self.episode.apply(self.np.clip(vector, self.low, self.high))

    def advance(self):
        if self.done:
            raise ValueError("Episode is finished")
        data = self.episode.data
        before = data.time
        self.episode.advance()
        if abs(data.time - before - self.spec.control_dt_s) > 1e-6:
            raise PhysicsFault("advance() must integrate exactly one control period of MuJoCo time")
        if not (self.np.isfinite(data.qpos).all() and self.np.isfinite(data.qvel).all()):
            raise PhysicsFault("Simulation state became non-finite")
        if any(data.warning[index].number for index in range(len(data.warning))):
            raise PhysicsFault("MuJoCo reported a numerical warning")
        self.ticks += 1

    def observe(self):
        return {
            "t": float(self.episode.data.time),
            "tick": self.ticks,
            "sensors": self.check_sensors(self.episode.sensors()),
        }

    def verdict(self):
        if not self.done:
            raise ValueError("Verdicts are only available after the full horizon")
        verdict = self.episode.verdict()
        return verdict if isinstance(verdict, Verdict) else Verdict.model_validate(verdict)


def camera_views(spec):
    return {camera.name: (camera.name, camera.width, camera.height) for camera in spec.cameras}


class Cameras:
    """Filament views of named model cameras, rendered from a private copy of the simulation state.

    views maps a target name to (model camera, width, height), so one context serves several resolutions.
    """

    def __init__(self, model, views):
        import mujoco
        import mujoco.studio.window  # Registers Filament shader resources before context creation.
        import numpy as np
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer

        self.mujoco, self.model, self.renderer_module = mujoco, model, renderer
        self.snapshot = mujoco.MjData(model)
        context = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL, software_rendering=sys.platform == "linux"
            )
        )
        self.renderer = renderer.Renderer(context)
        self.scene = model_scene.ModelScene(context, model, self.renderer.scene("scene"))
        self.views = {}
        for target, (name, width, height) in views.items():
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if index < 0:
                raise PhysicsFault(f"Model has no camera named {name}")
            view = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(view)
            view.type, view.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, index
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            self.renderer.target(target, pixels)
            self.views[target] = (view, pixels)

    def capture(self, data):
        """Copy state under the caller's lock; render() can then run without blocking physics."""
        self.mujoco.mj_copyData(self.snapshot, self.model, data)
        return float(self.snapshot.time)

    def render(self, targets=None):
        self.scene.update(self.snapshot)
        frames = {}
        for name in targets or self.views:
            view, pixels = self.views[name]
            camera = self.mujoco.mjv_camera2GLCamera(self.model, self.snapshot, view)
            self.renderer.render([self.renderer_module.View(scene="scene", target=name, camera=camera)])
            frames[name] = pixels.copy()
        return frames


def encode_video(directory, fps, output):
    import subprocess

    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        f"{fps:g}",
        "-i",
        str(Path(directory) / "frame-%05d.jpg"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=600)


def replay_policy(actions):
    """Re-apply a realtime episode's logged (tick, action) pairs at the same ticks."""
    by_tick = {tick: action for tick, action in actions}
    return lambda obs: by_tick.get(obs["tick"])


def run_local(candidate, module, level, seed, policy, *, blind=False, frames=None, video=None, video_camera=None):
    """Stepped development run for agents and gate recordings; the gate's realtime result is authoritative.

    policy is a policy file, or an act(obs) callable such as replay_policy(actions)."""
    import tempfile

    from controller import load_policy

    plugin, spec = load_family(candidate, module)
    run = Run(plugin, spec, level, seed)
    views = {} if blind else camera_views(spec)
    if video is not None:
        views[VIDEO] = (video_camera or spec.video_camera or spec.cameras[0].name, *VIDEO_SIZE)
    cameras = Cameras(run.episode.model, views) if views else None
    solver_targets = [name for name in views if name != VIDEO]
    act = policy if callable(policy) else load_policy(policy)
    period, images, image_t, next_frame = 1 / spec.camera_fps, {}, {}, 0.0
    # Video frames are taken at control ticks, thinned to at most VIDEO_MAX_FPS of simulated time.
    stride = math.ceil(1 / spec.control_dt_s / VIDEO_MAX_FPS)
    recording = tempfile.TemporaryDirectory() if video is not None else None
    recorded = 0
    if frames is not None:
        Path(frames).mkdir(parents=True, exist_ok=True)
    try:
        while True:
            obs = run.observe()
            solver_frame = solver_targets and obs["t"] >= next_frame - 1e-9
            video_frame = recording is not None and run.ticks % stride == 0
            if solver_frame or video_frame:
                captured = cameras.capture(run.episode.data)
            if solver_frame:
                images = cameras.render(solver_targets)
                image_t = dict.fromkeys(images, captured)
                next_frame += period
                if frames is not None:
                    from PIL import Image

                    for name, pixels in images.items():
                        Image.fromarray(pixels).save(Path(frames) / f"{name}-{run.ticks:05d}.png")
            if video_frame:
                from PIL import Image

                Image.fromarray(cameras.render([VIDEO])[VIDEO]).save(
                    Path(recording.name) / f"frame-{recorded:05d}.jpg", quality=97
                )
                recorded += 1
            if run.done:
                break
            action = act({**obs, "task": run.instruction, "images": images, "image_t": image_t})
            if action is not None:
                run.apply(action)
            run.advance()
        result = {"verdict": run.verdict().model_dump(), "fingerprint": run.fingerprint, "params": run.params}
        if recording is not None:
            fps = 1 / (spec.control_dt_s * stride)
            encode_video(recording.name, fps, video)
            result["video"] = {"path": str(video), "frames": recorded, "fps": fps, "camera": views[VIDEO][0]}
        return result
    finally:
        if recording is not None:
            recording.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Run a Workshop family episode locally in stepped time.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--module")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--seed", type=int, default=QUALIFY_SEED_BASE)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--policy", type=Path)
    source.add_argument(
        "--actions", type=Path, help="Replay a realtime episode's logged actions (JSON [[tick, action], ...])"
    )
    parser.add_argument(
        "--blind", action="store_true", help="Withhold camera images, as the gate does for blind policies"
    )
    parser.add_argument("--frames", type=Path, help="Save every rendered camera frame as PNG")
    parser.add_argument("--video", type=Path, help="Also record a 1280x720 MP4 of this episode (needs ffmpeg)")
    parser.add_argument("--video-camera", help="Model camera for the video; defaults to the first solver camera")
    args = parser.parse_args()
    module = args.module or FamilyManifest.model_validate_json((args.candidate / "manifest.json").read_text()).module
    policy = args.policy if args.actions is None else replay_policy(json.loads(args.actions.read_text()))
    result = run_local(
        args.candidate,
        module,
        args.level,
        args.seed,
        policy,
        blind=args.blind,
        frames=args.frames,
        video=args.video,
        video_camera=args.video_camera,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
