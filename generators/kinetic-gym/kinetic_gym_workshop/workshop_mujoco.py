# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mujoco-core[rendering]==4.0.0", "mujoco-studio==4.0.0", "pillow>=12.2.0", "verifiers==0.4.1"]
# ///

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from numbers import Real
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

import mujoco
import mujoco.studio.window  # Registers Filament's shader resource provider before context creation.
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene
from mujoco.rendering.filament import renderer as filament_renderer
from PIL import Image

MENAGERIE_REVISION = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
MENAGERIE_URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{MENAGERIE_REVISION}/"
# Each prepared robot keeps its pinned Menagerie XML, meshes and limits; only an onboard camera is added.
ROBOTS = {
    "franka_emika_panda": {
        "xml": "panda.xml",
        # Stiff contacts keep the gripper from sinking into objects under full actuator force.
        "solref": "0.00025 1",
        "camera": ("hand", {"name": "robot0_eye_in_hand", "pos": "0 0 0.08", "quat": "0 1 0 0", "fovy": "65"}),
    },
    "unitree_g1": {
        "xml": "g1.xml",
        # Menagerie's own contacts: the Panda's stiff profile launches the G1 off its slightly embedded feet.
        "solref": None,
        # Head-mounted, looking forward and 30 degrees down at the ground ahead.
        "camera": ("torso_link", {"name": "head", "pos": "0.08 0 0.43", "xyaxes": "0 -1 0 0.5 0 0.866", "fovy": "75"}),
    },
}
JOINTS = tuple(f"joint{index}" for index in range(1, 8)) + ("finger_joint1", "finger_joint2")
CAMERAS = ("agentview", "robot0_eye_in_hand")
VIDEO_SLOTS = 8
VIDEO_MAX_FRAMES = 1500
VIDEO_MAX_RAW_BYTES = 128 * 1024 * 1024
VIDEO_MAX_BYTES = 8 * 1024 * 1024


def prepare_assets(directory, robot="franka_emika_panda"):
    directory = Path(directory)
    (directory / "assets").mkdir(parents=True, exist_ok=True)
    spec, source = ROBOTS[robot], MENAGERIE_URL + robot + "/"

    def download(name):
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("Asset path must remain inside the robot directory")
        with urlopen(source + name, timeout=30) as response:
            content = response.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise ValueError("Robot asset exceeds the download bound")
        return content

    original = download(spec["xml"])
    root = ET.fromstring(original)
    keyframe = root.find("keyframe")
    home = keyframe.find("key")
    root.remove(keyframe)
    total = 0
    for mesh in root.find("asset").findall("mesh"):
        filename = mesh.attrib["file"]
        content = download("assets/" + filename)
        total += len(content)
        if total > 64 * 1024 * 1024:
            raise ValueError("Robot assets exceed their total download bound")
        (directory / "assets" / filename).write_bytes(content)
    body, camera = spec["camera"]
    ET.SubElement(root.find(f".//body[@name='{body}']"), "camera", camera)
    notice = (
        "<!-- Kinetic Gym: original visual/collision meshes; added onboard camera; initialize home in Python. -->\n"
    )
    (directory / spec["xml"]).write_text(notice + ET.tostring(root, encoding="unicode"))
    (directory / "LICENSE").write_bytes(download("LICENSE"))
    model = mujoco.MjModel.from_xml_path(str(directory / spec["xml"]))
    home_qpos = [float(value) for value in home.attrib["qpos"].split()]
    home_ctrl = [float(value) for value in home.attrib["ctrl"].split()]
    if len(home_qpos) != model.nq or len(home_ctrl) != model.nu:
        raise ValueError(f"Pinned {robot} home state does not match the model")
    widths = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
    home_by_joint = {}
    for index in range(model.njnt):
        start, width = int(model.jnt_qposadr[index]), widths.get(int(model.jnt_type[index]), 1)
        values = home_qpos[start : start + width]
        home_by_joint[model.joint(index).name] = values[0] if width == 1 else values
    metadata = {
        "robot": robot,
        "xml": spec["xml"],
        "source": source,
        "revision": MENAGERIE_REVISION,
        "source_xml_sha256": hashlib.sha256(original).hexdigest(),
        "visualization": "Full Menagerie visual meshes; original collision geometry and inertias, not calibrated photorealism.",
        "camera": camera["name"],
        "contact_solref": spec["solref"],
        "home_key": home.attrib.get("name"),
        "home_qpos": home_by_joint,
        "home_ctrl": home_ctrl,
        "actuators": [model.actuator(index).name for index in range(model.nu)],
        "sensors": [model.sensor(index).name for index in range(model.nsensor)],
    }
    (directory / "model.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def scene_xml(worldbody, assets):
    assets = Path(assets).resolve()
    meta = json.loads((assets / "model.json").read_text())
    root = ET.parse(assets / meta["xml"]).getroot()
    root.find("compiler").set("meshdir", str(assets / "assets"))
    # Small substeps and matched contact stiffness prevent deep overlap under full actuator force.
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", "0.000125")
    option.set("integrator", "implicit")
    # Older Panda preparations predate per-robot contacts and keep the stiff profile.
    if solref := meta.get("contact_solref", "0.00025 1"):
        ET.SubElement(root.find("default"), "geom", solref=solref)
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1024", offheight="1024")
    asset = root.find("asset")
    for material in asset.findall("material"):
        material.set("roughness", "0.35")
        material.set("metallic", "0.12")
    ET.SubElement(asset, "material", name="workshop_floor", rgba="0.24 0.28 0.34 1", roughness="0.6")
    ET.SubElement(
        asset,
        "texture",
        name="workshop_sky",
        type="skybox",
        builtin="gradient",
        rgb1="0.75 0.82 0.95",
        rgb2="0.22 0.27 0.35",
        width="256",
        height="1536",
    )
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0.5 -0.5 2", dir="0 0 -1", directional="true", intensity="30000")
    ET.SubElement(world, "light", name="workshop_environment", type="image", texture="workshop_sky", intensity="16000")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 0.1", material="workshop_floor")
    ET.SubElement(
        world, "camera", name="agentview", pos="1.3 -1.1 1.1", xyaxes="0.65 0.76 0 -0.45 0.38 0.81", fovy="55"
    )
    world.extend(ET.fromstring("<worldbody>" + worldbody + "</worldbody>"))
    return ET.tostring(root, encoding="unicode")


class Simulation:
    def __init__(self, xml, assets, *, control_dt=0.02, max_steps=600, wall_seconds=300):
        if (
            isinstance(control_dt, bool)
            or not isinstance(control_dt, Real)
            or not math.isfinite(control_dt)
            or not 0 < control_dt <= 1
        ):
            raise ValueError("control_dt must be finite and in (0, 1]")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if (
            isinstance(wall_seconds, bool)
            or not isinstance(wall_seconds, Real)
            or not math.isfinite(wall_seconds)
            or wall_seconds <= 0
        ):
            raise ValueError("wall_seconds must be finite and positive")
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        if self.model.nu != 8:
            raise ValueError("The shared Panda runtime requires its eight native actuators")
        frames = control_dt / self.model.opt.timestep
        if not math.isclose(frames, round(frames)):
            raise ValueError("control_dt must be an integer multiple of the physics timestep")
        self.frames = round(frames)
        self.control_dt = float(control_dt)
        self.max_steps = max_steps
        self.wall_seconds = float(wall_seconds)
        self.steps = 0
        self._error = None
        self.started = time.monotonic()
        self._renderer = None
        self._scene = None
        self._pixels = {}
        self.qpos_indices = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.qvel_indices = [self.model.joint(name).dofadr[0] for name in JOINTS]
        home = json.loads((Path(assets) / "model.json").read_text())
        self.data.qpos[self.qpos_indices] = [home["home_qpos"][name] for name in JOINTS]
        self.data.ctrl[:] = home["home_ctrl"]
        mujoco.mj_forward(self.model, self.data)
        self._video = None
        self._video_meta = None
        self._video_disabled = not bool(os.environ.get("KINETIC_GYM_VIDEO_DIR"))
        self._video_stride = max(1, math.ceil(0.04 / self.control_dt - 1e-9))
        self._video_bytes = 0
        self._video_scene = hashlib.sha256(xml.encode()).hexdigest()

    def spec(self):
        return {
            "engine": "mujoco",
            "robot": "Franka Panda, full Menagerie visual meshes",
            "renderer": "filament",
            "clock_mode": "stepped",
            "physics_dt": float(self.model.opt.timestep),
            "control_dt": self.control_dt,
            "action_low": self.model.actuator_ctrlrange[:, 0].tolist(),
            "action_high": self.model.actuator_ctrlrange[:, 1].tolist(),
            "action_description": "Seven absolute arm joint-position targets in radians, then native gripper control in [0, 255].",
            "cameras": list(CAMERAS),
            "max_steps": self.max_steps,
            "episode_seconds": self.wall_seconds,
        }

    def _check_error(self):
        if self._error is not None:
            raise RuntimeError("MuJoCo simulation failed; episode cannot be scored") from self._error

    def state(self):
        self._check_error()
        hand = self.data.body("hand")
        return {
            "joint_positions": self.data.qpos[self.qpos_indices[:7]].tolist(),
            "joint_velocities": self.data.qvel[self.qvel_indices[:7]].tolist(),
            "gripper_qpos": self.data.qpos[self.qpos_indices[7:]].tolist(),
            "eef_xyz": hand.xpos.tolist(),
            "eef_quat_xyzw": hand.xquat[[1, 2, 3, 0]].tolist(),
            "steps": self.steps,
            "sim_time_s": float(self.data.time),
            "stopped": self.steps >= self.max_steps or time.monotonic() - self.started >= self.wall_seconds,
        }

    def step(self, action):
        if self.state()["stopped"]:
            raise RuntimeError("Episode budget exhausted")
        if not isinstance(action, (list, tuple)) or len(action) != 8:
            raise ValueError("Action must contain eight native actuator targets")
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in action):
            raise ValueError("Action values must be finite numbers")
        # Python bounds reject oversized JSON integers without NumPy/float overflow.
        bounds = self.model.actuator_ctrlrange.tolist()
        if any(not low <= value <= high for value, (low, high) in zip(action, bounds)):
            raise ValueError("Action is outside native actuator bounds")
        values = np.asarray(action)
        self.data.ctrl[:] = values
        expected_time = float(self.data.time) + self.control_dt
        try:
            mujoco.mj_step(self.model, self.data, nstep=self.frames)
            # Auto-reset can leave finite positions while silently discarding the episode.
            if not math.isclose(float(self.data.time), expected_time, rel_tol=0, abs_tol=1e-9):
                raise RuntimeError("MuJoCo simulation clock advanced unexpectedly")
            if any(
                self.data.warning[warning].number
                for warning in (
                    mujoco.mjtWarning.mjWARN_BADQPOS,
                    mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC,
                    mujoco.mjtWarning.mjWARN_BADCTRL,
                )
            ):
                raise RuntimeError("MuJoCo reported numerical instability")
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("MuJoCo produced a non-finite state")
        except Exception as error:
            self._error = error
            raise
        self.steps += 1
        self._capture_video()
        return self.state()

    def _save_video(self):
        temporary = self._video / "metadata.json.tmp"
        temporary.write_text(json.dumps(self._video_meta))
        temporary.replace(self._video / "metadata.json")

    def _capture_video(self):
        if self._video_disabled or (self.steps - 1) % self._video_stride:
            return
        if self._video is None:
            directory = Path(os.environ["KINETIC_GYM_VIDEO_DIR"])
            directory.mkdir(parents=True, exist_ok=True)
            for index in range(VIDEO_SLOTS):
                path = directory / f"record-{index:02d}"
                try:
                    path.mkdir()
                except FileExistsError:
                    continue
                self._video = path
                break
            else:
                self._video_disabled = True
                return
            self._video_meta = {
                "id": self._video.name,
                "frames": 0,
                "fps": 1.0 / (self.control_dt * self._video_stride),
                "width": 1280,
                "height": 720,
                "renderer": "filament",
                "camera": "agentview",
                "scene_sha256": self._video_scene,
                "sim_times": [],
                "truncated": False,
                "simulation_error": None,
                "mujoco_version": mujoco.__version__,
            }
        frame = self._video_meta["frames"]
        if frame >= VIDEO_MAX_FRAMES:
            self._video_meta["truncated"] = True
            self._video_disabled = True
            self._save_video()
            return
        output = io.BytesIO()
        Image.fromarray(self._camera_pixels("agentview", 1280, 720)).save(
            output, format="JPEG", quality=95, subsampling=0
        )
        pixels = output.getvalue()
        if self._video_bytes + len(pixels) > VIDEO_MAX_RAW_BYTES:
            self._video_meta["truncated"] = True
            self._video_disabled = True
            self._save_video()
            return
        (self._video / f"frame-{frame:06d}.jpg").write_bytes(pixels)
        self._video_bytes += len(pixels)
        self._video_meta["frames"] += 1
        self._video_meta["sim_times"].append(float(self.data.time))
        self._save_video()

    def camera(self, name, resolution=256):
        self._check_error()
        if name not in CAMERAS or type(resolution) is not int or resolution not in (256, 1024):
            raise ValueError("Unknown camera or unsupported resolution")
        output = io.BytesIO()
        Image.fromarray(self._camera_pixels(name, resolution)).save(output, format="PNG")
        return output.getvalue()

    def _camera_pixels(self, name, width, height=None):
        height = width if height is None else height
        if self._renderer is None:
            ctx = mjrf.Context(
                mjrf.ContextConfig(
                    graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL, software_rendering=sys.platform == "linux"
                )
            )
            view = filament_renderer.Renderer(ctx)
            scene = model_scene.ModelScene(ctx, self.model, view.scene("task"))
            self._renderer, self._scene = view, scene
        target = f"{width}x{height}"
        if target not in self._pixels:
            self._pixels[target] = np.empty((height, width, 3), dtype=np.uint8)
            self._renderer.target(target, self._pixels[target])
        self._scene.update(self.data)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = self.model.camera(name).id
        self._renderer.render(
            [
                filament_renderer.View(
                    scene="task", target=target, camera=mujoco.mjv_camera2GLCamera(self.model, self.data, camera)
                )
            ]
        )
        return self._pixels[target].copy()

    def close(self):
        self._scene = None
        self._renderer = None
        self._pixels.clear()
        if self._video_meta is not None:
            self._video_meta["simulation_error"] = str(self._error) if self._error is not None else None
            self._save_video()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def check(directory):
    directory = Path(directory)
    assets = directory / "panda"
    metadata = prepare_assets(assets)
    probe = '<body name="probe" pos="0.55 0.4 0.5"><freejoint/><geom type="sphere" size="0.03" mass="0.02" rgba="1 0 0 1"/></body>'
    with Simulation(scene_xml(probe, assets), assets, max_steps=100) as simulation:
        initial_z = float(simulation.data.body("probe").xpos[2])
        initial_joint = simulation.state()["joint_positions"][0]
        action = simulation.data.ctrl.tolist()
        action[0] += 0.1
        for _ in range(50):
            simulation.step(action)
        gravity = simulation.data.body("probe").xpos[2] < initial_z - 0.1
        moved = abs(simulation.state()["joint_positions"][0] - initial_joint) > 0.05
        if not gravity or not moved:
            raise RuntimeError("Shared MuJoCo physics/actuation check failed")
        for camera in CAMERAS:
            pixels = simulation.camera(camera)
            image = np.asarray(Image.open(io.BytesIO(pixels)))
            if image.shape != (256, 256, 3) or image.std() < 5:
                raise RuntimeError(f"Shared camera check failed: {camera}")
            (directory / f"{camera}.png").write_bytes(pixels)
        result = {
            "status": "physics_ready",
            "mujoco_version": mujoco.__version__,
            "renderer": simulation.spec()["renderer"],
            "asset_revision": metadata["revision"],
            "visualization": metadata["visualization"],
            "gravity_advanced": bool(gravity),
            "robot_moved": bool(moved),
            "cameras": list(CAMERAS),
            "sim_seconds": float(simulation.data.time),
            "task_success_demonstrated": False,
        }
    (directory / "ready.json").write_text(json.dumps(result, indent=2))
    return result


def encode_videos(directory):
    directory = Path(directory)
    videos = []
    for index in range(VIDEO_SLOTS):
        path = directory / f"record-{index:02d}"
        metadata = path / "metadata.json"
        if not metadata.is_file():
            continue
        if metadata.stat().st_size > 256 * 1024:
            raise ValueError("Video metadata exceeds its byte bound")
        info = json.loads(metadata.read_text())
        frames, fps = info["frames"], info["fps"]
        if type(frames) is not int or not 0 <= frames <= VIDEO_MAX_FRAMES:
            raise ValueError("Invalid video frame count")
        if isinstance(fps, bool) or not isinstance(fps, Real) or not 0 < fps <= 25 or not math.isfinite(fps):
            raise ValueError("Invalid video frame rate")
        if frames == 0:
            continue
        video = path / "video.mp4"
        encoded = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(path / "frame-%06d.jpg"),
                "-frames:v",
                str(frames),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(video),
            ],
            capture_output=True,
            timeout=60,
        )
        if encoded.returncode:
            raise RuntimeError("Video encoding failed: " + encoded.stderr.decode(errors="replace")[-2000:])
        info["bytes"] = video.stat().st_size
        if not 0 < info["bytes"] <= VIDEO_MAX_BYTES:
            raise ValueError("Encoded video exceeds its byte bound")
        videos.append(info)
    return videos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare and check the shared CPU MuJoCo/Panda foundation, without a model."
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--encode-videos", action="store_true")
    parser.add_argument("--assets-only", action="store_true", help="Only download a pinned robot model")
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka_emika_panda")
    args = parser.parse_args()
    if args.assets_only:
        print(json.dumps(prepare_assets(args.directory, args.robot)))
    else:
        print(json.dumps(encode_videos(args.directory) if args.encode_videos else check(args.directory)))
