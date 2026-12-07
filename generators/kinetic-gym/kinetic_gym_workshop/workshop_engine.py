# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mujoco-core[rendering]==4.0.0", "mujoco-studio==4.0.0", "pillow>=12.2.0", "verifiers==0.4.1"]
# ///

"""Check engine and renderer availability without supplying a task mechanism."""

import argparse
import io
import json
import math
import sys
from pathlib import Path

import mujoco
import mujoco.studio.window  # Registers Filament shader resources before context creation.
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene
from mujoco.rendering.filament import renderer as filament_renderer
from PIL import Image


def check(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_string("""
        <mujoco model="engine_health_only">
          <option timestep="0.002" gravity="0 0 -9.81"/>
          <worldbody>
            <light pos="0 -1 2" directional="true" intensity="30000"/>
            <geom type="plane" size="1 1 .1" rgba=".5 .5 .5 1"/>
            <body pos="0 0 .5"><freejoint/>
              <geom type="sphere" size=".03" mass=".1" rgba=".8 .1 .1 1"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_z = float(data.qpos[2])
    mujoco.mj_step(model, data, nstep=100)
    if (
        not math.isclose(float(data.time), 0.2, rel_tol=0, abs_tol=1e-9)
        or np.any(data.warning.number)
        or not np.isfinite(data.qpos).all()
        or not np.isfinite(data.qvel).all()
        or float(data.qpos[2]) >= initial_z - 0.05
    ):
        raise RuntimeError("MuJoCo engine health check failed")
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0, 0, 0.25]
    camera.distance, camera.azimuth, camera.elevation = 1.4, 90, -25
    context = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL, software_rendering=sys.platform == "linux"
        )
    )
    renderer = filament_renderer.Renderer(context)
    scene = model_scene.ModelScene(context, model, renderer.scene("engine"))
    pixels = np.empty((256, 256, 3), dtype=np.uint8)
    renderer.target("engine", pixels)
    scene.update(data)
    renderer.render(
        [
            filament_renderer.View(
                scene="engine", target="engine", camera=mujoco.mjv_camera2GLCamera(model, data, camera)
            )
        ]
    )
    if pixels.shape != (256, 256, 3) or pixels.std() < 5:
        raise RuntimeError("CPU renderer health check failed")
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format="PNG")
    (directory / "engine.png").write_bytes(output.getvalue())
    ready = {
        "status": "engine_ready",
        "mujoco_version": mujoco.__version__,
        "gravity_advanced": True,
        "renderer": "filament",
        "task_physics_supplied": False,
        "task_success_demonstrated": False,
        "qualified": False,
        "scope": "Unactuated gravity/rendering probe only; no task scene, robot, controller or reward supplied.",
    }
    (directory / "ready.json").write_text(json.dumps(ready, indent=2))
    return ready


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory)))
