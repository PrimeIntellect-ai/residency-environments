"""Gate fixture: catch a falling ball in a sliding tray. Level 2 is deliberately solvable without cameras."""

import random

import mujoco

SPEC = {
    "id": "paddle-catch",
    "title": "Paddle catch fixture",
    "instructions": "Slide the tray under the red ball before it lands. Action: tray x target in metres.",
    "success_criteria": "The ball rests inside the tray at the end of the episode.",
    "control_dt_s": 0.05,
    "duration_s": 2.5,
    "camera_fps": 10.0,
    "action": {"names": ["tray_x"], "low": [-0.6], "high": [0.6]},
    "cameras": [{"name": "front", "width": 160, "height": 120}],
    "sensors": {"tray_x": 1, "tray_vx": 1},
    "levels": [
        {"level": 1, "summary": "Ball released off-centre at a random side, offset and height."},
        {"level": 2, "summary": "Broken on purpose: ball always released above the centred tray."},
    ],
}

XML = """
<mujoco model="paddle_catch">
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 -2 3" dir="0 0.5 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 .1" rgba=".35 .35 .35 1"/>
    <camera name="front" pos="0 -2.2 0.8" xyaxes="1 0 0 0 0 1"/>
    <body name="tray" pos="0 0 0.3">
      <joint name="slide" type="slide" axis="1 0 0" range="-0.6 0.6" damping="30"/>
      <geom type="box" size="0.13 0.13 0.015" rgba=".2 .4 .9 1" mass="2"/>
      <geom type="box" pos=" 0.13 0 0.04" size="0.01 0.13 0.04" rgba=".2 .4 .9 1" mass="0.1"/>
      <geom type="box" pos="-0.13 0 0.04" size="0.01 0.13 0.04" rgba=".2 .4 .9 1" mass="0.1"/>
      <geom type="box" pos="0  0.13 0.04" size="0.13 0.01 0.04" rgba=".2 .4 .9 1" mass="0.1"/>
      <geom type="box" pos="0 -0.13 0.04" size="0.13 0.01 0.04" rgba=".2 .4 .9 1" mass="0.1"/>
    </body>
    <body name="ball" pos="{x} 0 {z}">
      <freejoint/>
      <geom type="sphere" size="0.04" rgba=".9 .1 .1 1" mass="0.1" solref="0.02 1.5"/>
    </body>
  </worldbody>
  <actuator><position joint="slide" kp="600" ctrlrange="-0.6 0.6"/></actuator>
</mujoco>
"""


def sample(level, seed):
    rng = random.Random(seed)
    if level == 2:
        return {"x": 0.0, "z": 1.3}
    return {"x": rng.choice((-1, 1)) * rng.uniform(0.25, 0.5), "z": rng.uniform(1.1, 1.6)}


def instruction(params):
    return "Catch the red ball in the blue tray and keep it there until the episode ends."


class Episode:
    def __init__(self, params):
        self.model = mujoco.MjModel.from_xml_string(XML.format(**params))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.substeps = round(SPEC["control_dt_s"] / self.model.opt.timestep)

    def apply(self, action):
        self.data.ctrl[0] = action[0]

    def advance(self):
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)

    def sensors(self):
        return {"tray_x": [float(self.data.qpos[0])], "tray_vx": [float(self.data.qvel[0])]}

    def verdict(self):
        ball, tray = self.data.body("ball").xpos, self.data.body("tray").xpos
        offset, height = abs(ball[0] - tray[0]), ball[2] - tray[2]
        success = bool(offset < 0.1 and 0.0 < height < 0.12)
        return {
            "success": success,
            "reason": "caught" if success else "missed",
            "metrics": {"offset_m": float(offset), "height_m": float(height)},
        }
