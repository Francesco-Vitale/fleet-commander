"""Kinematic MuJoCo backend: no balance or contact dynamics yet.
The base follows velocity commands exactly; a walking policy replaces this later."""
import math

import mujoco
import numpy as np

from . import world
from .messages import Pose2D, VelocityCommand

REACH = 0.6


def _xml() -> str:
    geoms = "".join(
        f'<geom type="box" pos="{x} {y} .5" size="{hx} {hy} .5" rgba=".5 .35 .2 1"/>'
        for x, y, hx, hy in world.SHELVES)
    geoms += "".join(
        f'<geom type="cylinder" pos="{x} {y} .005" size=".5 .005" rgba="0 .7 .3 .6"/>'
        for x, y in world.STATIONS.values())
    boxes = "".join(
        f'<body name="{n}" mocap="true" pos="{x} {y} .15">'
        f'<geom type="box" size=".15 .15 .15" rgba="{c}"/></body>'
        for n, (x, y, c) in world.BOXES.items())
    return f"""<mujoco><worldbody>
      <light pos="0 0 6" dir="0 0 -1"/>
      <geom type="plane" size="5 4 .1" rgba=".85 .85 .85 1"/>
      {geoms}{boxes}
      <body name="robot" mocap="true">
        <geom type="capsule" fromto="0 .1 .08 0 .1 .7" size=".07"/>
        <geom type="capsule" fromto="0 -.1 .08 0 -.1 .7" size=".07"/>
        <geom type="capsule" fromto="0 0 .8 0 0 1.2" size=".16"/>
        <geom type="sphere" pos="0 0 1.5" size=".12"/>
        <geom type="box" pos=".13 0 1.5" size=".02 .08 .03" rgba="0 0 0 1"/>
      </body>
    </worldbody></mujoco>"""


class KinematicRobot:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(_xml())
        self.data = mujoco.MjData(self.model)
        self.x, self.y, self.yaw = world.START
        self.time = 0.0
        self.carrying: str | None = None
        self._cmd = VelocityCommand()
        self._sync()

    def _mocap(self, name: str) -> int:
        return self.model.body(name).mocapid[0]

    def object_xy(self, name: str) -> tuple[float, float]:
        p = self.data.mocap_pos[self._mocap(name)]
        return float(p[0]), float(p[1])

    def pose(self) -> Pose2D:
        return Pose2D(self.x, self.y, self.yaw, self.time)

    def send_velocity(self, cmd: VelocityCommand) -> None:
        self._cmd = cmd

    def step(self, dt: float) -> None:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * self._cmd.vx - s * self._cmd.vy) * dt
        self.y += (s * self._cmd.vx + c * self._cmd.vy) * dt
        self.yaw += self._cmd.wz * dt
        self.time += dt
        self._sync()

    def _sync(self) -> None:
        i = self._mocap("robot")
        self.data.mocap_pos[i] = (self.x, self.y, 0)
        self.data.mocap_quat[i] = (math.cos(self.yaw / 2), 0, 0, math.sin(self.yaw / 2))
        if self.carrying:
            front = (self.x + .35 * math.cos(self.yaw), self.y + .35 * math.sin(self.yaw), 1.0)
            self.data.mocap_pos[self._mocap(self.carrying)] = front
        mujoco.mj_forward(self.model, self.data)

    def pick(self, name: str) -> bool:
        if self.carrying or math.dist((self.x, self.y), self.object_xy(name)) > REACH:
            return False
        self.carrying = name
        self._sync()
        return True

    def place(self, station: str) -> bool:
        goal = world.STATIONS[station]
        if not self.carrying or math.dist((self.x, self.y), goal) > REACH:
            return False
        self.data.mocap_pos[self._mocap(self.carrying)] = np.array([*goal, 0.15])
        self.carrying = None
        self._sync()
        return True
