"""The G1 inside the warehouse, with the same interface as KinematicRobot.
Walking is physical; picking up and carrying boxes is still a simulator shortcut."""
import math

import mujoco

from . import world
from .walk import SCENE, G1Walker

REACH = 0.6


def warehouse_spec(scene=SCENE) -> mujoco.MjSpec:
    if not SCENE.exists():
        raise FileNotFoundError("Run: bash scripts/fetch_g1.sh")
    spec = mujoco.MjSpec.from_file(str(scene))
    add = spec.worldbody
    for n, (x, y, hx, hy) in enumerate(world.SHELVES):       # solid obstacles
        add.add_geom(name=f"shelf{n}", type=mujoco.mjtGeom.mjGEOM_BOX,
                     pos=[x, y, .5], size=[hx, hy, .5], rgba=[.5, .35, .2, 1])
    for x, y in world.STATIONS.values():
        add.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, .005],
                     size=[.5, .005, 0], rgba=[0, .7, .3, .6], contype=0, conaffinity=0)
    for name, (x, y, colour) in world.BOXES.items():
        body = add.add_body(name=name, mocap=True, pos=[x, y, .15])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.15, .15, .15],
                      rgba=[float(c) for c in colour.split()], contype=0, conaffinity=0)
    return spec


class G1Robot(G1Walker):
    # Path following tuned for a walker: wider margin, gentler turns.
    nav = {"margin": 0.45, "lookahead": 0.3, "speed": 0.5, "turn": 1.0,
           "gain": 2.0, "aligned": 0.5}

    def __init__(self):
        super().__init__(warehouse_spec().compile())
        x, y, yaw = world.START
        self.data.qpos[:2] = x, y
        self.data.qpos[3:7] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
        self.carrying: str | None = None
        mujoco.mj_forward(self.model, self.data)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def _mocap(self, name: str) -> int:
        return self.model.body(name).mocapid[0]

    def object_xy(self, name: str) -> tuple[float, float]:
        p = self.data.mocap_pos[self._mocap(name)]
        return float(p[0]), float(p[1])

    def step(self, dt: float) -> None:
        super().step(dt)
        if self.carrying:
            p = self.pose()
            self.data.mocap_pos[self._mocap(self.carrying)] = (
                p.x + .35 * math.cos(p.yaw), p.y + .35 * math.sin(p.yaw), .9)

    def _near(self, xy) -> bool:
        p = self.pose()
        return math.dist((p.x, p.y), xy) <= REACH

    def pick(self, name: str) -> bool:
        if self.fallen or self.carrying or not self._near(self.object_xy(name)):
            return False
        self.carrying = name
        return True

    def place(self, station: str) -> bool:
        goal = world.STATIONS[station]
        if self.fallen or not self.carrying or not self._near(goal):
            return False
        self.data.mocap_pos[self._mocap(self.carrying)] = (*goal, .15)
        self.carrying = None
        mujoco.mj_forward(self.model, self.data)
        return True
