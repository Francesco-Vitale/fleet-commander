"""G1 walking on its own, with physics.
python -m fleet.walk --vx 0.5 --wz 0.3 --view

Observation layout and gains follow unitree_rl_gym/deploy/deploy_mujoco (BSD-3)."""
import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from .messages import Pose2D, VelocityCommand
from .policy import G1Policy

ASSETS = Path(__file__).parent.parent / "third_party" / "unitree_rl_gym"
SCENE = ASSETS / "resources/robots/g1_description/scene.xml"
WEIGHTS = ASSETS / "deploy/pre_train/g1/motion.pt"

DT, DECIMATION = 0.002, 10                       # physics 500 Hz, policy 50 Hz
KP = np.array([100, 100, 100, 150, 40, 40] * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, float)
DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, float)
CMD_SCALE = np.array([2.0, 2.0, 0.25])
ACTION_SCALE, PERIOD = 0.25, 0.8


class G1Walker:
    def __init__(self):
        if not WEIGHTS.exists():
            raise FileNotFoundError("Run: bash scripts/fetch_g1.sh")
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)
        self.policy = G1Policy(WEIGHTS)
        self.action = np.zeros(12)
        self.target = DEFAULT.copy()
        self.cmd = np.zeros(3)
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)

    def send_velocity(self, c: VelocityCommand) -> None:
        self.cmd = np.array([c.vx, c.vy, c.wz])

    def pose(self) -> Pose2D:
        x, y = self.data.qpos[:2]
        w, qx, qy, qz = self.data.qpos[3:7]
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return Pose2D(float(x), float(y), yaw, float(self.data.time))

    @property
    def fallen(self) -> bool:
        return self.data.qpos[2] < 0.5

    def step(self, dt: float) -> None:
        for _ in range(round(dt / DT)):
            d = self.data
            d.ctrl[:] = (self.target - d.qpos[7:]) * KP - d.qvel[6:] * KD
            mujoco.mj_step(self.model, d)
            self.steps += 1
            if self.steps % DECIMATION == 0:
                self._infer()

    def _infer(self) -> None:
        d = self.data
        w, x, y, z = d.qpos[3:7]
        gravity = [2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
        phase = 2 * math.pi * ((self.steps * DT) % PERIOD) / PERIOD
        obs = np.concatenate([
            d.qvel[3:6] * 0.25, gravity, self.cmd * CMD_SCALE,
            d.qpos[7:] - DEFAULT, d.qvel[6:] * 0.05, self.action,
            [math.sin(phase), math.cos(phase)]]).astype(np.float32)
        self.action = self.policy(obs)
        self.target = self.action * ACTION_SCALE + DEFAULT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vx", type=float, default=0.5, help="forward, m/s")
    ap.add_argument("--vy", type=float, default=0.0, help="left, m/s")
    ap.add_argument("--wz", type=float, default=0.0, help="turn left, rad/s")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args()

    robot = G1Walker()
    robot.send_velocity(VelocityCommand(a.vx, a.vy, a.wz))
    viewer = None
    if a.view:
        import mujoco.viewer
        
        # beginning of the temp fix to make graphics faster
        robot.model.light_castshadow[:] = 0       # no shadows
        robot.model.mat_reflectance[:] = 0        # no floor reflection
        robot.model.vis.quality.offsamples = 0    # no anti-aliasing
        # end of the temp fix to make graphics faster
        
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = robot.model.body("pelvis").id
        viewer.cam.distance = 4.0

    wall = time.perf_counter()
    while robot.data.time < a.seconds and not robot.fallen:
        start = time.perf_counter()
        robot.step(0.02)
        if viewer:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(max(0.0, 0.02 - (time.perf_counter() - start)))
    p = robot.pose()
    print(f"sim {p.stamp:.1f} s in {time.perf_counter() - wall:.1f} s wall | "
          f"x={p.x:.2f} y={p.y:.2f} yaw={p.yaw:.2f} | {'FELL' if robot.fallen else 'upright'}")
    if viewer:
        while viewer.is_running():
            time.sleep(0.1)
        viewer.close()


if __name__ == "__main__":
    main()
