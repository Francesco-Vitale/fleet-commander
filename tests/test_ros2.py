import math
import subprocess
import sys

import pytest

pytest.importorskip("rclpy", reason="source /opt/ros/jazzy/setup.bash")

from fleet import world                                   # noqa: E402
from fleet.executor import Executor                       # noqa: E402
from fleet.perception import GroundTruthPerception        # noqa: E402
from fleet.planner import RulePlanner                     # noqa: E402
from fleet.walk import WEIGHTS                            # noqa: E402


@pytest.mark.skipif(not WEIGHTS.exists(), reason="run scripts/fetch_g1.sh")
def test_delivery_over_ros2():
    from fleet.ros2_robot import Ros2Robot
    bridge = subprocess.Popen([sys.executable, "-m", "fleet.ros2_bridge"])
    try:
        robot = Ros2Robot()
        perception = GroundTruthPerception(robot)
        tasks = RulePlanner().plan("bring the red box to station b",
                                   set(perception.detect()))
        assert Executor(robot, perception, log=lambda *_: None).run(tasks)
        assert math.dist(robot.object_xy("red_box"), world.STATIONS["station_b"]) < .01
    finally:
        bridge.terminate()
        bridge.wait(timeout=10)
