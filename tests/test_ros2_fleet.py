import os
import subprocess
import sys

import pytest

pytest.importorskip("rclpy", reason="source /opt/ros/jazzy/setup.bash")

from fleet.walk import WEIGHTS  # noqa: E402


@pytest.mark.skipif(not WEIGHTS.exists(), reason="run scripts/fetch_g1.sh")
def test_two_agents_deliver_with_message_loss():
    env = dict(os.environ, ROS_DOMAIN_ID="77")      # keep clear of a running demo

    def start(*args):
        return subprocess.Popen([sys.executable, "-m", *args], env=env)

    processes = [start("fleet.ros2_fleet_bridge"),
                 start("fleet.ros2_agent", "r1", "--loss", "0.3"),
                 start("fleet.ros2_agent", "r2", "--loss", "0.3")]
    try:
        mission = start("fleet.ros2_mission",
                        "bring the red box to station a then bring the blue box to station b")
        assert mission.wait(timeout=260) == 0
    finally:
        for p in processes:
            p.terminate()
            p.wait(timeout=10)
