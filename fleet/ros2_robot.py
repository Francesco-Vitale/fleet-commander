"""The mission side: a Robot that exists only as ROS 2 topics."""
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String

from .g1 import G1Robot
from .messages import Pose2D, VelocityCommand

TIMEOUT = 5.0


class Ros2Robot:
    nav = G1Robot.nav

    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("fleet_mission")
        self._odom, self._objects, self._results = None, {}, {}
        self.node.create_subscription(Odometry, "/r1/odom", self._on_odom, 1)
        self.node.create_subscription(String, "/objects", self._on_objects, 1)
        self.node.create_subscription(String, "/r1/gripper_result", self._on_result, 10)
        self._cmd_pub = self.node.create_publisher(Twist, "/r1/cmd_vel", 1)
        self._grip_pub = self.node.create_publisher(String, "/r1/gripper", 10)
        self._wait(lambda: self._odom and self._objects
                   and self._grip_pub.get_subscription_count(),
                   "no robot found: is 'python -m fleet.ros2_bridge' running?")

    def _on_odom(self, msg):
        self._odom = msg

    def _on_objects(self, msg):
        self._objects = json.loads(msg.data)

    def _on_result(self, msg):
        result = json.loads(msg.data)
        self._results[result["id"]] = result["ok"]

    def _drain(self):
        for _ in range(10):
            rclpy.spin_once(self.node, timeout_sec=0)

    def _wait(self, done, error: str):
        deadline = time.monotonic() + TIMEOUT
        while not done():
            if time.monotonic() > deadline:
                raise RuntimeError(error)
            rclpy.spin_once(self.node, timeout_sec=0.05)

    @property
    def time(self) -> float:
        s = self._odom.header.stamp
        return s.sec + s.nanosec * 1e-9

    @property
    def fallen(self) -> bool:
        return self._odom.pose.pose.position.z < 0.5

    def pose(self) -> Pose2D:
        self._drain()
        p, q = self._odom.pose.pose.position, self._odom.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return Pose2D(p.x, p.y, yaw, self.time)

    def send_velocity(self, cmd: VelocityCommand) -> None:
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = float(cmd.vx), float(cmd.vy), float(cmd.wz)
        self._cmd_pub.publish(msg)

    def step(self, dt: float) -> None:
        """Wait until the robot's clock has advanced by dt."""
        self._drain()
        target = self.time + dt - 1e-6
        self._wait(lambda: self.time >= target, "lost contact with the robot")

    def object_xy(self, name: str) -> tuple[float, float]:
        self._drain()
        return tuple(self._objects[name])

    def _gripper(self, action: str, target: str) -> bool:
        key = time.time_ns()
        self._grip_pub.publish(String(data=json.dumps(
            {"id": key, "action": action, "target": target})))
        self._wait(lambda: key in self._results, "no answer from the gripper")
        self.step(0.2)                  # let /objects catch up with the action
        return self._results.pop(key)

    def pick(self, name: str) -> bool:
        return self._gripper("pick", name)

    def place(self, station: str) -> bool:
        return self._gripper("place", station)
