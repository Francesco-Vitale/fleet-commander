"""The simulator side of the ROS 2 boundary. On hardware, the robot's drivers
replace this node and provide the same topics.

python -m fleet.ros2_bridge --view

  in   /r1/cmd_vel  geometry_msgs/Twist    body-frame velocity
  in   /r1/gripper  std_msgs/String        JSON {"id", "action", "target"}
  out  /r1/odom     nav_msgs/Odometry      pose in the 'map' frame, sim time
  out  /r1/gripper_result  std_msgs/String JSON {"id", "ok"}
  out  /objects     std_msgs/String        JSON {name: [x, y]}
"""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from . import world
from .g1 import G1Robot
from .messages import VelocityCommand

PERIOD = 0.02
WATCHDOG = 0.5     # stop if no command arrives for this long (seconds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    robot = G1Robot()
    rclpy.init()
    node = rclpy.create_node("g1_sim_bridge")
    last_cmd = 0.0

    def on_cmd(msg: Twist):
        nonlocal last_cmd
        last_cmd = time.monotonic()
        robot.send_velocity(VelocityCommand(msg.linear.x, msg.linear.y, msg.angular.z))

    def on_gripper(msg: String):
        req = json.loads(msg.data)
        ok = False
        if req["action"] == "pick" and req["target"] in world.BOXES:
            ok = robot.pick(req["target"])
        elif req["action"] == "place" and req["target"] in world.STATIONS:
            ok = robot.place(req["target"])
        result_pub.publish(String(data=json.dumps({"id": req["id"], "ok": ok})))

    node.create_subscription(Twist, "/r1/cmd_vel", on_cmd, 1)
    node.create_subscription(String, "/r1/gripper", on_gripper, 10)
    odom_pub = node.create_publisher(Odometry, "/r1/odom", 1)
    result_pub = node.create_publisher(String, "/r1/gripper_result", 10)
    objects_pub = node.create_publisher(String, "/objects", 1)

    viewer = None
    if args.view:
        import mujoco.viewer
        robot.model.light_castshadow[:] = 0
        robot.model.mat_reflectance[:] = 0
        robot.model.vis.quality.offsamples = 0
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        viewer.cam.lookat[:] = (0, 0, 0)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 13, 90, -60

    def tick():
        if time.monotonic() - last_cmd > WATCHDOG:
            robot.send_velocity(VelocityCommand())
        robot.step(PERIOD)
        p = robot.pose()
        odom = Odometry()
        odom.header.frame_id, odom.child_frame_id = "map", "r1/base"
        odom.header.stamp.sec = int(p.stamp)
        odom.header.stamp.nanosec = int((p.stamp % 1) * 1e9)
        odom.pose.pose.position.x, odom.pose.pose.position.y = p.x, p.y
        odom.pose.pose.position.z = float(robot.data.qpos[2])
        odom.pose.pose.orientation.z = math.sin(p.yaw / 2)
        odom.pose.pose.orientation.w = math.cos(p.yaw / 2)
        odom_pub.publish(odom)
        objects_pub.publish(String(data=json.dumps(
            {n: robot.object_xy(n) for n in world.BOXES})))
        if viewer:
            viewer.sync()

    node.create_timer(PERIOD, tick)
    print("bridge running, Ctrl+C to stop", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if viewer:
            viewer.close()
            time.sleep(1.0)      # let the viewer thread finish
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
