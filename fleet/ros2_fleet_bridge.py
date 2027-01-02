"""Simulator side for two robots: /r1/..., /r2/... and /objects.

python -m fleet.ros2_fleet_bridge --view
"""
import argparse
import json
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from . import world
from .g1 import REACH
from .messages import VelocityCommand
from .multi import TICK, Fleet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()
    fleet = Fleet()
    rclpy.init()
    node = rclpy.create_node("fleet_sim_bridge")
    last_cmd = {r.name: 0.0 for r in fleet.robots}
    odom_pubs = {}

    def connect(robot):
        def on_cmd(msg):
            last_cmd[robot.name] = fleet.data.time
            robot.send_velocity(VelocityCommand(msg.linear.x, msg.linear.y, msg.angular.z))

        def on_gripper(msg):
            req = json.loads(msg.data)
            box = req["target"]
            if box not in world.BOXES:
                return
            if req["action"] == "pick":
                free = not any(o.carrying == box for o in fleet.robots)
                if free and math.dist(robot.xy, fleet.object_xy(box)) <= REACH:
                    robot.carrying = box
            elif robot.carrying == box and math.dist(robot.xy, (req["x"], req["y"])) <= REACH + .2:
                fleet.move_object(box, req["x"], req["y"], .15)
                robot.carrying = None

        node.create_subscription(Twist, f"/{robot.name}/cmd_vel", on_cmd, 1)
        node.create_subscription(String, f"/{robot.name}/gripper", on_gripper, 10)
        odom_pubs[robot.name] = node.create_publisher(Odometry, f"/{robot.name}/odom", 1)

    for r in fleet.robots:
        connect(r)
    objects_pub = node.create_publisher(String, "/objects", 1)

    viewer = None
    if args.view:
        import mujoco.viewer
        fleet.model.light_castshadow[:] = 0
        fleet.model.mat_reflectance[:] = 0
        fleet.model.vis.quality.offsamples = 0
        viewer = mujoco.viewer.launch_passive(fleet.model, fleet.data)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 13, 90, -60

    def tick():
        for r in fleet.robots:
            if fleet.data.time - last_cmd[r.name] > 0.5:      # watchdog
                r.send_velocity(VelocityCommand())
        fleet.step()
        for r in fleet.robots:
            p, odom = r.pose(), Odometry()
            odom.header.frame_id, odom.child_frame_id = "map", f"{r.name}/base"
            odom.header.stamp.sec = int(p.stamp)
            odom.header.stamp.nanosec = int((p.stamp % 1) * 1e9)
            odom.pose.pose.position.x, odom.pose.pose.position.y = p.x, p.y
            odom.pose.pose.position.z = float(r.data.qpos[2])
            odom.pose.pose.orientation.z = math.sin(p.yaw / 2)
            odom.pose.pose.orientation.w = math.cos(p.yaw / 2)
            odom_pubs[r.name].publish(odom)
        objects_pub.publish(String(data=json.dumps(
            {n: fleet.object_xy(n) for n in world.BOXES})))
        if viewer:
            viewer.sync()

    node.create_timer(TICK, tick)
    print("fleet bridge running, Ctrl+C to stop", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if viewer:
            viewer.close()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
