"""Announces a mission to the agents and waits until the boxes have arrived.

python -m fleet.ros2_mission "bring the red box to station b then bring the blue box to station a"
"""
import argparse
import json
import math
import time

import rclpy
from std_msgs.msg import String

from . import world
from .__main__ import PLANNERS
from .multi import jobs_from


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--planner", choices=PLANNERS, default="rules")
    ap.add_argument("--timeout", type=float, default=240.0)
    a = ap.parse_args()
    try:
        tasks = PLANNERS[a.planner]().plan(a.command, set(world.BOXES) | set(world.STATIONS))
    except (ValueError, RuntimeError) as e:
        raise SystemExit(str(e))
    jobs = jobs_from(tasks)
    boxes = [j[0].target for j in jobs if len(j) == 4]
    if len(boxes) != len(jobs) or len(boxes) != len(set(boxes)):
        raise SystemExit("The auction handles one delivery per box, no plain visits.")

    rclpy.init()
    node = rclpy.create_node("fleet_mission")
    objects = {}
    node.create_subscription(String, "/objects",
                             lambda m: objects.update(json.loads(m.data)), 1)
    pub = node.create_publisher(String, "/fleet/mission", 1)
    message = String(data=json.dumps([[[t.action, t.target] for t in j] for j in jobs]))

    def delivered():
        return objects and all(
            math.dist(objects[j[0].target], world.STATIONS[j[2].target]) < .3 for j in jobs)

    start, sent = time.monotonic(), 0.0
    while not delivered() and time.monotonic() - start < a.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() - sent > 1:
            pub.publish(message)
            sent = time.monotonic()
    ok = delivered()
    print(f"{'delivered' if ok else 'timed out'} after {time.monotonic() - start:.0f} s")
    rclpy.try_shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
