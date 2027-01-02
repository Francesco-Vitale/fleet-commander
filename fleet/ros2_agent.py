"""One robot's brain. It knows itself through /rN/odom and its peer only through
/fleet/state messages, which --loss drops at random.

python -m fleet.ros2_agent r1 --loss 0.5
"""
import argparse
import json
import math
import random
import time
from types import SimpleNamespace

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from .auction import SEND_EVERY, AuctionCoordinator
from .messages import Pose2D, Task
from .multi import HOMES, TICK

NAMES = ["r1", "r2"]


class Me:
    def __init__(self, name, node):
        self.name, self.home = name, HOMES[NAMES.index(name)]
        self.odom, self._carrying = None, None
        self.cmd_pub = node.create_publisher(Twist, f"/{name}/cmd_vel", 1)
        self.grip_pub = node.create_publisher(String, f"/{name}/gripper", 10)
        node.create_subscription(Odometry, f"/{name}/odom", self._on_odom, 1)

    def _on_odom(self, msg):
        self.odom = msg

    @property
    def time(self):
        return self.odom.header.stamp.sec + self.odom.header.stamp.nanosec * 1e-9

    @property
    def xy(self):
        p = self.odom.pose.pose.position
        return p.x, p.y

    @property
    def fallen(self):
        return self.odom.pose.pose.position.z < 0.5

    def pose(self):
        q = self.odom.pose.pose.orientation
        return Pose2D(*self.xy, 2 * math.atan2(q.z, q.w), self.time)

    def send_velocity(self, c):
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = float(c.vx), float(c.vy), float(c.wz)
        self.cmd_pub.publish(msg)

    def grip(self, **request):
        self.grip_pub.publish(String(data=json.dumps(request)))

    @property
    def carrying(self):
        return self._carrying

    @carrying.setter
    def carrying(self, box):
        if box:
            self.grip(action="pick", target=box)
        self._carrying = box


class RemoteFleet:
    """What the coordinator needs to know, built only from topics."""
    def __init__(self, me, peer):
        self.me, self.objects = me, {}
        self.robots = sorted([me, peer], key=lambda r: r.name)
        self.data = SimpleNamespace(time=0.0)

    def object_xy(self, name):
        return tuple(self.objects[name])

    def move_object(self, box, x, y, z):       # the coordinator is placing a box
        self.me.grip(action="place", target=box, x=x, y=y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=NAMES)
    ap.add_argument("--loss", type=float, default=0.0)
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node(f"agent_{args.name}")
    me = Me(args.name, node)
    peer = SimpleNamespace(name=NAMES[1 - NAMES.index(args.name)],
                           xy=(100.0, 100.0), carrying=None)
    fleet = RemoteFleet(me, peer)
    rng, jobs, brain = random.Random(), [], None

    def on_objects(msg):
        fleet.objects = json.loads(msg.data)

    def on_mission(msg):
        if not jobs:
            jobs.extend([Task(a, t) for a, t in job] for job in json.loads(msg.data))

    def on_state(msg):
        s = json.loads(msg.data)
        if s["name"] != peer.name or brain is None or rng.random() < args.loss:
            return
        peer.xy, peer.carrying = tuple(s["xy"]), s["carrying"]
        claim = tuple(s["claim"]) if s["claim"] else None
        brain.agents[me.name].receive((peer.name, claim, set(s["done"])), fleet.data.time)
        for station in s["stations"]:           # tie: the lower name wins
            if brain.station_owner.get(station) is not me or peer.name < me.name:
                brain.station_owner[station] = peer

    node.create_subscription(String, "/objects", on_objects, 1)
    node.create_subscription(String, "/fleet/mission", on_mission, 1)
    node.create_subscription(String, "/fleet/state", on_state, 10)
    state_pub = node.create_publisher(String, "/fleet/state", 10)

    print(f"{me.name} waiting for the robot and a mission", flush=True)
    try:
        while not (me.odom and fleet.objects and jobs):
            rclpy.spin_once(node, timeout_sec=0.1)
        brain = AuctionCoordinator(fleet, jobs, log=lambda m: print(m, flush=True))
        worker = brain.agent_worker(me)
        tick, last, idle_since = 0, me.time, None
        while idle_since is None or time.monotonic() - idle_since < 5:
            rclpy.spin_once(node, timeout_sec=0.01)
            if me.time - last < TICK - 1e-6:
                continue
            last = fleet.data.time = me.time
            tick += 1
            if tick > 20 and idle_since is None:       # first listen for a second
                if next(worker, "done") == "done":
                    idle_since = time.monotonic()
            if tick % SEND_EVERY == 0:
                a = brain.agents[me.name]
                state_pub.publish(String(data=json.dumps({
                    "name": me.name, "xy": me.xy, "carrying": me.carrying,
                    "claim": a.claim, "done": sorted(a.done),
                    "stations": [s for s, o in brain.station_owner.items() if o is me]})))
        print(f"{me.name} finished")
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
