"""Several G1s in one warehouse.

python -m fleet.multi "bring the red box to station b then bring the blue box to station a" --view

Deliveries run in PARALLEL, so the order implied by "then" is not kept."""
import argparse
import itertools
import math
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from . import world
from .g1 import REACH, G1Robot, warehouse_spec
from .messages import Task, VelocityCommand
from .navigation import follow, plan_path
from .walk import ASSETS, DECIMATION, DT, DEFAULT, KD, KP, WEIGHTS, G1Walker
from .policy import G1Policy

TICK = 0.05
HOMES = [(-4.0, 0.0), (4.0, 0.0)]
YIELD, AVOID, STATION_ZONE = 1.1, 0.8, 1.9


class Member(G1Walker):
    """One robot: reuses G1Walker on a slice of the shared simulation."""
    def __init__(self, name, model, data, home):
        self.name, self.home, self.world_data = name, home, data
        j = model.joint(f"{name}_floating_base_joint")
        q, v = int(j.qposadr[0]), int(j.dofadr[0])
        a = next(i for i in range(model.nu) if model.actuator(i).name.startswith(name + "_"))
        self.data = SimpleNamespace(qpos=data.qpos[q:q + 19], qvel=data.qvel[v:v + 18],
                                    ctrl=data.ctrl[a:a + 12], time=0.0)
        self.data.qpos[:2] = home
        yaw = 0.0 if home[0] < 0 else math.pi
        self.data.qpos[3:7] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
        self.policy = G1Policy(WEIGHTS)
        self.action, self.target = np.zeros(12), DEFAULT.copy()
        self.cmd, self.steps = np.zeros(3), 0
        self.carrying = None

    def control(self):
        self.data.ctrl[:] = (self.target - self.data.qpos[7:]) * KP - self.data.qvel[6:] * KD

    def after_step(self):
        self.data.time = self.world_data.time
        self.steps += 1
        if self.steps % DECIMATION == 0:
            self._infer()

    @property
    def xy(self):
        return float(self.data.qpos[0]), float(self.data.qpos[1])


class Fleet:
    def __init__(self, size: int = 2):
        base = ASSETS / "resources/robots/g1_description"
        spec = warehouse_spec(base / "scene.xml")
        # scene.xml already holds one robot: remove it, then attach named copies.
        spec.delete(spec.body("pelvis"))
        for a in list(spec.actuators):
            spec.delete(a)
        for s in list(spec.sensors):
            spec.delete(s)
        for n in range(size):
            child = mujoco.MjSpec.from_file(str(base / "g1_12dof.xml"))
            for geom in list(child.worldbody.geoms):
                child.delete(geom)                      # no second floor
            spec.attach(child, prefix=f"r{n + 1}_", frame=spec.worldbody.add_frame())
        self.model = spec.compile()
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)
        self.robots = [Member(f"r{n + 1}", self.model, self.data, HOMES[n]) for n in range(size)]
        mujoco.mj_forward(self.model, self.data)

    def object_xy(self, name):
        p = self.data.mocap_pos[self.model.body(name).mocapid[0]]
        return float(p[0]), float(p[1])

    def move_object(self, name, x, y, z):
        self.data.mocap_pos[self.model.body(name).mocapid[0]] = (x, y, z)

    def step(self):
        for _ in range(round(TICK / DT)):
            for r in self.robots:
                r.control()
            mujoco.mj_step(self.model, self.data)
            for r in self.robots:
                r.after_step()
        for r in self.robots:
            if r.carrying:
                p = r.pose()
                self.move_object(r.carrying, p.x + .35 * math.cos(p.yaw),
                                 p.y + .35 * math.sin(p.yaw), .9)


def jobs_from(tasks: list[Task]) -> list[list[Task]]:
    """Group the planner's flat list into whole deliveries and single visits."""
    jobs, i = [], 0
    while i < len(tasks):
        n = 4 if i + 1 < len(tasks) and tasks[i + 1].action == "pick" else 1
        jobs.append(tasks[i:i + n])
        i += n
    return jobs


def _length(a, b):
    path = plan_path(a, b)
    return sum(math.dist(p, q) for p, q in zip(path, path[1:]))


def allocate(fleet: Fleet, jobs, strategy="makespan") -> list[list]:
    """'fixed': job i goes to robot i. 'makespan': try every assignment and order,
    keep the one whose longest route is shortest (fine for a handful of jobs)."""
    n = len(fleet.robots)
    if strategy == "fixed":
        return [jobs[i::n] for i in range(n)]

    def place(name):
        return world.STATIONS.get(name) or fleet.object_xy(name)

    def route(robot, queue):
        at, total = robot.xy, 0.0
        for job in queue:
            for t in job:
                if t.action == "goto":
                    total, at = total + _length(at, place(t.target)), place(t.target)
        return total

    best, best_cost = None, (math.inf, math.inf)
    for order in itertools.permutations(range(len(jobs))):
        for owners in itertools.product(range(n), repeat=len(jobs)):
            queues = [[jobs[j] for j in order if owners[j] == r] for r in range(n)]
            lengths = [route(robot, q) for robot, q in zip(fleet.robots, queues)]
            if (max(lengths), sum(lengths)) < best_cost:
                best, best_cost = queues, (max(lengths), sum(lengths))
    return best


class Coordinator:
    def __init__(self, fleet: Fleet, log=print):
        self.fleet, self.log = fleet, log
        self.station_owner: dict[str, Member] = {}

    def _others(self, me):
        return [r for r in self.fleet.robots if r is not me]

    def _holds(self, r) -> bool:
        return any(o is r and math.dist(r.xy, world.STATIONS[s]) < STATION_ZONE
                   for s, o in self.station_owner.items())

    def _must_wait(self, me, station) -> bool:
        """One robot at a time near each station."""
        if station not in world.STATIONS:
            return False
        if math.dist(me.xy, world.STATIONS[station]) >= STATION_ZONE:
            return False
        owner = self.station_owner.get(station)
        if owner not in (None, me) and math.dist(owner.xy, world.STATIONS[station]) < STATION_ZONE:
            return True
        self.station_owner[station] = me
        return False

    def _yield_to(self, me) -> bool:
        """Stop for a close robot ahead that has right of way: a station holder
        first, otherwise the lower number."""
        def rank(r):
            return (not self._holds(r), self.fleet.robots.index(r))

        p = me.pose()
        for other in self._others(me):
            dx, dy = other.xy[0] - p.x, other.xy[1] - p.y
            if (rank(other) < rank(me) and math.hypot(dx, dy) < YIELD
                    and dx * math.cos(p.yaw) + dy * math.sin(p.yaw) > 0):
                return True
        return False

    def goto(self, me, target, goal):
        """A generator: sets one velocity command per tick until arrival."""
        nav = dict(G1Robot.nav)
        margin, lookahead = nav.pop("margin"), nav.pop("lookahead")
        path, i, replan, deadline = None, 0, 0.0, self.fleet.data.time + 180
        while math.dist(me.xy, goal) > 0.4:
            now = self.fleet.data.time
            if now > deadline or me.fallen:
                raise RuntimeError(f"{me.name} could not reach {target}")
            if now >= replan:
                replan = now + 0.5
                avoid = [(*o.xy, AVOID) for o in self._others(me)]
                try:
                    path, i = plan_path(me.xy, goal, margin, avoid), 0
                except RuntimeError:
                    path = path or plan_path(me.xy, goal, margin)
            while i < len(path) - 1 and math.dist(me.xy, path[i]) < lookahead:
                i += 1
            if self._must_wait(me, target) or self._yield_to(me):
                me.send_velocity(VelocityCommand())
            else:
                me.send_velocity(follow(me.pose(), path[i], **nav))
            yield
        me.send_velocity(VelocityCommand())

    def worker(self, me, queue):
        for job in queue:
            yield from self.worker_steps(me, job)
        if queue:                       # free the station for the others
            yield from self.goto(me, "home", me.home)

    def worker_steps(self, me, job):
        for task in job:
            self.log(f"[{me.name}] {task.action} {task.target}")
            if task.action == "goto":
                goal = world.STATIONS.get(task.target) or self.fleet.object_xy(task.target)
                yield from self.goto(me, task.target, goal)
            elif task.action == "pick":
                if math.dist(me.xy, self.fleet.object_xy(task.target)) > REACH:
                    raise RuntimeError(f"{me.name} cannot reach {task.target}")
                me.carrying = task.target
            else:
                x, y = world.STATIONS[task.target]
                side = .18 if me.carrying == "red_box" else -.18
                self.fleet.move_object(me.carrying, x, y + side, .15)
                me.carrying = None

    def run(self, queues, on_tick=lambda: None) -> None:
        active = {r: self.worker(r, q) for r, q in zip(self.fleet.robots, queues)}
        while active:
            for robot, gen in list(active.items()):
                if next(gen, "done") == "done":
                    del active[robot]
            self.fleet.step()
            on_tick()


def main() -> None:
    from .__main__ import PLANNERS

    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--planner", choices=PLANNERS, default="rules")
    ap.add_argument("--allocator", choices=["makespan", "fixed"], default="makespan")
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args()

    fleet = Fleet()
    print("planning...", flush=True)
    try:
        tasks = PLANNERS[a.planner]().plan(a.command, set(world.BOXES) | set(world.STATIONS))
    except (ValueError, RuntimeError) as e:
        raise SystemExit(str(e))
    jobs = jobs_from(tasks)
    boxes = [j[0].target for j in jobs if len(j) == 4]
    if len(boxes) != len(set(boxes)):
        raise SystemExit("Moving the same box twice needs ordering, not supported yet.")
    queues = allocate(fleet, jobs, a.allocator)

    viewer, on_tick = None, lambda: None
    if a.view:
        import mujoco.viewer
        fleet.model.light_castshadow[:] = 0
        fleet.model.mat_reflectance[:] = 0
        fleet.model.vis.quality.offsamples = 0
        viewer = mujoco.viewer.launch_passive(fleet.model, fleet.data)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 13, 90, -60

        def on_tick():
            viewer.sync()
            time.sleep(TICK * 0.8)

    try:
        Coordinator(fleet).run(queues, on_tick)
        print(f"done at t={fleet.data.time:.1f} s (sim)")
    except RuntimeError as e:
        print(e)
    if viewer:
        while viewer.is_running():
            time.sleep(0.1)
        viewer.close()


if __name__ == "__main__":
    main()
