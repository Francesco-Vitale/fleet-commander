import math

from .messages import Task, VelocityCommand
from .navigation import MARGIN, follow, plan_path

DT = 0.05          # 20 Hz control loop
ARRIVE = 0.4


class Executor:
    def __init__(self, robot, perception, on_step=lambda: None, log=print):
        self.robot, self.perception, self.on_step, self.log = robot, perception, on_step, log

    def run(self, tasks: list[Task]) -> bool:
        for task in tasks:
            self.log(f"[{task.robot_id}] {task.action} {task.target}")
            if task.action == "goto":
                ok = self._goto(task.target)
            else:
                ok = getattr(self.robot, task.action)(task.target)
            if not ok:
                self.log("  failed, mission aborted")
                return False
        return True

    def _goto(self, target: str, timeout: float = 120.0) -> bool:
        goal = self.perception.detect()[target]
        # Each robot may bring its own path margin, lookahead and speed limits.
        nav = dict(getattr(self.robot, "nav", {}))
        margin, lookahead = nav.pop("margin", MARGIN), nav.pop("lookahead", 0.15)
        pose = self.robot.pose()
        deadline, replan_at, path, i = pose.stamp + timeout, pose.stamp, None, 0
        while pose.stamp < deadline and not getattr(self.robot, "fallen", False):
            if math.dist((pose.x, pose.y), (goal.x, goal.y)) <= ARRIVE:
                self._stop()
                return True
            if pose.stamp >= replan_at:          # a walking robot drifts
                replan_at = pose.stamp + 1.0
                try:
                    path, i = plan_path((pose.x, pose.y), (goal.x, goal.y), margin), 0
                except RuntimeError:
                    if path is None:
                        raise
            while i < len(path) - 1 and math.dist((pose.x, pose.y), path[i]) < lookahead:
                i += 1
            self.robot.send_velocity(follow(pose, path[i], **nav))
            self.robot.step(DT)
            self.on_step()
            pose = self.robot.pose()
        self._stop()
        return False

    def _stop(self, settle: float = 0.5) -> None:
        self.robot.send_velocity(VelocityCommand())
        for _ in range(round(settle / DT)):
            self.robot.step(DT)
            self.on_step()
