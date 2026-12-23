import math

from .messages import Task, VelocityCommand
from .navigation import follow, plan_path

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
        pose = self.robot.pose()
        path = plan_path((pose.x, pose.y), (goal.x, goal.y))
        deadline = pose.stamp + timeout
        i = 0
        while pose.stamp < deadline:
            if math.dist((pose.x, pose.y), (goal.x, goal.y)) <= ARRIVE:
                self.robot.send_velocity(VelocityCommand())
                return True
            while i < len(path) - 1 and math.dist((pose.x, pose.y), path[i]) < 0.15:
                i += 1
            self.robot.send_velocity(follow(pose, path[i]))
            self.robot.step(DT)
            self.on_step()
            pose = self.robot.pose()
        self.robot.send_velocity(VelocityCommand())
        return False
