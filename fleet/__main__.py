"""python -m fleet "bring the red box to station b" [--view]"""
import argparse
import time

from .executor import DT, Executor
from .perception import GroundTruthPerception
from .llm_planner import LLMPlanner
from .hybrid_planner import HybridPlanner
from .planner import RulePlanner
from .sim import KinematicRobot

# Add new backends here; the rest of the code does not change.
ROBOTS = {"kinematic": KinematicRobot}
PLANNERS = {"rules": RulePlanner, "llm": LLMPlanner, "hybrid": HybridPlanner}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", help="omit for an interactive prompt")
    ap.add_argument("--view", action="store_true", help="open the 3D viewer")
    ap.add_argument("--robot", choices=ROBOTS, default="kinematic")
    ap.add_argument("--planner", choices=PLANNERS, default="rules")
    args = ap.parse_args()

    robot = ROBOTS[args.robot]()
    perception = GroundTruthPerception(robot)
    planner = PLANNERS[args.planner]()

    viewer = None
    if args.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)

    def on_step():
        if viewer:
            viewer.sync()
            time.sleep(DT)

    executor = Executor(robot, perception, on_step)
    command = args.command
    try:
        while True:
            text = command or input("command (or 'quit')> ")
            if text in ("quit", "exit"):
                break
            try:
                ok = executor.run(planner.plan(text, set(perception.detect())))
                print(f"{'done' if ok else 'failed'} at t={robot.time:.1f} s (sim)")
            except (ValueError, RuntimeError) as e:
                print(e)
            if command:
                while viewer and viewer.is_running():   # wait until you close the window
                    time.sleep(0.1)
                break
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    main()
