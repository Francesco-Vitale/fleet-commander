"""python -m fleet "bring the red box to station b" [--view]"""
import argparse
import time

from .executor import DT, Executor
from .g1 import G1Robot
from .perception import GroundTruthPerception
from .llm_planner import LLMPlanner
from .hybrid_planner import HybridPlanner
from .planner import RulePlanner
from .sim import KinematicRobot

# Add new backends here; the rest of the code does not change.
def _ros2_robot():                      # imported late: needs a sourced ROS 2
    from .ros2_robot import Ros2Robot
    return Ros2Robot()


ROBOTS = {"kinematic": KinematicRobot, "g1": G1Robot, "ros2": _ros2_robot}
PLANNERS = {"rules": RulePlanner, "llm": LLMPlanner, "hybrid": HybridPlanner}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", help="omit for an interactive prompt")
    ap.add_argument("--view", action="store_true", help="open the 3D viewer")
    ap.add_argument("--robot", choices=ROBOTS, default="kinematic")
    ap.add_argument("--planner", choices=PLANNERS, default="rules")
    args = ap.parse_args()

    if args.view and args.robot == "ros2":
        ap.error("with --robot ros2, put --view on the bridge instead")
    try:
        robot = ROBOTS[args.robot]()
    except RuntimeError as e:
        raise SystemExit(str(e))
    perception = GroundTruthPerception(robot)
    planner = PLANNERS[args.planner]()

    viewer = None
    if args.view:
        import mujoco.viewer
        robot.model.light_castshadow[:] = 0
        robot.model.mat_reflectance[:] = 0
        robot.model.vis.quality.offsamples = 0
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        viewer.cam.lookat[:] = (0, 0, 0)         # overview of the warehouse
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 13, 90, -60

    next_frame = time.perf_counter()

    def on_step():                               # keep the viewer at real time
        nonlocal next_frame
        if viewer:
            viewer.sync()
            next_frame = max(next_frame + DT, time.perf_counter())
            time.sleep(next_frame - time.perf_counter() if next_frame > time.perf_counter() else 0)

    executor = Executor(robot, perception, on_step)
    command = args.command
    try:
        while True:
            text = command or input("command (or 'quit')> ")
            if text in ("quit", "exit"):
                break
            try:
                print("planning...", flush=True)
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
