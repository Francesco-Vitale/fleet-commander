import math

import pytest

from fleet import world
from fleet.executor import Executor
from fleet.navigation import _free
from fleet.perception import GroundTruthPerception
from fleet.planner import RulePlanner
from fleet.sim import KinematicRobot


@pytest.mark.parametrize("box", ["red", "blue"])
@pytest.mark.parametrize("station", ["a", "b"])
def test_delivery_without_entering_shelves(box, station):
    robot = KinematicRobot()
    perception = GroundTruthPerception(robot)

    def check():
        for cx, cy, hx, hy in world.SHELVES:
            assert not (abs(robot.x - cx) < hx + .16 and abs(robot.y - cy) < hy + .16)

    tasks = RulePlanner().plan(f"bring the {box} box to station {station}",
                               set(perception.detect()))
    assert Executor(robot, perception, check, log=lambda *_: None).run(tasks)
    assert math.dist(robot.object_xy(f"{box}_box"), world.STATIONS[f"station_{station}"]) < .01


@pytest.mark.parametrize("cmd", ["dance", "bring the green box to station a", "go to station z"])
def test_bad_commands_are_rejected(cmd):
    perception = GroundTruthPerception(KinematicRobot())
    with pytest.raises(ValueError):
        RulePlanner().plan(cmd, set(perception.detect()))
