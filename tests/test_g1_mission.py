import math

import pytest

from fleet import world
from fleet.executor import Executor
from fleet.g1 import G1Robot
from fleet.perception import GroundTruthPerception
from fleet.planner import RulePlanner
from fleet.walk import WEIGHTS

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="run scripts/fetch_g1.sh")


@pytest.mark.parametrize("box", ["red", "blue"])
@pytest.mark.parametrize("station", ["a", "b"])
def test_g1_delivers_without_touching_shelves(box, station):
    robot = G1Robot()
    perception = GroundTruthPerception(robot)
    shelves = {robot.model.geom(f"shelf{n}").id for n in range(len(world.SHELVES))}

    def check():
        for k in range(robot.data.ncon):
            assert not shelves & set(int(g) for g in robot.data.contact[k].geom)

    tasks = RulePlanner().plan(f"bring the {box} box to station {station}",
                               set(perception.detect()))
    assert Executor(robot, perception, check, log=lambda *_: None).run(tasks)
    assert not robot.fallen
    assert math.dist(robot.object_xy(f"{box}_box"), world.STATIONS[f"station_{station}"]) < .01
