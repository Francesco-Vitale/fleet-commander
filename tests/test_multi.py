import math

import pytest

from fleet import world
from fleet.walk import WEIGHTS

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="run scripts/fetch_g1.sh")


@pytest.mark.parametrize("red,blue", [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")])
@pytest.mark.parametrize("allocator", ["makespan", "fixed"])
def test_two_robots_deliver_safely(red, blue, allocator):
    from fleet.multi import Coordinator, Fleet, allocate, jobs_from
    from fleet.planner import RulePlanner

    fleet = Fleet()
    tasks = RulePlanner().plan(
        f"bring the red box to station {red} then bring the blue box to station {blue}",
        set(world.BOXES) | set(world.STATIONS))
    closest = [math.inf]

    def check():
        closest[0] = min(closest[0], math.dist(fleet.robots[0].xy, fleet.robots[1].xy))
        assert not any(r.fallen for r in fleet.robots)

    Coordinator(fleet, log=lambda *_: None).run(
        allocate(fleet, jobs_from(tasks), allocator), check)
    assert closest[0] > 0.5
    for box, station in (("red_box", red), ("blue_box", blue)):
        assert math.dist(fleet.object_xy(box), world.STATIONS[f"station_{station}"]) < .3
