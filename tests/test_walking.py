import pytest

from fleet.messages import VelocityCommand
from fleet.walk import WEIGHTS, G1Walker

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="run scripts/fetch_g1.sh")


@pytest.mark.parametrize("vx,wz", [(0.0, 0.0), (0.5, 0.0), (0.3, 0.5)])
def test_stays_upright(vx, wz):
    robot = G1Walker()
    robot.send_velocity(VelocityCommand(vx=vx, wz=wz))
    robot.step(10.0)
    assert not robot.fallen
    if vx and not wz:
        assert robot.pose().x > 3.0
