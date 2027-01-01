import pytest

from fleet.walk import WEIGHTS

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="run scripts/fetch_g1.sh")


@pytest.mark.parametrize("loss,fail", [(0.0, None), (0.5, None), (0.0, ("r2", 4.0))])
def test_auction_completes(loss, fail):
    from fleet.auction import AuctionCoordinator, make_jobs
    from fleet.multi import Fleet

    coordinator = AuctionCoordinator(Fleet(), make_jobs("b", "a"), loss, fail=fail,
                                     log=lambda *_: None)
    assert coordinator.run()


def test_no_bidding_on_a_box_another_robot_is_carrying():
    """Regression: this once made the 'both to A' case take about twice as long."""
    from fleet.auction import AuctionCoordinator, make_jobs
    from fleet.multi import Fleet

    fleet = Fleet()
    assert AuctionCoordinator(fleet, make_jobs("a", "a"), log=lambda *_: None).run()
    assert fleet.data.time < 75
