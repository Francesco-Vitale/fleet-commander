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
