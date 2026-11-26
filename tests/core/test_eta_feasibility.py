import pytest

from mbench.core.dates import eta_can_be_met
from mbench.packs.spec import Eta, FromValue


@pytest.mark.parametrize(
    "eta",
    [Eta(), Eta(lo=30), Eta(lo=FromValue("due"))],
    ids=["no-bound", "lo-alone", "lo-from-value"],
)
def test_an_eta_with_no_upper_bound_is_always_met(eta: Eta) -> None:
    # A later date always meets a lower bound, so only a hi can be missed.
    assert eta_can_be_met(eta, previous=1, session=5)
