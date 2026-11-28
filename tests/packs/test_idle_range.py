import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import IdleRangeBounds
from mbench.packs.loader import load
from mbench.packs.spec import IdleRange
from tests.packs.base.behaviour import with_idle_range
from tests.packs.base.errors import load_error
from tests.packs.base.pack import BASE_PACK


def test_a_range_of_one_day_loads() -> None:
    assert load(with_idle_range((1, 1))).idle_range == IdleRange(1, 1)


def test_a_pack_with_no_behaviour_block_loads_with_no_idle_range() -> None:
    assert load(BASE_PACK).idle_range is None


@pytest.mark.parametrize(
    "bounds",
    [
        pytest.param((5, 2), id="empty"),
        pytest.param((-3, 4), id="negative"),
        # Every session is at least a day after the one before.
        pytest.param((0, 4), id="below a day"),
    ],
)
def test_a_malformed_range_is_refused_naming_the_field(
    bounds: IdleRangeBounds,
) -> None:
    error = load_error(with_idle_range(bounds))

    (failure,) = error.failures
    assert error.checks == {Check.IDLE_RANGE_WELL_FORMED}
    assert failure.names == ("idle_range",)
