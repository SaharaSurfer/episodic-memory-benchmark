import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import LiveCapBounds
from mbench.packs.loader import load
from mbench.packs.spec import LiveCapRange
from tests.packs.base.behaviour import (
    BEHAVIOUR,
    SYNTHETIC_PACK,
    with_live_cap,
    without_live_cap,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import CAMERA, TELESCOPE

COMET = "COMET"


def test_only_a_type_with_a_range_loads_with_one() -> None:
    assert BEHAVIOUR.live_caps[CAMERA] is None

    loaded = load(SYNTHETIC_PACK)

    assert loaded.live_caps == {TELESCOPE: LiveCapRange(1, 3)}


def test_a_type_left_out_loads_like_one_declared_with_no_cap() -> None:
    loaded = load(without_live_cap(CAMERA))

    assert loaded.live_caps == {TELESCOPE: LiveCapRange(1, 3)}


def test_a_range_of_one_number_loads() -> None:
    loaded = load(with_live_cap(TELESCOPE, (2, 2)))

    assert loaded.live_caps[TELESCOPE] == LiveCapRange(2, 2)


def test_a_range_for_an_undeclared_type_is_refused() -> None:
    error = load_error(with_live_cap(COMET, (1, 2)))

    assert error.checks == {Check.UNDECLARED_NAME}


@pytest.mark.parametrize(
    "bounds",
    [
        pytest.param((3, 2), id="lo above hi"),
        pytest.param((0, 2), id="lo below 1"),
    ],
)
def test_a_malformed_range_is_refused(bounds: LiveCapBounds) -> None:
    error = load_error(with_live_cap(TELESCOPE, bounds))

    assert error.checks == {Check.LIVE_CAP_RANGE_WELL_FORMED}
