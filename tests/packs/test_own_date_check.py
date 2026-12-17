from mbench.packs.checks.rules import Check
from tests.packs.base.errors import load_error
from tests.packs.base.pack import MAGNIFICATION, TELESCOPE
from tests.packs.base.samplers import install_day_pack_dated_by


def test_an_own_date_that_is_not_a_day_offset_fails_only_its_check() -> None:
    error = load_error(install_day_pack_dated_by(MAGNIFICATION))

    (failure,) = error.failures
    assert error.checks == {Check.OWN_DATE_IS_A_DAY_OFFSET}
    assert failure.names == (TELESCOPE, MAGNIFICATION)
