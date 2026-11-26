from dataclasses import replace

from mbench.packs.checks.rules import Check
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA_BLOCK,
    TELESCOPE,
    TELESCOPE_BLOCK,
)


def test_a_type_declared_twice_fails_only_its_check() -> None:
    pack = replace(
        BASE_PACK, types=(TELESCOPE_BLOCK, CAMERA_BLOCK, TELESCOPE_BLOCK)
    )

    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.DISTINCT_TYPE_NAMES}
    assert failure.names == (TELESCOPE,)
