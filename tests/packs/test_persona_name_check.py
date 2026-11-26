from decimal import Decimal
from pathlib import Path

import pytest

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import ByValue, Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    BASE_PACK,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MOUNT_CODE,
    STARGAZER,
)
from tests.packs.base.persona_files import persona_line, with_persona_lines
from tests.packs.base.samplers import drawing_the_install_day, with_init_sampler
from tests.packs.base.values import (
    EAST,
    LOW,
    NORTH,
    REFLECTOR,
    REFRACTOR,
    SOUTH,
)

# The mount codes sit two `ByValue`s down, where no other sampler has them.
NESTED_MOUNT_CODES = with_init_sampler(
    INSTALL_TELESCOPE,
    MOUNT_CODE,
    ByValue(
        LENS_KIND,
        {
            REFRACTOR: ByValue(
                FINDER_LENS, {REFLECTOR: Choice((NORTH, SOUTH, EAST))}
            )
        },
    ),
)

# The first magnification is always low, so only the step draws "extreme".
EXTREME_ONLY_AT_STEP = with_init_sampler(
    INSTALL_TELESCOPE, MAGNIFICATION, Choice((LOW,))
)


@pytest.mark.parametrize(
    ("pack", "name"),
    [
        pytest.param(BASE_PACK, "giant", id="a pool member"),
        pytest.param(
            NESTED_MOUNT_CODES,
            "east",
            id="an inline option in a nested ByValue",
        ),
        pytest.param(EXTREME_ONLY_AT_STEP, "extreme", id="a step option"),
        # Said "Pinhole", so both sides differ in case and both are folded.
        pytest.param(BASE_PACK, "PINHOLE", id="an option in another case"),
    ],
)
def test_a_persona_named_like_a_value_stops_the_load(
    tmp_path: Path, pack: Pack, name: str
) -> None:
    lines = (persona_line("Vela Quist"), persona_line(name))
    error = load_error(with_persona_lines(tmp_path, *lines, pack=pack))

    assert error.checks == {Check.PERSONA_NAMED_LIKE_A_VALUE}
    assert [failure.names for failure in error.failures] == [
        (STARGAZER.id, str(STARGAZER.personas), name)
    ]


def test_a_day_offset_in_an_inline_list_does_not_stop_the_load(
    tmp_path: Path,
) -> None:
    # A day offset is said only from a writing date, which a load lacks.
    pack = drawing_the_install_day(Choice((DayOffset(Decimal(-1)),)))

    load(with_persona_lines(tmp_path, persona_line("Vela Quist"), pack=pack))
