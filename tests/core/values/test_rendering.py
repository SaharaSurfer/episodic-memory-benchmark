from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import ClassVar

import pytest

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import say
from tests.testpack.values import MonetaryAmount

WRITTEN_ON = date(2026, 3, 3)


def _offset(days: int) -> DayOffset:
    return DayOffset(Decimal(days))


def test_distinct_offsets_from_one_writing_date_give_distinct_dates() -> None:
    # A date says no year, so only offsets within one year stay apart.
    offsets = [_offset(days) for days in range(-182, 183)]

    said = {say(offset, WRITTEN_ON) for offset in offsets}

    assert len(said) == len(offsets)


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        (0, "3 March"),
        (-3, "28 February"),
        (29, "1 April"),
        (-63, "30 December"),
    ],
)
def test_a_day_offset_is_said_as_the_writing_date_plus_the_offset(
    days: int, expected: str
) -> None:
    assert say(_offset(days), WRITTEN_ON) == expected


def test_a_pack_value_is_said_through_its_render_hint() -> None:
    amount = MonetaryAmount(Decimal("1234.56"))

    assert say(amount) == amount.render()
    assert say(amount, WRITTEN_ON) == amount.render()


def test_a_day_offset_with_no_writing_date_is_refused() -> None:
    with pytest.raises(ValueError, match="no writing date"):
        say(_offset(3))


@dataclass(frozen=True)
class Unrendered(ValueClass):
    """A digit with no render hint, which nothing can say."""

    tag: ClassVar[str] = "unrendered"
    payload: int

    def is_valid(self) -> bool:
        """A digit is 0 to 9."""

        return 0 <= self.payload <= 9


def test_a_value_whose_class_has_no_render_hint_is_refused() -> None:
    with pytest.raises(TypeError, match="no render hint"):
        say(Unrendered(3), WRITTEN_ON)
