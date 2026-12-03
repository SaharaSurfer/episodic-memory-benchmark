from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import ClassVar

import pytest

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import (
    can_say,
    needs_writing_date,
    read_said_date,
    said_date,
    say,
    session_label,
    stored_string,
)
from tests.testpack.values import CaseKind, LastFour, MonetaryAmount

WRITTEN_ON = date(2026, 3, 3)


def _offset(days: int) -> DayOffset:
    return DayOffset(Decimal(days))


def test_distinct_offsets_from_one_writing_date_give_distinct_dates() -> None:
    # More than a year each way: a said date carries its year.
    offsets = [_offset(days) for days in range(-400, 401)]

    said = {say(offset, WRITTEN_ON) for offset in offsets}

    assert len(said) == len(offsets)


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        (0, "3 March 2026"),
        (-3, "28 February 2026"),
        (29, "1 April 2026"),
        (-63, "30 December 2025"),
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


class RenderIsNotAMethod(Unrendered):
    """A class whose `render` is a string, not a render hint."""

    render: ClassVar[str] = "three"


class NamedDayOffset(DayOffset):
    """A day offset under another name, still said from a writing date."""


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(DayOffset, True, id="a-day-offset"),
        pytest.param(MonetaryAmount, True, id="a-render-hint"),
        pytest.param(Unrendered, False, id="no-render-hint"),
        pytest.param(
            RenderIsNotAMethod, False, id="a-render-that-is-no-method"
        ),
    ],
)
def test_the_core_can_say_a_day_offset_or_a_class_with_a_render_hint(
    cls: type[ValueClass], expected: bool
) -> None:
    assert can_say(cls) is expected


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(DayOffset, True, id="a-day-offset"),
        pytest.param(NamedDayOffset, True, id="a-day-offset-subclass"),
        pytest.param(MonetaryAmount, False, id="a-render-hint"),
    ],
)
def test_a_day_offset_or_its_subclass_needs_a_writing_date(
    cls: type[ValueClass], expected: bool
) -> None:
    assert needs_writing_date(cls) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(
            MonetaryAmount(Decimal("26.40")), "26.40", id="trailing-zeros"
        ),
        pytest.param(LastFour("0471"), "0471", id="leading-zeros"),
        pytest.param(
            CaseKind("fraud_report"), "fraud_report", id="a-stored-member"
        ),
        pytest.param(_offset(-3), "-3", id="a-day-offset-is-its-offset"),
        pytest.param(
            CalendarDate(date(2022, 8, 4)),
            "2022-08-04",
            id="a-calendar-date-is-its-iso-date",
        ),
    ],
)
def test_a_value_is_stored_as_its_payload_string(
    value: ValueClass, expected: str
) -> None:
    assert stored_string(value) == expected


def test_a_value_whose_payload_has_no_stored_string_is_refused() -> None:
    with pytest.raises(TypeError, match="no stored string"):
        stored_string(Unrendered(3))


@pytest.mark.parametrize(
    ("index", "expected"), [(3, "S-03"), (10, "S-10"), (100, "S-100")]
)
def test_a_session_label_pads_its_index_to_two_digits(
    index: int, expected: str
) -> None:
    assert session_label(index) == expected


@pytest.mark.parametrize(
    "day", [date(2022, 3, 3), date(2024, 2, 29), date(2026, 12, 31)]
)
def test_a_said_date_is_read_back_as_its_day(day: date) -> None:
    assert read_said_date(said_date(day)) == day


@pytest.mark.parametrize(
    "text",
    [
        "2022-03-03",
        "March 3, 2022",
        "03 March 2022",
        "3 march 2022",
        "3 Mar 2022",
        "3 March 22",
        "3 March 02022",
        "3  March 2022",
        " 3 March 2022",
        "31 February 2022",
        "29 February 2023",
        "0 March 2022",
    ],
)
def test_a_date_not_exactly_the_said_form_of_a_real_day_is_not_read(
    text: str,
) -> None:
    assert read_said_date(text) is None
