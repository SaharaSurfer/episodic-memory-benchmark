import datetime
from typing import Any

import pytest

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.protocol import UniquenessScope
from mbench.core.values.rendering import can_say
from tests.value_class_contract import (
    RENDER_CHECKS,
    VALUE_CHECKS,
    ClassCase,
    ContractCheck,
    checks_for,
)

# A string, a datetime and a None sneak past the type checker only through Any.
ISO_STRING: Any = "2022-08-04"
NOON: Any = datetime.datetime(2022, 8, 4, 12)
NOTHING: Any = None


def _on(year: int, month: int, day: int) -> CalendarDate:
    return CalendarDate(datetime.date(year, month, day))


CASE: ClassCase[Any] = ClassCase(
    CalendarDate,
    valid=[_on(2022, 8, 4), _on(2022, 8, 5), _on(2024, 2, 29), _on(1, 1, 1)],
    invalid=[
        CalendarDate(ISO_STRING),
        CalendarDate(NOON),
        CalendarDate(NOTHING),
    ],
    # One day, from two date objects built two ways.
    equal_pairs=[
        (
            _on(2022, 8, 4),
            CalendarDate(datetime.date.fromisoformat("2022-08-04")),
        )
    ],
)


@pytest.mark.parametrize(
    "check", checks_for(CASE), ids=lambda check: check.__name__
)
def test_a_calendar_date_honours_the_contract(check: ContractCheck) -> None:
    check(CASE)


def test_a_calendar_date_gets_the_value_and_render_checks() -> None:
    assert checks_for(CASE) == VALUE_CHECKS + RENDER_CHECKS
    assert can_say(CalendarDate)


def test_a_calendar_date_has_its_tag_and_no_uniqueness_scope() -> None:
    assert CalendarDate.tag == "calendar_date"
    assert CalendarDate.scope is UniquenessScope.NONE
