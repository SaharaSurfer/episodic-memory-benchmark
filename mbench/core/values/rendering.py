import re
from datetime import date
from decimal import Decimal
from typing import cast

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import (
    PACK_VALUE_CLASS_METHODS,
    PackValueClass,
    ValueClass,
    provides,
)

# Spelled out, since strftime's month names follow the machine's locale.
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def say(value: ValueClass, writing_date: date | None = None) -> str:
    """The exact string every reader says for a value."""

    cls = type(value)

    if needs_writing_date(cls):
        if writing_date is None:
            raise ValueError(f"{value} has no writing date to count from")

        offset = cast(DayOffset, value)
        return said_date(offset.day(writing_date))

    if not can_say(cls):
        raise TypeError(f"{cls.__name__} has no render hint")

    return cast(PackValueClass, value).render()


def stored_string(value: ValueClass) -> str:
    """A value's payload as a string, as it is stored."""

    payload = getattr(value, "payload", None)
    # A decimal keeps its trailing zeros, and a day offset is its offset,
    # not the date it names: the stored string is the payload, not its saying.
    if isinstance(payload, Decimal | str):
        return str(payload)
    # Not a datetime, which is a date too but no calendar day.
    if type(payload) is date:
        return payload.isoformat()

    raise TypeError(f"{type(value).__name__} has no stored string")


def can_say(cls: type[ValueClass]) -> bool:
    """Whether `say` can say the class's values, given a writing date."""

    return needs_writing_date(cls) or provides(cls, PACK_VALUE_CLASS_METHODS)


def needs_writing_date(cls: type[ValueClass]) -> bool:
    """Whether the class's values are said counting from a writing date."""

    return issubclass(cls, DayOffset)


def said_date(day: date) -> str:
    """A date as twins, cues and answers write it, as in "3 March 2026"."""

    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


# A candidate said date: its day is then written back by `said_date`, which
# alone says whether the text is in its form. The year has four digits, so
# "3 March 22", which `said_date` writes for the year 22, is never read as a
# day two millennia back.
_SAID_DATE = re.compile(r"([0-9]{1,2}) ([A-Za-z]+) ([0-9]{4})")


def read_said_date(text: str) -> date | None:
    """The day the text says, if exactly `said_date`'s form of a real day."""

    match = _SAID_DATE.fullmatch(text)
    if match is None or match[2] not in MONTHS:
        return None

    try:
        day = date(int(match[3]), MONTHS.index(match[2]) + 1, int(match[1]))
    except ValueError:
        return None

    # "03 March 2022" names a day, but is not how the core writes it.
    return day if said_date(day) == text else None


def session_label(index: int) -> str:
    """A session's short name, as in "S-03"."""

    return f"S-{index:02d}"
