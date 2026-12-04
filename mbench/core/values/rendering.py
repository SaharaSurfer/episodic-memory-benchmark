import re
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import cache
from typing import cast, get_type_hints

from mbench.core.values.calendar_date import CalendarDate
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


def say(value: ValueClass) -> str:
    """The exact string every reader says for a value."""

    # A day offset names no day until it is read with its node's session
    # date (`DatedValues`), so it is never said as it is.
    if isinstance(value, DayOffset):
        raise TypeError("a day offset is said only as the day it names")

    if isinstance(value, CalendarDate):
        return said_date(value.payload)

    if not can_say(type(value)):
        raise TypeError(f"{type(value).__name__} has no render hint")

    return cast(PackValueClass, value).render()


def twin_form(value: ValueClass) -> str:
    """A value as a twin writes it: its stored string, a date as said."""

    if isinstance(value, CalendarDate):
        return say(value)

    return stored_string(value)


def compared_class(cls: type[ValueClass]) -> type[ValueClass]:
    """The class a relation's values are compared as: an offset's as days."""

    # `DatedValues` reads every offset as the day it names.
    return CalendarDate if issubclass(cls, DayOffset) else cls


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


def read_stored(cls: type[ValueClass], text: str) -> ValueClass | None:
    """The value whose stored string the text is; None if it is none."""

    wanted = _payload_type(cls)
    payload: Decimal | date | str | None
    if wanted is Decimal:
        payload = _stored_decimal(text)
    elif wanted is date:
        payload = _stored_date(text)
    elif wanted is str:
        payload = text
    else:
        raise TypeError(f"{cls.__name__} has no stored form")

    # A class builds a value of any payload, valid or not: validity is the
    # caller's to ask.
    return None if payload is None else cls(payload)  # type: ignore[call-arg]


def stored_as_number(cls: type[ValueClass]) -> bool:
    """Whether the class's stored string is a number's, a decimal payload's."""

    return _payload_type(cls) is Decimal


# Kept per class: every value read back or answered asks it.
@cache
def _payload_type(cls: type[ValueClass]) -> object:
    """The type the class's constructor takes its payload as."""

    return get_type_hints(cls.__init__).get("payload", str)


def _stored_decimal(text: str) -> Decimal | None:
    """The decimal the text spells as written; None if it spells none."""

    try:
        number = Decimal(text)
    except InvalidOperation:
        return None

    # As written, never another spelling such as " 1.00" or "100E-2".
    return number if str(number) == text else None


def _stored_date(text: str) -> date | None:
    """The real day the text spells as written; None if it spells none."""

    try:
        day = date.fromisoformat(text)
    except ValueError:
        return None

    # As written, never another ISO spelling such as 20220804, nor a
    # datetime, which `fromisoformat` refuses but a date's string never is.
    return day if day.isoformat() == text else None


def can_say(cls: type[ValueClass]) -> bool:
    """Whether `say` can say the class's values."""

    if issubclass(cls, DayOffset):
        return False

    return issubclass(cls, CalendarDate) or provides(
        cls, PACK_VALUE_CLASS_METHODS
    )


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


# A candidate session label: its index is then written back by
# `session_label`, which alone says whether the label is in its form.
_SESSION_LABEL = re.compile(r"S-([0-9]+)")


def read_session_label(text: str) -> int | None:
    """The index the text names, if exactly `session_label`'s form of it."""

    match = _SESSION_LABEL.fullmatch(text)
    if match is None:
        return None

    # Python refuses to convert an integer of thousands of digits (its
    # limit is the interpreter's setting), so `session_label` writes no
    # label for it: none is in its form.
    try:
        index = int(match[1])
    except ValueError:
        return None

    return index if session_label(index) == text else None
