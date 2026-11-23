from datetime import date, timedelta

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import PackValueClass, ValueClass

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

    if isinstance(value, DayOffset):
        if writing_date is None:
            raise ValueError(f"{value} has no writing date to count from")

        return _header_date(writing_date + timedelta(days=int(value.payload)))

    if not isinstance(value, PackValueClass):
        raise TypeError(f"{type(value).__name__} has no render hint")

    return value.render()


def _header_date(day: date) -> str:
    """A date as session headers write it, as in "3 March"."""

    return f"{day.day} {MONTHS[day.month - 1]}"
