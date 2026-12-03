import datetime
from dataclasses import dataclass
from typing import ClassVar

from mbench.core.values.protocol import ValueClass


@dataclass(frozen=True)
class CalendarDate(ValueClass):
    """
    One calendar day, as the day a `DayOffset` names.

    It has no render hint and no zones: nothing says it in a twin and no
    anchor holds it, and a reader that writes one says it through the
    core's date form. Equality is equality of days.
    """

    tag: ClassVar[str] = "calendar_date"

    payload: datetime.date

    def is_valid(self) -> bool:
        """A date, never a date with a time of day."""

        # A datetime is a date too, and would compare unequal to its day.
        return type(self.payload) is datetime.date
