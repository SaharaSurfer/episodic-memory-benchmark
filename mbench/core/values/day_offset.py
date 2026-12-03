import datetime
from dataclasses import dataclass
from decimal import Decimal
from typing import ClassVar

from mbench.core.values.protocol import ValueClass


@dataclass(frozen=True)
class DayOffset(ValueClass):
    """
    A whole number of days from a date the reader supplies.

    It has no render hint: what date it names depends on the session it
    was written in, which the value does not know. Equality is offset
    equality, so 3 and 3.0 are one offset.
    """

    tag: ClassVar[str] = "day_offset"

    payload: Decimal

    def is_valid(self) -> bool:
        """A finite decimal with no fractional part, of either sign."""

        return (
            isinstance(self.payload, Decimal)
            and self.payload.is_finite()
            and self.payload == self.payload.to_integral_value()
        )

    def day(self, counted_from: datetime.date) -> datetime.date:
        """The day it names, counted from the date given."""

        return counted_from + datetime.timedelta(days=int(self.payload))
