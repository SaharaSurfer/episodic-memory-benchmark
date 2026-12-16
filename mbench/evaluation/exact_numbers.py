from collections.abc import Sequence
from fractions import Fraction


def as_written(number: float) -> Fraction:
    """The number as the decimal it is written as, exactly."""

    # As a binary float 0.1 is a little above a tenth, so 1/10 compared
    # with it would fall below the floor it sits on.
    return Fraction(repr(number))


def mean(values: Sequence[int | Fraction]) -> Fraction | None:
    """The values' mean; None for none."""

    if not values:
        return None

    return Fraction(sum(values), len(values))
