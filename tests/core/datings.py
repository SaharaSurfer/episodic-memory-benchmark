from collections.abc import Sequence

from mbench.core.dates import DateConstraint, feasible


def chain(num_sessions: int) -> list[DateConstraint]:
    """A gap of at least one day between each pair of consecutive sessions."""

    return [
        DateConstraint(earlier=session, later=session + 1, lower=1)
        for session in range(1, num_sessions)
    ]


def meets(dates: Sequence[int], constraint: DateConstraint) -> bool:
    """Whether dates, session 1's first, meet the constraint's bounds."""

    gap = dates[constraint.later - 1] - dates[constraint.earlier - 1]

    return constraint.lower <= gap and (
        constraint.upper is None or gap <= constraint.upper
    )


def extends(
    num_sessions: int,
    constraints: Sequence[DateConstraint],
    dates: Sequence[int],
) -> bool:
    """Whether dates, session 1's first, extend to a dating of every session."""

    # Each date pins its session's gap from session 1 to exactly its own.
    pins = [
        DateConstraint(1, session, lower=date - dates[0], upper=date - dates[0])
        for session, date in enumerate(dates[1:], start=2)
    ]

    return feasible(num_sessions, [*constraints, *pins])
