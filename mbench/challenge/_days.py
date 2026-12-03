from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from mbench.core.dates import DateConstraint, GapBounds, gap_bounds
from mbench.core.folds.graph import Graph, Pair, ValueNode
from mbench.core.records.seeds import fork_stream
from mbench.core.values.day_offset import DayOffset


class WrittenDay(NamedTuple):
    """A `DayOffset` as written: the session it counts from, and its days."""

    session: int
    days: int


def days_on(graph: Graph, pair: Pair) -> tuple[WrittenDay, ...] | None:
    """Each value on the pair as the day it names; None if none is a day."""

    return written_days(graph, graph.update_chain(pair))


def written_days(
    graph: Graph, chain: Sequence[ValueNode]
) -> tuple[WrittenDay, ...] | None:
    """Each value on the chain as the day it names; None if none is a day."""

    # One relation holds one class, so the chain's first value tells all.
    # A `DayOffset` relation is a once relation, written at its entity's
    # INIT, so a value's node occurred in the session it counts from.
    if not chain or not isinstance(chain[0].value, DayOffset):
        return None

    return tuple(
        WrittenDay(graph.occurred_in(node.id), int(node.value.payload))
        for node in chain
        if isinstance(node.value, DayOffset)
    )


class _Meeting(NamedTuple):
    """Where two days meet: the gap between their sessions to avoid."""

    earlier: int
    later: int
    # The later session's date minus the earlier's at which they coincide.
    gap: int


def _meeting(day: WrittenDay, held: WrittenDay) -> _Meeting:
    """The gap at which the two days coincide, its sessions in order."""

    # date(day) + days = date(held) + held days, so the day's session is
    # held days - days after the held one's.
    gap = held.days - day.days
    if day.session >= held.session:
        return _Meeting(held.session, day.session, gap)

    return _Meeting(day.session, held.session, -gap)


@dataclass(frozen=True)
class DateProblem:
    """The sessions to date and every bound on them, as kept so far."""

    sessions: int
    constraints: tuple[DateConstraint, ...]

    def holds_a_day(
        self, days: Sequence[WrittenDay], held: Sequence[WrittenDay]
    ) -> bool:
        """Whether one of the days is pinned to one the held pair holds."""

        return any(
            self._pinned(_meeting(day, theirs))
            for day in days
            for theirs in held
        )

    def sides(
        self,
        days: Sequence[WrittenDay],
        held: Sequence[WrittenDay],
        seed: int,
    ) -> tuple[DateConstraint, ...] | None:
        """Bounds keeping each day off every held one; None if one can't be."""

        # Each side narrows the problem the next is read on.
        drawn: list[DateConstraint] = []

        for day in days:
            for theirs in held:
                meeting = _meeting(day, theirs)
                problem = DateProblem(
                    self.sessions, (*self.constraints, *drawn)
                )
                bounds = problem._bounds(meeting)
                if bounds is None:
                    return None
                # Outside the bounds the days differ in every dating.
                if not _within(meeting.gap, bounds):
                    continue
                # Pinned to the gap, the days coincide in every dating.
                sides = _open_sides(meeting, bounds)
                if not sides:
                    return None
                # Seeded by the two days, so a rebuild draws the same side.
                stream = fork_stream(seed, "day apart", *meeting)
                drawn.append(stream.choice(sides))

        return tuple(drawn)

    def _bounds(self, meeting: _Meeting) -> GapBounds | None:
        """The gaps the two days' sessions can still be apart by."""

        return gap_bounds(
            self.sessions, self.constraints, meeting.earlier, meeting.later
        )

    def _pinned(self, meeting: _Meeting) -> bool:
        """Whether the sessions' gap can only be the one the days meet at."""

        bounds = self._bounds(meeting)

        return bounds == GapBounds(meeting.gap, meeting.gap)


def _within(gap: int, bounds: GapBounds) -> bool:
    """Whether the bounds allow the gap."""

    return bounds.shortest <= gap and (
        bounds.longest is None or gap <= bounds.longest
    )


def _open_sides(meeting: _Meeting, bounds: GapBounds) -> list[DateConstraint]:
    """Each side of the coinciding gap that the bounds leave room on."""

    sides = []
    if bounds.longest is None or bounds.longest > meeting.gap:
        sides.append(
            DateConstraint(
                meeting.earlier, meeting.later, lower=meeting.gap + 1
            )
        )
    if bounds.shortest < meeting.gap:
        sides.append(
            DateConstraint(
                meeting.earlier,
                meeting.later,
                lower=bounds.shortest,
                upper=meeting.gap - 1,
            )
        )

    return sides
