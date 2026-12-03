import datetime
import random
from collections.abc import Sequence
from dataclasses import replace

from mbench.challenge import _mirrored
from mbench.challenge._days import DateProblem
from mbench.challenge._merge import Injection
from mbench.config import DateRange
from mbench.core.dates import (
    DateBounds,
    DateConstraint,
    PlannedStep,
    feasible,
    log_constraints,
    next_bounds,
    planned_constraints,
)
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    ConflictingDoubleDisclosureCommand,
    MutateCommand,
)
from mbench.core.records.log import Log, SessionRow
from mbench.packs.spec import IdleRange, LoadedPack


class UndatableLog(RuntimeError):
    """A merged log whose sessions no dates can meet every bound of.

    Scenario generation and every placement check the dates as they are
    drawn, so on a log they built this is a bug, never a refusal to retry.
    """


def merged_constraints(
    log: Log,
    injections: Sequence[Injection],
    pack: LoadedPack,
    apart: Sequence[DateConstraint],
) -> list[DateConstraint]:
    """Every bound the merged log's sessions must meet, its injections' too."""

    # `apart` holds the sides drawn to keep a lure's day off the held pair's.

    # The log's own bounds find no step before a lone injection in its
    # instance, so the ETA of a step it mirrors from later in an intent is
    # added here. A forced tail's steps follow their INIT in its instance,
    # so the log's bounds hold their ETAs already.
    tailed = {
        (step.intent, step.instance)
        for injection in injections
        if (step := injection.accepted.intent_step) is not None
        and step.step == 0
    }
    planned = []
    for injection in injections:
        command = injection.accepted.command
        # A status conflict mirrors a step per move, each bound by its ETA.
        for mirrored in injection.mirrored:
            if (mirrored.intent, mirrored.instance) in tailed:
                continue
            # A first step has none.
            eta = _mirrored.eta(pack, mirrored)
            if eta is None:
                continue
            # Only a MUTATE or a double disclosure mirrors a later step
            # alone, each on its referent.
            assert isinstance(
                command,
                MutateCommand
                | AgreeingDoubleDisclosureCommand
                | ConflictingDoubleDisclosureCommand,
            )
            # Recorded at placement, so a write injected later between the
            # entity's write and the step leaves the ETA where it was.
            assert injection.counted_from is not None
            planned.append(
                PlannedStep(
                    eta,
                    injection.counted_from,
                    injection.point.session,
                    command.referent,
                )
            )

    return [
        *log_constraints(log, pack),
        *planned_constraints(log, planned),
        *apart,
    ]


def date_problem(
    log: Log,
    injections: Sequence[Injection],
    pack: LoadedPack,
    apart: Sequence[DateConstraint],
) -> DateProblem:
    """The merged log's sessions and every bound on them, the sides too."""

    # Sessions are numbered from 1, so the highest is the log's length.
    return DateProblem(
        max(log.sessions, default=0),
        tuple(merged_constraints(log, injections, pack, apart)),
    )


def datable(
    log: Log,
    injections: Sequence[Injection],
    pack: LoadedPack,
    apart: Sequence[DateConstraint],
) -> bool:
    """Whether the merged log's sessions can be dated to meet its bounds."""

    problem = date_problem(log, injections, pack, apart)

    return feasible(problem.sessions, problem.constraints)


def dated(
    log: Log,
    injections: Sequence[Injection],
    pack: LoadedPack,
    first_dates: DateRange,
    stream: random.Random,
    apart: Sequence[DateConstraint],
) -> Log:
    """The merged log with every session dated, each gap near the idle range."""

    # Sessions are numbered from 1, so the highest is the log's length.
    sessions = max(log.sessions, default=0)
    if not sessions:
        return log

    idle = pack.idle_range
    if idle is None:
        raise ValueError("a pack with no idle range can't date its logs")

    constraints = merged_constraints(log, injections, pack, apart)
    if not feasible(sessions, constraints):
        raise UndatableLog(f"no dating of {sessions} sessions meets the log")

    # The first date first, then each gap in session order, so the draws
    # come in one order whatever the bounds are.
    spread = (first_dates.latest - first_dates.earliest).days
    first = first_dates.earliest + datetime.timedelta(stream.randint(0, spread))

    # Days after the first session, by session from 1.
    days = [0]
    for session in range(2, sessions + 1):
        bounds = next_bounds(sessions, constraints, days)
        # The log's bounds were met above, and each day is drawn within them.
        if bounds is None:
            raise UndatableLog(f"session {session} has no date left")
        days.append(days[-1] + _gap(bounds, days[-1], idle, stream))

    # A session no record was written in has no row yet, and gets one.
    rows = {
        index: replace(
            log.sessions.get(index, SessionRow(index)),
            date=first + datetime.timedelta(days[index - 1]),
        )
        for index in range(1, sessions + 1)
    }

    return replace(log, sessions=rows)


def span(log: Log) -> int:
    """The days from the dated log's first session to its last."""

    dates = [row.date for _, row in sorted(log.sessions.items())]
    first, last = dates[0], dates[-1]
    assert first is not None and last is not None, "the log is not dated"

    return (last - first).days


def _gap(
    bounds: DateBounds, previous: int, idle: IdleRange, stream: random.Random
) -> int:
    """A gap the bounds allow: drawn in the idle range, else closest to it."""

    shortest = bounds.earliest - previous
    longest = None if bounds.latest is None else bounds.latest - previous

    low = max(shortest, idle.lo)
    high = idle.hi if longest is None else min(longest, idle.hi)
    if low <= high:
        return stream.randint(low, high)

    # With no overlap, the allowed gaps lie wholly above or wholly below.
    if shortest > idle.hi:
        return shortest
    assert longest is not None
    return longest
