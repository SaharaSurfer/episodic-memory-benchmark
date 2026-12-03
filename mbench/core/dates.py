import copy
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from mbench.core.records.commands import Command, InitCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.values.day_offset import DayOffset
from mbench.packs.spec import Eta, FromValue, LoadedPack


@dataclass(frozen=True)
class DateConstraint:
    """Bounds in days on the later session's date minus the earlier's."""

    earlier: int
    later: int
    lower: int
    upper: int | None = None


type _Edge = tuple[int, int, int]


def feasible(num_sessions: int, constraints: Iterable[DateConstraint]) -> bool:
    """Whether sessions 1 to num_sessions can be dated to meet every bound."""

    return dating(num_sessions, constraints) is not None


def dating(
    num_sessions: int,
    constraints: Iterable[DateConstraint],
    near: Sequence[int] | None = None,
) -> list[int] | None:
    """A day per session, by its index, meeting every bound; None if none can.

    `near` is a dating to start from, one entry per session after an unused
    first: one that meets most of the bounds already makes the search short.
    """

    edges = _all_edges(num_sessions, constraints)

    # Bellman-Ford from a virtual source with an edge to every session, which
    # the starting distances stand for: zero each, or the dating given. The
    # bounds can be met iff the distance graph has no negative cycle. With
    # none, the distances settle within one pass per session, so a pass more
    # that still relaxes an edge has found a cycle.
    distance = [0] * (num_sessions + 1) if near is None else list(near)
    if len(distance) != num_sessions + 1:
        raise ValueError(
            f"a dating of {len(distance) - 1} sessions cannot start one of"
            f" {num_sessions}"
        )

    for _ in range(num_sessions + 1):
        relaxed = False
        for start, end, weight in edges:
            if distance[start] + weight < distance[end]:
                distance[end] = distance[start] + weight
                relaxed = True
        if not relaxed:
            return distance

    return None


def _all_edges(
    num_sessions: int, constraints: Iterable[DateConstraint]
) -> list[_Edge]:
    """Every constraint's edges in the distance graph."""

    return [
        edge
        for constraint in constraints
        for edge in _edges(num_sessions, constraint)
    ]


def _edges(num_sessions: int, constraint: DateConstraint) -> list[_Edge]:
    """One constraint's edges, raising if its sessions are out of order."""

    earlier, later = constraint.earlier, constraint.later
    if not 1 <= earlier <= later <= num_sessions:
        raise ValueError(
            f"sessions {earlier} and {later} are not an ordered pair "
            f"among sessions 1 to {num_sessions}"
        )

    # later - earlier >= lower is earlier - later <= -lower.
    edges = [(later, earlier, -constraint.lower)]
    if constraint.upper is not None:
        edges.append((earlier, later, constraint.upper))

    return edges


@dataclass(frozen=True)
class DateBounds:
    """The dates a session can still take: from earliest, to latest if any."""

    earliest: int
    latest: int | None


def next_bounds(
    num_sessions: int,
    constraints: Iterable[DateConstraint],
    fixed: Sequence[int],
) -> DateBounds | None:
    """The bounds of the session after those `fixed` dates; None if none."""

    session = len(fixed) + 1
    if not 2 <= session <= num_sessions:
        raise ValueError(
            f"{len(fixed)} fixed dates leave no session after them to bound "
            f"among sessions 1 to {num_sessions}"
        )

    # Each fixed date pins its session's gap from session 1, and the sessions
    # keep their order, so the next one is never before the last fixed one.
    # A log's constraints already hold a gap of a day between sessions, so
    # for them the order adds nothing and None is exactly `feasible` failing.
    first = fixed[0]
    pinned = [
        *constraints,
        *(
            DateConstraint(earlier, earlier + 1, lower=0)
            for earlier in range(1, num_sessions)
        ),
        *(
            DateConstraint(1, later, lower=date - first, upper=date - first)
            for later, date in enumerate(fixed[1:], start=2)
        ),
    ]
    if not feasible(num_sessions, pinned):
        return None

    # An edge (start, end, weight) says end - start <= weight. So the
    # shortest path from session 1 is how far after it a session can be, and
    # the shortest path back to it how far before. With no negative cycle,
    # any date between the two extends to a dating of every later session.
    edges = _all_edges(num_sessions, pinned)
    ahead = _shortest_paths(num_sessions, edges)
    back = _shortest_paths(
        num_sessions, [(end, start, weight) for start, end, weight in edges]
    )

    # The order edges always lead back to session 1.
    latest = ahead.get(session)
    return DateBounds(
        earliest=first - back[session],
        latest=None if latest is None else first + latest,
    )


@dataclass(frozen=True)
class GapBounds:
    """The days one session can still be after another: shortest, longest."""

    shortest: int
    longest: int | None


def gap_bounds(
    num_sessions: int,
    constraints: Iterable[DateConstraint],
    earlier: int,
    later: int,
) -> GapBounds | None:
    """How far after the earlier session the later can be; None if undatable."""

    if not 1 <= earlier <= later <= num_sessions:
        raise ValueError(
            f"sessions {earlier} and {later} are not an ordered pair "
            f"among sessions 1 to {num_sessions}"
        )

    # The sessions keep their order, so the shortest path back from the
    # later session always exists.
    ordered = [
        *constraints,
        *(
            DateConstraint(session, session + 1, lower=0)
            for session in range(1, num_sessions)
        ),
    ]
    if not feasible(num_sessions, ordered):
        return None

    # An edge (start, end, weight) says end - start <= weight, so the
    # shortest path from the earlier session is the longest gap, and the one
    # back to it the shortest gap, negated.
    edges = _all_edges(num_sessions, ordered)
    longest = _shortest_paths(num_sessions, edges, earlier).get(later)
    back = _shortest_paths(num_sessions, edges, later)[earlier]

    return GapBounds(shortest=-back, longest=longest)


def _shortest_paths(
    num_sessions: int, edges: list[_Edge], source: int = 1
) -> dict[int, int]:
    """Each session's shortest path from the source, if it has one."""

    # Bellman-Ford; the caller has ruled out a negative cycle, so a session's
    # shortest path crosses at most num_sessions - 1 edges.
    distance = {source: 0}
    for _ in range(num_sessions - 1):
        for start, end, weight in edges:
            if start in distance and (
                end not in distance or distance[start] + weight < distance[end]
            ):
                distance[end] = distance[start] + weight

    return distance


class _Offset(NamedTuple):
    """A `DayOffset` as written: its session and its whole days."""

    session: int
    days: int


type _Offsets = Mapping[tuple[NodeId, str], _Offset]


def log_constraints(log: Log, pack: LoadedPack) -> list[DateConstraint]:
    """Every bound the log's sessions must meet, from the log and the pack."""

    return LogBounds(log, pack).constraints()


class LogBounds:
    """A log's bounds, read once, so commands tried after it add only theirs."""

    def __init__(self, log: Log, pack: LoadedPack) -> None:
        """Read every bound the log's commands set."""

        self._pack = pack
        self._last = max(log.sessions, default=0)
        self._gaps = _gaps(self._last)
        self._inits: dict[NodeId, InitEvent] = {}
        self._offsets: dict[tuple[NodeId, str], _Offset] = {}
        # Per started intent, the session each of its steps ran in so far.
        self._ran_in: dict[tuple[str, int], Mapping[int, int]] = {}
        self._etas: list[DateConstraint] = []
        self._linked: list[DateConstraint] = []

        self._read(log.accepted)

    def after(self, accepted: Iterable[AcceptedCommand]) -> "LogBounds":
        """The bounds of the log with the commands added to its end."""

        # On copies, so one log's bounds serve every run tried from it.
        later = copy.copy(self)
        later._inits = dict(self._inits)
        later._offsets = dict(self._offsets)
        later._ran_in = dict(self._ran_in)
        later._etas = list(self._etas)
        later._linked = list(self._linked)

        later._read(tuple(accepted))

        return later

    def constraints(self) -> list[DateConstraint]:
        """Every bound the log's sessions must meet."""

        return [*self._gaps, *self._etas, *self._linked]

    def planned(self, planned: Iterable["PlannedStep"]) -> list[DateConstraint]:
        """The bounds the planned steps add to the log's, landing as placed."""

        return _planned_constraints(self._offsets, planned)

    def _read(self, accepted: tuple[AcceptedCommand, ...]) -> None:
        """Add the bounds of commands that come after every one read so far."""

        # Every INIT first, as a command may act on, and a `DayOffset` may
        # link to, an entity made anywhere among them.
        inits = [
            record
            for command in accepted
            for record in command.records
            if isinstance(record, InitEvent)
        ]
        for init in inits:
            self._inits[init.new_id] = init

        # A session gets its row from the first record in it.
        last = max(
            (
                record.session
                for command in accepted
                for record in command.records
            ),
            default=0,
        )
        if last > self._last:
            self._gaps = _gaps(last)
            self._last = last

        for init in inits:
            self._read_offsets(init)

        for command in accepted:
            self._read_eta(command)

    def _read_offsets(self, init: InitEvent) -> None:
        """Keep the INIT's `DayOffset`s, none dating before a linked entity."""

        for relation, offset in _day_offsets(init):
            self._offsets[init.new_id, relation] = offset

            # An offset counts from its writing session, which the gaps
            # already put no earlier than the linked INIT's, so only a
            # negative one can reach before it.
            if offset.days >= 0:
                continue
            for target in init.links.values():
                self._linked.append(
                    DateConstraint(
                        self._inits[target].session,
                        offset.session,
                        lower=-offset.days,
                    )
                )

    def _read_eta(self, accepted: AcceptedCommand) -> None:
        """Bound the command's step from the previous one, if it has an ETA."""

        intent_step = accepted.intent_step
        if intent_step is None:
            return

        started = (intent_step.intent, intent_step.instance)
        steps = self._ran_in.get(started, {})
        # A step of several commands lands in one session, so it is bound
        # once, by its first.
        if intent_step.step in steps:
            return

        before = [step for step in steps if step < intent_step.step]
        session = accepted.command.session
        # A new mapping, so the bounds this one was copied from keep theirs.
        self._ran_in[started] = {**steps, intent_step.step: session}

        # The first step run in its instance has nothing to count from, so
        # its ETA binds nothing: a step may be run alone under its intent's
        # name though the intent puts steps before it.
        intent = self._pack.intents[intent_step.intent]
        eta = intent.steps[intent_step.step].eta
        if eta is None or (eta.lo is None and eta.hi is None) or not before:
            return

        offset = (
            _read_offset(accepted.command, eta.lo, self._offsets, intent_step)
            if isinstance(eta.lo, FromValue)
            else None
        )
        self._etas += _eta_constraints(eta, steps[max(before)], session, offset)


def eta_can_be_met(eta: Eta, previous: int, session: int) -> bool:
    """Whether a step's ETA from the previous step's session can be met."""

    # Every session is at least a day after the one before. A `from_value`
    # lo is read from an entity, unknown here, so it adds no bound.
    return feasible(
        session,
        [*_gaps(session), *_eta_constraints(eta, previous, session, None)],
    )


def _gaps(last: int) -> list[DateConstraint]:
    """At least a day between each session and the next, up to the last."""

    return [
        DateConstraint(session, session + 1, lower=1)
        for session in range(1, last)
    ]


def _eta_constraints(
    eta: Eta, previous: int, session: int, offset: _Offset | None
) -> list[DateConstraint]:
    """An ETA's bounds on a step's session; `offset` is what it reads."""

    if eta.lo is None and eta.hi is None:
        return []

    # A lo read from a `DayOffset` counts from the session that wrote it,
    # which need not be the previous step's.
    if isinstance(eta.lo, FromValue):
        constraints = (
            []
            if offset is None
            else [DateConstraint(offset.session, session, lower=offset.days)]
        )
        if eta.hi is not None:
            constraints.append(
                DateConstraint(previous, session, lower=0, upper=eta.hi)
            )
        return constraints

    # With no lo, the gaps alone order the two sessions.
    lower = 0 if eta.lo is None else eta.lo
    return [DateConstraint(previous, session, lower, eta.hi)]


@dataclass(frozen=True)
class PlannedStep:
    """A step not in the log, with an ETA, placed in a later session."""

    eta: Eta
    # The session of the step before it in its intent instance.
    previous: int
    session: int
    # The entity whose `DayOffset` a `from_value` lo reads; None, as for an
    # entity not made yet, leaves that lo out.
    referent: NodeId | None = None


def planned_constraints(
    log: Log, planned: Iterable[PlannedStep]
) -> list[DateConstraint]:
    """The bounds the planned steps add to the log's, landing as placed."""

    offsets = {
        (record.new_id, relation): offset
        for record in log.records
        if isinstance(record, InitEvent)
        for relation, offset in _day_offsets(record)
    }

    return _planned_constraints(offsets, planned)


def _planned_constraints(
    offsets: _Offsets, planned: Iterable[PlannedStep]
) -> list[DateConstraint]:
    """The planned steps' bounds, reading the `DayOffset`s given."""

    constraints = []

    for step in planned:
        offset = (
            offsets.get((step.referent, step.eta.lo.relation))
            if isinstance(step.eta.lo, FromValue) and step.referent is not None
            else None
        )
        constraints += _eta_constraints(
            step.eta, step.previous, step.session, offset
        )

    return constraints


def _read_offset(
    command: Command,
    bound: FromValue,
    offsets: _Offsets,
    intent_step: IntentStep,
) -> _Offset:
    """The bound's `DayOffset`, of the entity the command acts on or states."""

    # A MUTATE or TERMINATE acts on its referent, and a READ states its
    # entity. An INIT acts on no existing entity, so it has no `DayOffset`
    # to read; loading lets no such step read one.
    match command:
        case InitCommand():
            entity = None
        case ReadCommand():
            entity = command.entity
        case _:
            entity = command.referent

    written = offsets.get((entity, bound.relation)) if entity else None
    if written is None:
        raise ValueError(
            f"{intent_step} reads {bound.relation}, which no entity it acts "
            "on or states holds as a `DayOffset`"
        )

    return written


def _day_offsets(init: InitEvent) -> Iterator[tuple[str, _Offset]]:
    """Per relation, each `DayOffset` the INIT wrote."""

    # A `DayOffset` relation is written once, at its entity's INIT. A later
    # disclosure re-states it, still counting from the INIT's session.
    for relation, value in init.writes.items():
        if isinstance(value, DayOffset):
            yield relation, _Offset(init.session, int(value.payload))
