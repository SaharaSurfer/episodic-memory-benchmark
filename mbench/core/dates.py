from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

from mbench.core.records.commands import Command, InitCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, IntentStep, Log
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

    edges = [
        edge
        for constraint in constraints
        for edge in _edges(num_sessions, constraint)
    ]

    # Bellman-Ford from a virtual source with a zero edge to every session,
    # which starting every distance at zero stands for. The bounds can be met
    # iff the distance graph has no negative cycle. With none, the distances
    # settle within one pass per session, so a pass more that still relaxes
    # an edge has found a cycle.
    distance = [0] * (num_sessions + 1)
    for _ in range(num_sessions + 1):
        relaxed = False
        for start, end, weight in edges:
            if distance[start] + weight < distance[end]:
                distance[end] = distance[start] + weight
                relaxed = True
        if not relaxed:
            return True

    return False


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


class _Offset(NamedTuple):
    """A `DayOffset` as written: its session and its whole days."""

    session: int
    days: int


type _Offsets = Mapping[tuple[NodeId, str], _Offset]


def log_constraints(log: Log, pack: LoadedPack) -> list[DateConstraint]:
    """Every bound the log's sessions must meet, from the log and the pack."""

    offsets = _day_offsets(log)

    return [
        *_gaps(log),
        *_eta_bounds(log, pack, offsets),
        *_linked_init_bounds(log, offsets),
    ]


def _gaps(log: Log) -> list[DateConstraint]:
    """At least a day between each session and the next."""

    last = max(log.sessions, default=0)

    return [
        DateConstraint(session, session + 1, lower=1)
        for session in range(1, last)
    ]


def _eta_bounds(
    log: Log, pack: LoadedPack, offsets: _Offsets
) -> list[DateConstraint]:
    """Per intent step with an ETA, its bounds from the previous step."""

    # Per started intent, the session each of its steps ran in so far.
    ran_in: dict[tuple[str, int], dict[int, int]] = {}
    constraints = []

    for accepted in log.accepted:
        intent_step = accepted.intent_step
        if intent_step is None:
            continue

        steps = ran_in.setdefault(
            (intent_step.intent, intent_step.instance), {}
        )
        # A step of several commands lands in one session, so it is bound
        # once, by its first.
        if intent_step.step in steps:
            continue

        before = [step for step in steps if step < intent_step.step]
        session = accepted.command.session
        steps[intent_step.step] = session

        eta = pack.intents[intent_step.intent].steps[intent_step.step].eta
        if eta is None or (eta.lo is None and eta.hi is None):
            continue
        if not before:
            raise ValueError(f"{intent_step} has an ETA but no step before it")

        offset = (
            _read_offset(accepted.command, eta.lo, offsets, intent_step)
            if isinstance(eta.lo, FromValue)
            else None
        )
        constraints += _eta_constraints(
            eta, steps[max(before)], session, offset
        )

    return constraints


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

    offsets = _day_offsets(log)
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
    """The `DayOffset` the bound reads from the command's referent entity."""

    # Neither an INIT nor a READ acts on an existing entity, so neither has
    # a `DayOffset` to read; loading lets no such step read one.
    referent = (
        None
        if isinstance(command, InitCommand | ReadCommand)
        else command.referent
    )

    written = offsets.get((referent, bound.relation)) if referent else None
    if written is None:
        raise ValueError(
            f"{intent_step} reads {bound.relation}, which no entity it acts "
            "on holds as a `DayOffset`"
        )

    return written


def _linked_init_bounds(log: Log, offsets: _Offsets) -> list[DateConstraint]:
    """No `DayOffset` dates its entity before an entity it links to began."""

    inits = {
        record.new_id: record
        for record in log.records
        if isinstance(record, InitEvent)
    }
    constraints = []

    # An offset counts from its writing session, which the gaps already put
    # no earlier than the linked INIT's, so only a negative one can reach
    # before it.
    for (entity, _), offset in offsets.items():
        if offset.days >= 0:
            continue
        for target in inits[entity].links.values():
            constraints.append(
                DateConstraint(
                    inits[target].session, offset.session, lower=-offset.days
                )
            )

    return constraints


def _day_offsets(log: Log) -> _Offsets:
    """Per entity and relation, the `DayOffset` its INIT wrote."""

    offsets: dict[tuple[NodeId, str], _Offset] = {}

    # A `DayOffset` relation is written once, at its entity's INIT. A later
    # disclosure re-states it, still counting from the INIT's session.
    for record in log.records:
        if not isinstance(record, InitEvent):
            continue
        for relation, value in record.writes.items():
            if isinstance(value, DayOffset):
                offsets[record.new_id, relation] = _Offset(
                    record.session, int(value.payload)
                )

    return offsets
