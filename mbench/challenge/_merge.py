from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import NamedTuple

from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.step_groups import record_seqs
from mbench.packs.spec import DecoyEntry


@dataclass(frozen=True, order=True)
class SlotPoint:
    """Where an injected command goes: in a session, after a base record."""

    session: int
    # -1 for the session's start, else the sequence number in the session of
    # the last record of the base step group it follows.
    after: int


class SlotKind(StrEnum):
    """The kind of budget slot an injected command fills."""

    # One MUTATE and its default disclosure.
    UPDATE = auto()
    # One INIT and its default disclosures.
    INIT = auto()
    # One MUTATE disclosed by two sources.
    DOUBLE_DISCLOSURE = auto()


@dataclass(frozen=True)
class Slot:
    """One budget slot: its kind, and its place among the slots of the kind."""

    kind: SlotKind
    index: int


@dataclass(frozen=True)
class Injection:
    """An injected command, the slot it fills, and where it goes."""

    point: SlotPoint
    slot: Slot
    accepted: AcceptedCommand
    # A status conflict's second move mirrors a step of its own; the first's
    # is the accepted command's.
    second_mirrored: IntentStep | None = None
    # For a step injected alone, the session its mirrored steps' windows and
    # ETAs count from: its entity's latest write in an earlier session, fixed
    # at placement so a write injected later between the two moves neither
    # the window nor the ETA.
    counted_from: int | None = None
    # The entry of the decoy mix it was placed for, each of a decoy's
    # commands alike; None for one the cell needs.
    decoy: DecoyEntry | None = None

    @property
    def mirrored(self) -> tuple[IntentStep, ...]:
        """Every intent step the injection mirrored, in its values' order."""

        return tuple(
            step
            for step in (self.accepted.intent_step, self.second_mirrored)
            if step is not None
        )


def made(injections: Iterable[Injection]) -> frozenset[NodeId]:
    """Every entity the injections made."""

    return frozenset(
        record.new_id
        for injection in injections
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    )


@dataclass(frozen=True)
class Origin:
    """Where a merged record comes from: the base, or an injection's slot."""

    # None for a base record.
    slot: Slot | None = None


@dataclass(frozen=True)
class Merged:
    """The merged log, and the origin of each of its records."""

    log: Log
    # One per record of the log, in its order.
    origins: tuple[Origin, ...]


def merge(base: Log, injections: Sequence[Injection]) -> Merged:
    """The base log with the injections at their slot points, in order."""

    ordered = sorted(_keyed(base, injections), key=lambda keyed: keyed.key)

    accepted = tuple(keyed.accepted for keyed in ordered)
    origins = tuple(
        keyed.origin for keyed in ordered for _ in keyed.accepted.records
    )

    # Every injected record goes into a session the base already has.
    return Merged(Log(accepted, base.sessions), origins)


def merged_before(
    base: Log, injections: Sequence[Injection], point: SlotPoint
) -> tuple[AcceptedCommand, ...]:
    """The merged commands a new injection at the point would follow."""

    return _split(base, injections, point)[0]


def merged_after(
    base: Log, injections: Sequence[Injection], point: SlotPoint
) -> tuple[AcceptedCommand, ...]:
    """The merged commands a new injection at the point would precede."""

    return _split(base, injections, point)[1]


def _split(
    base: Log, injections: Sequence[Injection], point: SlotPoint
) -> tuple[tuple[AcceptedCommand, ...], tuple[AcceptedCommand, ...]]:
    """The merged commands before a new injection at the point, and after."""

    # A new injection goes after every earlier one at its point, so no
    # command sorts equal to it.
    new = _Key(point.session, point.after, _INJECTED, len(injections))
    ordered = sorted(_keyed(base, injections), key=lambda keyed: keyed.key)

    return (
        tuple(keyed.accepted for keyed in ordered if keyed.key < new),
        tuple(keyed.accepted for keyed in ordered if keyed.key > new),
    )


# Base records sort before injected ones at the same point.
_BASE = 0
_INJECTED = 1


class _Key(NamedTuple):
    """Where a command sorts: by session, then by its place in the base."""

    session: int
    # A base command's first sequence number, or an injection's `after`.
    after_or_seq: int
    origin: int
    # Base order for a base command, placement order for an injection.
    order: int


class _Keyed(NamedTuple):
    """A command of the merge, with its sort key and its origin."""

    key: _Key
    accepted: AcceptedCommand
    origin: Origin


def _keyed(base: Log, injections: Sequence[Injection]) -> Iterator[_Keyed]:
    """Every base command, then every injection, each with its sort key."""

    # Per session, the seq the next base record would take.
    following: dict[int, int] = {}
    placed = zip(base.accepted, record_seqs(base), strict=True)

    for order, (accepted, seqs) in enumerate(placed):
        # A command with no record sorts where its next record would be.
        if seqs is None:
            session = accepted.command.session
            seq = following.get(session, 0)
        else:
            session, seq = seqs.session, seqs.first
            following[session] = seqs.last + 1

        yield _Keyed(_Key(session, seq, _BASE, order), accepted, Origin())

    for order, injection in enumerate(injections):
        point = injection.point
        key = _Key(point.session, point.after, _INJECTED, order)

        yield _Keyed(key, injection.accepted, Origin(injection.slot))
