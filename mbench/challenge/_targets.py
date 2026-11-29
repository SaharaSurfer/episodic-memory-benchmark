from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING, NamedTuple

from mbench.challenge._merge import SlotPoint
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import Graph, Pair, ValueNode
from mbench.core.folds.registry import (
    Entry,
    Liveness,
    Registry,
    fold_world,
    liveness,
    true_value,
)
from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    Log,
    MutateEvent,
)
from mbench.core.step_groups import record_seqs
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.spec import LoadedPack, MutateAction

# Imported for types alone: the recorder reads this module's reasons.
if TYPE_CHECKING:
    from mbench.challenge._recorder import Recorder


class FilterReason(StrEnum):
    """Why the feasibility filter refuses a candidate: its first failing row."""

    NOT_ASKABLE = auto()
    NOT_NAMEABLE = auto()
    TOO_MANY_VERSIONS = auto()
    NO_ROOM_FOR_VERSIONS = auto()
    NO_ROOM_FOR_CONFLICT = auto()
    GOLD_REPEATS_VERSION = auto()


@dataclass(frozen=True)
class HeldPair:
    """The pair a candidate asks about, and what the backbone did to it."""

    # The entity holding the value.
    entity: NodeId
    type: str
    relation: str
    # The backbone's value nodes on the pair, oldest first.
    chain: tuple[ValueNode, ...]
    # The slot point just after the base command last writing the pair.
    last_write: SlotPoint
    # The base's sessions after the last write's that the entity starts
    # live, in order: the ones a top-up may take.
    live_sessions: tuple[int, ...]
    # Whether some MUTATE of the pack writes the pair.
    writable: bool
    # Whether a question may ask the relation.
    askable: bool
    # The slot point just after each base READ disclosing the pair, in order.
    reads: tuple[SlotPoint, ...]
    # The READ windows: the stretches from a write of the pair to the last
    # READ of it before the next write, where a write would make that READ
    # untrue. One per write a READ follows.
    read_windows: int
    # The live sessions after the pair's last touch, a write or a READ: the
    # ones a conflict may take, if no top-up comes first.
    conflict_sessions: tuple[int, ...]
    # How many values, up to two, the pair could be contested to at the
    # base's end: off its chain, each a step from its latest value written
    # by an ActionType the owner doesn't state.
    contest_values: int


@dataclass(frozen=True)
class Candidate:
    """A possible target: the entity a question names, and the pair held."""

    named: NodeId
    named_type: str
    # Whether a question may name an entity of the type.
    nameable: bool
    # At hops 0, held by the named entity itself.
    holder: HeldPair


def candidates(
    base: Log, g_base: Graph, pack: LoadedPack
) -> tuple[Candidate, ...]:
    """Every pair holding a value in G_base, by creation, then relation."""

    listed: list[Candidate] = []
    last_writes = _last_writes(base)
    starts_live = _starts_live(base, pack)
    reads = _reads(base)
    registry = fold_world(base.records, pack)

    # The log's order is fixed before any draw, unlike the ids it allocated.
    for record in base.records:
        if not isinstance(record, InitEvent):
            continue

        entity_type = pack.action_types[record.action_type].referent_type
        declared = pack.entity_types[entity_type]
        for relation in declared.relations:
            chain = g_base.update_chain((record.new_id, relation))
            if not chain:
                continue

            last = last_writes[record.new_id, relation]
            read = reads.get((record.new_id, relation), _PairReads((), 0))
            touched = max((last, *read.points)).session
            entry = registry.entry(record.new_id)
            assert entry is not None, record.new_id
            holder = HeldPair(
                record.new_id,
                entity_type,
                relation,
                chain,
                last,
                tuple(
                    session
                    for session in starts_live[record.new_id]
                    if session > last.session
                ),
                _writable(pack, entity_type, relation),
                relation in declared.askable,
                read.points,
                read.windows,
                tuple(
                    session
                    for session in starts_live[record.new_id]
                    if session > touched
                ),
                _contest_values(entry, relation, chain, pack),
            )
            listed.append(
                Candidate(record.new_id, entity_type, declared.nameable, holder)
            )

    return tuple(listed)


def written_pairs(accepted: AcceptedCommand) -> Iterator[Pair]:
    """Every pair the command's events write."""

    for record in accepted.records:
        match record:
            case InitEvent(new_id=entity) | MutateEvent(referent=entity):
                for relation in record.writes:
                    yield entity, relation


def kept(
    listed: Sequence[Candidate],
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    recorder: "Recorder",
) -> tuple[Candidate, ...]:
    """The candidates the filter keeps, in order, each judgement recorded."""

    passed: list[Candidate] = []

    for candidate in listed:
        reason = _first_refusal(candidate, spec, numbers)
        recorder.judged(reason)
        if reason is None:
            passed.append(candidate)

    return tuple(passed)


def _last_writes(base: Log) -> Mapping[Pair, SlotPoint]:
    """Per pair the base writes, the point just after its last write."""

    last: dict[Pair, SlotPoint] = {}

    for accepted, seqs in zip(base.accepted, record_seqs(base), strict=True):
        if seqs is None:
            continue
        for pair in written_pairs(accepted):
            last[pair] = SlotPoint(seqs.session, seqs.last)

    return last


class _PairReads(NamedTuple):
    """The base READs of one pair: the point after each, and their windows."""

    points: tuple[SlotPoint, ...]
    windows: int


def _reads(base: Log) -> Mapping[Pair, _PairReads]:
    """Per pair a base READ discloses, its READs and their windows."""

    points: dict[Pair, list[SlotPoint]] = defaultdict(list)
    windows: Counter[Pair] = Counter()
    # The pairs read since their last write: a later READ of one is in the
    # window the first opened.
    read_since_write: set[Pair] = set()

    for accepted, seqs in zip(base.accepted, record_seqs(base), strict=True):
        if seqs is None:
            continue
        read_since_write.difference_update(written_pairs(accepted))
        if not isinstance(accepted.command, ReadCommand):
            continue

        for record in accepted.records:
            if not isinstance(record, Disclosure):
                continue
            pair = (record.entity, record.relation)
            points[pair].append(SlotPoint(seqs.session, seqs.last))
            if pair not in read_since_write:
                windows[pair] += 1
                read_since_write.add(pair)

    return {
        pair: _PairReads(tuple(points[pair]), windows[pair]) for pair in points
    }


def _starts_live(base: Log, pack: LoadedPack) -> Mapping[NodeId, list[int]]:
    """Per entity of the base, the sessions it is live at the start of."""

    live: dict[NodeId, list[int]] = defaultdict(list)
    registry = Registry()
    records = iter(base.records)
    pending = next(records, None)

    # The base's records run in session order, so each session's registry
    # at its start is the one after every record of the sessions before.
    for session in sorted(base.sessions):
        while pending is not None and pending.session < session:
            registry = fold_world((pending,), pack, registry)
            pending = next(records, None)

        for entry in registry.entries():
            if liveness(entry, pack) is Liveness.LIVE:
                live[entry.id].append(session)

    return live


def _writable(pack: LoadedPack, entity_type: str, relation: str) -> bool:
    """Whether any MUTATE of the pack writes the relation of the type."""

    return any(
        isinstance(action, MutateAction)
        and action.referent_type == entity_type
        and action.relation == relation
        for action in pack.action_types.values()
    )


def _contest_values(
    entry: Entry, relation: str, chain: Sequence[ValueNode], pack: LoadedPack
) -> int:
    """How many values, up to two, the pair could be contested to now."""

    # A status is contested by two of its moves, whose steps must share an
    # initiator; this count draws no moves, so a status has none.
    if (entry.type, relation) not in pack.step_samplers:
        return 0
    current = true_value(entry, relation)
    if current is None:
        return 0

    # Drawn off a growing avoid-list until two pass or none is left, so the
    # count doesn't rest on the seed, only which values are found.
    factory = Factory(0, pack)
    avoided = {node.value for node in chain}
    found = 0
    while found < 2:
        value = factory.next_value(entry, relation, {relation: avoided})
        if isinstance(value, FillRefusal):
            break
        avoided.add(value)
        writer = pack.action_for(entry.type, relation, (current, value))
        if writer is not None and pack.passes_owner_rule(writer.name):
            found += 1

    return found


def _first_refusal(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """The candidate's first failing filter row, or None if it is kept."""

    for row in _ROWS:
        reason = row(candidate, spec, numbers)
        if reason is not None:
            return reason

    return None


def _askable(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """Refuse a relation no question may ask."""

    return None if candidate.holder.askable else FilterReason.NOT_ASKABLE


def _nameable(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """Refuse a named entity of a type no question may name."""

    return None if candidate.nameable else FilterReason.NOT_NAMEABLE


def _versions_fit(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """Refuse a pair the backbone already gave more values than the cell."""

    # Injection only adds values, so the cell can't be reached from above.
    if len(candidate.holder.chain) > spec.versions:
        return FilterReason.TOO_MANY_VERSIONS

    return None


def _room_for_versions(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """Refuse a short pair the top-ups the budget holds can't fill."""

    holder = candidate.holder
    missing = spec.versions - len(holder.chain)
    # A pair meeting the cell needs no write, so nothing has to write it.
    if missing <= 0:
        return None

    # Each missing version is a top-up filling an update slot. The core
    # refuses a second write on a pair in one session, and any write on a
    # terminal entity, so each also needs a session of its own after the
    # last write that the holder starts live. A once relation takes none.
    if (
        not holder.writable
        or missing > numbers.update_slots
        or len(holder.live_sessions) < missing
    ):
        return FilterReason.NO_ROOM_FOR_VERSIONS

    return None


def _room_for_conflict(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """Refuse a pair a conflict can't be the last word on."""

    if spec.status is not Status.CONFLICTING:
        return None

    # The conflict changes the pair, so a once relation takes none; it goes
    # after the pair's last touch, which a later statement would resolve,
    # on a holder still live; and its two values are both new.
    holder = candidate.holder
    if (
        not holder.writable
        or not holder.conflict_sessions
        or holder.contest_values < 2
    ):
        return FilterReason.NO_ROOM_FOR_CONFLICT

    return None


def _gold_fresh(
    candidate: Candidate, spec: ChallengeSpec, numbers: ChallengeNumbers
) -> FilterReason | None:
    """Refuse a backbone gold value that an older version also held."""

    # Short of the cell, gold is a top-up, which differs from every earlier
    # version by its recipe. Under conflicting, gold is the conflict, whose
    # two values are new by its recipe too.
    if (
        len(candidate.holder.chain) < spec.versions
        or spec.status is Status.CONFLICTING
    ):
        return None

    *older, gold = candidate.holder.chain
    if gold.value in {node.value for node in older}:
        return FilterReason.GOLD_REPEATS_VERSION

    return None


type _Row = Callable[
    [Candidate, ChallengeSpec, ChallengeNumbers], FilterReason | None
]

# In the order a candidate is judged: its reason is the first row it fails.
_ROWS: tuple[_Row, ...] = (
    _askable,
    _nameable,
    _versions_fit,
    _room_for_versions,
    _room_for_conflict,
    _gold_fresh,
)
