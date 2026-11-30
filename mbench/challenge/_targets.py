from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from itertools import combinations
from typing import TYPE_CHECKING, NamedTuple

from mbench.challenge._anchors import (
    Anchors,
    anchors,
    near_entities,
    some_near_edit_legal,
)
from mbench.challenge._merge import SlotPoint
from mbench.challenge._paths import Hop, Paths
from mbench.challenge._recipes import (
    LURE,
    LURE_FAR_HOLDER,
    LURE_FRESH_HOLDER,
)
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
from mbench.core.legality.role_filters import Verdict, judge_gate
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import InitCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    Log,
    MutateEvent,
)
from mbench.core.step_groups import record_seqs
from mbench.core.values.contested import Contested
from mbench.core.values.factory import Factory, FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    BindingType,
    HopType,
    LoadedPack,
    MutateAction,
)

# Imported for types alone: the recorder reads this module's reasons.
if TYPE_CHECKING:
    from mbench.challenge._recorder import Recorder


class FilterReason(StrEnum):
    """Why the feasibility filter refuses a candidate: its first failing row."""

    # In the order the rows judge a candidate, which the report prints.

    NOT_ASKABLE = auto()
    NOT_NAMEABLE = auto()
    TOO_MANY_VERSIONS = auto()
    NO_ROOM_FOR_VERSIONS = auto()
    TOO_MANY_LURES = auto()
    # The cell needs lures injected, and the pack enables no recipe that
    # injects one for the candidate's binding type.
    NO_LURE_RECIPE = auto()
    # The answer fixed by a gate on the path. No rule computes it yet, so it
    # refuses nothing, but it is counted like every other reason.
    GATE_FIXED = auto()
    NO_ROOM_FOR_CONFLICT = auto()
    # Under absent, no near edit of the named entity's anchor is legal on
    # G_base, where injection could only make one illegal.
    NO_LEGAL_NEAR_EDIT = auto()
    GOLD_REPEATS_VERSION = auto()
    # A hop of the path reaches more than one entity, or none.
    PATH_FORKS = auto()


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
    # Whether one of them may be injected alone, as a top-up, a lure's
    # update or an agreeing double disclosure: one the shape check leaves.
    extendable: bool
    # Whether a question may ask the relation.
    askable: bool
    # The slot point just after each base READ disclosing the pair, in order.
    reads: tuple[SlotPoint, ...]
    # The READ windows: the stretches from a write of the pair to the last
    # READ of it before the next write, where a write would make that READ
    # untrue. One per write a READ follows.
    read_windows: int
    # The slot point just after the base's last touch a conflict must
    # follow: the pair's, a write or a READ, or, where legality reads the
    # relation, the whole entity's, which a conflict seals.
    last_touch: SlotPoint
    # The live sessions after the last touch: the ones a conflict may take,
    # if no top-up comes first.
    conflict_sessions: tuple[int, ...]
    # How many values, up to two, the pair could be contested to at the
    # base's end: off its chain, each a step from its latest value written
    # by an ActionType the owner doesn't state; for a status, two only if
    # two such moves share an initiator.
    contest_values: int


class LookalikeOrigin(StrEnum):
    """Where a lookalike of the named entity was made."""

    BACKBONE = auto()
    INJECTED = auto()


@dataclass(frozen=True)
class Lookalike:
    """An entity of the named one's type whose anchor is in its near zone."""

    entity: NodeId
    origin: LookalikeOrigin
    # Whether its path ends on the asked relation holding values, none of
    # them one the held pair holds: a lure, which the cell counts.
    lure: bool
    # The one entity its path, built like the named entity's, reaches: the
    # lookalike itself at hops 0; None where a hop forks or breaks.
    end: NodeId | None
    # The recipe that injected it; None for a backbone one.
    recipe: RecipeName | None = None


@dataclass(frozen=True)
class Candidate:
    """A possible target: the entity a question names, and the pair held."""

    named: NodeId
    named_type: str
    # Whether a question may name an entity of the type.
    nameable: bool
    # At the end of the path; at hops 0, the named entity itself.
    holder: HeldPair
    # The backbone's lookalikes of the named entity, in creation order.
    lookalikes: tuple[Lookalike, ...] = ()
    # Every value the lures' end pairs hold, which no write on the held pair
    # may take, so that each lure stays one.
    lure_values: frozenset[ValueClass] = frozenset()
    # The links from the named entity to the holder; empty at hops 0.
    path: tuple[Hop, ...] = ()
    # Whether a hop of the path reaches another entity besides the holder,
    # so that gold would rest on which one a reader took.
    forks: bool = False
    # Whether the hop link's role filter reads the asked relation, which can
    # skew the answers its holders take; None at hops 0.
    hop_filter_reads: bool | None = None
    # Whether the pack enables a recipe injecting a lure of the named entity
    # with the path.
    lures_injectable: bool = True
    # Whether some near edit of the named entity's anchor is legal on
    # G_base, its backbone lures the counted ones: what absent re-binds to.
    legal_near_edit: bool = True

    @property
    def binding_type(self) -> BindingType:
        """The named entity's type and its hop, which a lure's shape reads."""

        return _binding_type(self.named_type, self.path, self.holder.type)

    @property
    def lures(self) -> tuple[Lookalike, ...]:
        """The lookalikes that are lures, in creation order."""

        return tuple(
            lookalike for lookalike in self.lookalikes if lookalike.lure
        )


def candidates(
    base: Log, g_base: Graph, pack: LoadedPack, hops: int
) -> tuple[Candidate, ...]:
    """Every pair holding a value that the hops reach from a named entity."""

    # By the named entity's creation, then its path, then the relation.
    listed: list[Candidate] = []
    facts = _PairFacts(base, pack)
    by_type = anchors(base, g_base, pack)
    paths = Paths(g_base)
    filters = _link_filters(base)
    edits = _NearEdits(by_type)

    # The log's order is fixed before any draw, unlike the ids it allocated.
    for named, named_type in _created(base, pack):
        declared = pack.entity_types[named_type]
        near = near_entities(named, by_type.get(named_type, {}))
        for path, end in _walks(paths, named, hops):
            end_type = paths.type_of(end)
            for relation in pack.entity_types[end_type].relations:
                chain = g_base.update_chain((end, relation))
                if not chain:
                    continue
                held = _values(chain)
                lookalikes, lure_values = _lookalikes(
                    near, path, end_type, relation, held, g_base, paths
                )
                listed.append(
                    Candidate(
                        named,
                        named_type,
                        declared.nameable,
                        facts.held_pair(
                            end, end_type, relation, chain, lure_values
                        ),
                        lookalikes,
                        lure_values,
                        path,
                        forks=paths.end(named, path) != end,
                        hop_filter_reads=_hop_filter_reads(
                            named, path, end, end_type, relation, filters, pack
                        ),
                        lures_injectable=_lures_injectable(
                            pack, _binding_type(named_type, path, end_type)
                        ),
                        legal_near_edit=edits.some_legal(
                            named, named_type, lookalikes
                        ),
                    )
                )

    return tuple(listed)


def _binding_type(
    named_type: str, path: Sequence[Hop], holder_type: str
) -> BindingType:
    """The named type and the path's hop to the holder's type, if any."""

    if not path:
        return BindingType(named_type)
    (hop,) = path

    return BindingType(
        named_type, HopType(hop.link, hop.direction, holder_type)
    )


def _lures_injectable(pack: LoadedPack, binding: BindingType) -> bool:
    """Whether the pack enables some recipe making a lure for the binding."""

    # A far holder that no placement takes falls back on a fresh one, so
    # either recipe enabled may inject a lure.
    recipes = (
        (LURE,) if binding.hop is None else (LURE_FAR_HOLDER, LURE_FRESH_HOLDER)
    )

    return any(
        (recipe.name, binding) in pack.enabled_recipes for recipe in recipes
    )


class _NearEdits:
    """Whether some near edit of an anchor is legal, read once per lures."""

    def __init__(self, by_type: Mapping[str, Anchors]) -> None:
        """Read the anchors of G_base, per nameable type."""

        self._by_type = by_type
        self._legal: dict[tuple[NodeId, frozenset[NodeId]], bool] = {}

    def some_legal(
        self,
        named: NodeId,
        named_type: str,
        lookalikes: Sequence[Lookalike],
    ) -> bool:
        """Whether some near edit is legal, the backbone lures counted."""

        # An entity of a type no question names has no anchor to edit.
        of_type = self._by_type.get(named_type, {})
        if named not in of_type:
            return False

        # Base entities and their anchors stay in G_noisy, and a lookalike
        # no lure here stays uncounted, so injection only makes edits
        # illegal. Lures differ by path and relation, anchors don't.
        counted = frozenset(
            lookalike.entity for lookalike in lookalikes if lookalike.lure
        )
        key = (named, counted)
        if key not in self._legal:
            self._legal[key] = some_near_edit_legal(named, of_type, counted)

        return self._legal[key]


def _created(base: Log, pack: LoadedPack) -> Iterator[tuple[NodeId, str]]:
    """Every entity the base creates, with its type, in creation order."""

    for record in base.records:
        if isinstance(record, InitEvent):
            yield (
                record.new_id,
                pack.action_types[record.action_type].referent_type,
            )


def _walks(
    paths: Paths, named: NodeId, hops: int
) -> Iterator[tuple[tuple[Hop, ...], NodeId]]:
    """Every path of the hops from the named entity, and where it lands."""

    # A cell asks no more than one link.
    if hops == 0:
        yield (), named
        return

    for hop, end in paths.steps(named):
        yield (hop,), end


def _link_filters(base: Log) -> Mapping[Pair, str]:
    """Per link an INIT command named a role filter for, the filter."""

    named: dict[Pair, str] = {}

    for accepted in base.accepted:
        command = accepted.command
        if not isinstance(command, InitCommand):
            continue
        for record in accepted.records:
            if isinstance(record, InitEvent):
                for link, role_filter in command.filters.items():
                    named[record.new_id, link] = role_filter

    return named


def _hop_filter_reads(
    named: NodeId,
    path: Sequence[Hop],
    end: NodeId,
    end_type: str,
    relation: str,
    filters: Mapping[Pair, str],
    pack: LoadedPack,
) -> bool | None:
    """Whether the hop link's role filter reads the asked relation, if any."""

    # Hops 0 walk no link.
    if not path:
        return None

    # A link the command named no filter for, a copied one included, has
    # none to read anything.
    (hop,) = path
    role_filter = filters.get((hop.owner(named, end), hop.link))
    if role_filter is None:
        return False

    return relation in pack.filter_reads[role_filter].get(end_type, ())


class _PairFacts:
    """What the base did to each pair, read once for every candidate."""

    def __init__(self, base: Log, pack: LoadedPack) -> None:
        """Read the base's writes, touches, READs and liveness."""

        self._pack = pack
        self._last_writes = _last_writes(base)
        self._entity_touches = _last_entity_touches(base)
        self._starts_live = _starts_live(base, pack)
        self._reads = _reads(base)
        self._registry = fold_world(base.records, pack)

    def held_pair(
        self,
        entity: NodeId,
        entity_type: str,
        relation: str,
        chain: tuple[ValueNode, ...],
        lure_values: frozenset[ValueClass],
    ) -> HeldPair:
        """The pair's facts, its conflict's values kept off the lures'."""

        pack = self._pack
        last = self._last_writes[entity, relation]
        read = self._reads.get((entity, relation), _PairReads((), 0))
        touched = max((last, *read.points))
        # A conflict there seals the entity, which nothing may then act on,
        # its other pairs included.
        if relation in pack.relations_legality_reads[entity_type]:
            touched = max(touched, self._entity_touches[entity])
        entry = self._registry.entry(entity)
        assert entry is not None, entity
        starts_live = self._starts_live[entity]

        return HeldPair(
            entity,
            entity_type,
            relation,
            chain,
            last,
            tuple(session for session in starts_live if session > last.session),
            _writable(pack, entity_type, relation),
            _writable(pack, entity_type, relation, pack.disabled_mutates),
            relation in pack.entity_types[entity_type].askable,
            read.points,
            read.windows,
            touched,
            tuple(
                session for session in starts_live if session > touched.session
            ),
            # A conflict's two values are kept off the lures' too.
            _contest_values(
                entry, relation, _values(chain) | lure_values, pack
            ),
        )


def noisy_lookalikes(
    target: Candidate,
    merged: Log,
    g_noisy: Graph,
    pack: LoadedPack,
    injected: frozenset[NodeId],
) -> tuple[Lookalike, ...]:
    """The named entity's lookalikes in G_noisy, with origins, by creation."""

    # `injected` holds every entity an injection made.
    holder = target.holder
    near = near_entities(
        target.named, anchors(merged, g_noisy, pack)[target.named_type]
    )
    held = _values(g_noisy.update_chain((holder.entity, holder.relation)))

    lookalikes, _ = _lookalikes(
        near,
        target.path,
        holder.type,
        holder.relation,
        held,
        g_noisy,
        Paths(g_noisy),
        injected,
    )

    return lookalikes


def _lookalikes(
    near: Sequence[NodeId],
    path: Sequence[Hop],
    held_type: str,
    relation: str,
    held: frozenset[ValueClass],
    graph: Graph,
    paths: Paths,
    injected: frozenset[NodeId] = frozenset(),
) -> tuple[tuple[Lookalike, ...], frozenset[ValueClass]]:
    """The near entities as lookalikes, and the lures' values."""

    # `injected` holds every entity an injection made: none on G_base.
    lookalikes: list[Lookalike] = []
    lure_values: set[ValueClass] = set()

    # A lookalike's path is built like the named entity's: at hops 0 it ends
    # on the lookalike itself. Its end pair on the asked relation is the one
    # compared with the held pair, if the end is of the holder's type.
    for entity in near:
        end = paths.end(entity, path)
        values = (
            _values(graph.update_chain((end, relation)))
            if end is not None and paths.type_of(end) == held_type
            else frozenset()
        )
        # An INIT may leave the relation unwritten, and a lookalike holding
        # nothing on it offers no wrong answer.
        lure = bool(values) and values.isdisjoint(held)
        made = entity in injected
        lookalikes.append(
            Lookalike(
                entity,
                LookalikeOrigin.INJECTED if made else LookalikeOrigin.BACKBONE,
                lure,
                end,
                _recipe(path, end, injected) if made else None,
            )
        )
        if lure:
            lure_values.update(values)

    return tuple(lookalikes), frozenset(lure_values)


def _recipe(
    path: Sequence[Hop], end: NodeId | None, injected: frozenset[NodeId]
) -> RecipeName | None:
    """The recipe that injected a lookalike, read off where its path ends."""

    if not path:
        return LURE.name
    # Made with its end, which no other recipe makes; or linked to one the
    # backbone made.
    if end is not None:
        return (
            LURE_FRESH_HOLDER.name if end in injected else LURE_FAR_HOLDER.name
        )

    return None


def _values(chain: Sequence[ValueNode]) -> frozenset[ValueClass]:
    """Every value the chain holds, either side of a conflict."""

    # The backbone never writes a conflict, but G_noisy may hold one.
    return frozenset(
        member
        for node in chain
        for member in (
            node.value.members
            if isinstance(node.value, Contested)
            else (node.value,)
        )
    )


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
    asked: int,
    recorder: "Recorder",
) -> tuple[Candidate, ...]:
    """The candidates the filter keeps, in order, each judgement recorded."""

    # Asked is the index on the pair's chain of the version the question
    # asks, which the rows judging gold read.
    passed: list[Candidate] = []

    for candidate in listed:
        reason = _first_refusal(candidate, spec, numbers, asked)
        recorder.judged(reason)
        if reason is None:
            passed.append(candidate)

    return tuple(passed)


def base_touches(
    base: Log, pair: Pair
) -> tuple[SlotPoint | None, tuple[SlotPoint, ...]]:
    """Where the base last writes the pair, and where it READs it."""

    # Each the point just after; the write's None for a pair never written.
    read = _reads(base).get(pair, _PairReads((), 0))

    return _last_writes(base).get(pair), read.points


def _last_writes(base: Log) -> Mapping[Pair, SlotPoint]:
    """Per pair the base writes, the point just after its last write."""

    last: dict[Pair, SlotPoint] = {}

    for accepted, seqs in zip(base.accepted, record_seqs(base), strict=True):
        if seqs is None:
            continue
        for pair in written_pairs(accepted):
            last[pair] = SlotPoint(seqs.session, seqs.last)

    return last


def _last_entity_touches(base: Log) -> Mapping[NodeId, SlotPoint]:
    """Per entity the base acts on, the point just after its last touch."""

    last: dict[NodeId, SlotPoint] = {}

    for accepted, seqs in zip(base.accepted, record_seqs(base), strict=True):
        if seqs is None:
            continue
        for entity in _touched_entities(accepted):
            last[entity] = SlotPoint(seqs.session, seqs.last)

    return last


def _touched_entities(accepted: AcceptedCommand) -> Iterator[NodeId]:
    """Every entity the command acts on, as sealing reads it."""

    # An event's referent, an INIT's endpoints, which its derivations and
    # copied links read through, and a disclosure's entity.
    for record in accepted.records:
        match record:
            case InitEvent():
                yield record.new_id
                yield from record.links.values()
            case MutateEvent(referent=entity) | Disclosure(entity=entity):
                yield entity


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


def _writable(
    pack: LoadedPack,
    entity_type: str,
    relation: str,
    left_out: tuple[str, ...] = (),
) -> bool:
    """Whether a MUTATE of the pack, bar those left out, writes the pair."""

    return any(
        isinstance(action, MutateAction)
        and action.referent_type == entity_type
        and action.relation == relation
        and name not in left_out
        for name, action in pack.action_types.items()
    )


def _contest_values(
    entry: Entry,
    relation: str,
    avoided: frozenset[ValueClass],
    pack: LoadedPack,
) -> int:
    """How many values, up to two, the pair could be contested to now."""

    current = true_value(entry, relation)
    if current is None:
        return 0
    if relation == pack.entity_types[entry.type].status:
        return _contest_moves(entry, relation, current, avoided, pack)
    if (entry.type, relation) not in pack.step_samplers:
        return 0

    # Drawn off a growing avoid-list until two pass or none is left, so the
    # count doesn't rest on the seed, only which values are found.
    factory = Factory(0, pack)
    drawn = set(avoided)
    found = 0
    while found < 2:
        value = factory.next_value(entry, relation, {relation: drawn})
        if isinstance(value, FillRefusal):
            break
        drawn.add(value)
        writer = pack.action_for(entry.type, relation, (current, value))
        if writer is not None and pack.passes_owner_rule(writer.name):
            found += 1

    return found


def _contest_moves(
    entry: Entry,
    relation: str,
    current: ValueClass,
    avoided: frozenset[ValueClass],
    pack: LoadedPack,
) -> int:
    """How many moves, up to two, the status could be contested by now."""

    # Every move from the current status to one avoided by none, legal now.
    moves = [
        action
        for action in pack.action_types.values()
        if isinstance(action, MutateAction)
        and action.referent_type == entry.type
        and action.relation == relation
        and action.fixes is not None
        and action.fixes not in avoided
        and action.takes((current, action.fixes))
        and judge_gate(entry, action.gate) is Verdict.PASS
    ]

    # The event takes one initiator, so the two moves must share one with a
    # step the owner doesn't state; and the values differ, so the two moves
    # end in different statuses.
    if any(
        first.fixes != second.fixes
        and pack.shared_initiators(first.name, second.name)
        for first, second in combinations(moves, 2)
    ):
        return 2

    return min(len(moves), 1)


def _first_refusal(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """The candidate's first failing filter row, or None if it is kept."""

    for row in _ROWS:
        reason = row(candidate, spec, numbers, asked)
        if reason is not None:
            return reason

    return None


def _askable(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a relation no question may ask."""

    return None if candidate.holder.askable else FilterReason.NOT_ASKABLE


def _nameable(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a named entity of a type no question may name."""

    return None if candidate.nameable else FilterReason.NOT_NAMEABLE


def _versions_fit(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a pair the backbone already gave more values than the cell."""

    # Injection only adds values, so the cell can't be reached from above.
    if len(candidate.holder.chain) > spec.versions:
        return FilterReason.TOO_MANY_VERSIONS

    return None


def _room_for_versions(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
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
    # last write that the holder starts live. A once relation takes none,
    # nor a pair whose MUTATEs no injection may mirror.
    if (
        not holder.extendable
        or missing > numbers.update_slots
        or len(holder.live_sessions) < missing
    ):
        return FilterReason.NO_ROOM_FOR_VERSIONS

    return None


def _lures_fit(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a named entity the backbone gave more lures than the cell."""

    # Injection only adds lures, so the cell can't be reached from above.
    if len(candidate.lures) > spec.lures:
        return FilterReason.TOO_MANY_LURES

    return None


def _room_for_lures(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a named entity short of lures that no enabled recipe injects."""

    if len(candidate.lures) < spec.lures and not candidate.lures_injectable:
        return FilterReason.NO_LURE_RECIPE

    return None


def _room_for_conflict(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a pair a conflict can't be the last word on."""

    if spec.status is not Status.CONFLICTING:
        return None

    # The conflict changes the pair, so a once relation takes none; it goes
    # after the pair's last touch, which a later statement would resolve,
    # on a holder still live; and its two values are both new.
    holder = candidate.holder
    # It also follows the top-ups, so their room is counted with its own:
    # a live session for each, then the latest, after the last touch, for
    # it. Each top-up keeps that much back.
    missing = max(spec.versions - len(holder.chain), 0)
    if (
        not holder.writable
        or not holder.conflict_sessions
        or len(holder.live_sessions) < missing + 1
        or holder.contest_values < 2
    ):
        return FilterReason.NO_ROOM_FOR_CONFLICT

    return None


def _legal_near_edit(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse, under absent, an anchor with no near edit legal on G_base."""

    # Injection can only make an edit illegal, so one illegal here is
    # illegal on G_noisy too; one legal here may still fail there.
    if spec.status is Status.ABSENT and not candidate.legal_near_edit:
        return FilterReason.NO_LEGAL_NEAR_EDIT

    return None


def _gold_fresh(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a backbone gold value another version on the pair also holds."""

    # Past the backbone's versions, gold is a top-up, which differs from
    # every earlier version by its recipe; later top-ups differ from it in
    # turn. Under conflicting, gold is the conflict, whose two values are
    # new by its recipe too.
    chain = candidate.holder.chain
    if asked >= len(chain) or spec.status is Status.CONFLICTING:
        return None

    # Older or later: an answer naming a later version, the latest
    # included, would otherwise score correct.
    others = {node.value for index, node in enumerate(chain) if index != asked}
    if chain[asked].value in others:
        return FilterReason.GOLD_REPEATS_VERSION

    return None


def _gate_fixed(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse an answer a gate on the path fixes: no rule says one does yet."""

    return None


def _single_valued(
    candidate: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    asked: int,
) -> FilterReason | None:
    """Refuse a path whose hops don't each reach exactly one entity."""

    # Gold is read by walking the path, so a fork leaves it undefined.
    return FilterReason.PATH_FORKS if candidate.forks else None


# The last argument is the index of the version asked.
type _Row = Callable[
    [Candidate, ChallengeSpec, ChallengeNumbers, int], FilterReason | None
]

# In the order a candidate is judged: its reason is the first row it fails.
# One per reason, in `FilterReason`'s order.
_ROWS: tuple[_Row, ...] = (
    _askable,
    _nameable,
    _versions_fit,
    _room_for_versions,
    _lures_fit,
    _room_for_lures,
    _gate_fixed,
    _room_for_conflict,
    _legal_near_edit,
    _gold_fresh,
    _single_valued,
)
