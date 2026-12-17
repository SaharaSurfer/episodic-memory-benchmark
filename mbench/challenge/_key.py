from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.challenge._absence import Absence
from mbench.challenge._targets import Candidate, Lookalike
from mbench.challenge.cue import CueFallback, CueForm
from mbench.challenge.draw import DatedPosition, EvidencePosition, position_of
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.core.answer_schema import AskedRelation
from mbench.core.folds.dated_values import DatedValues
from mbench.core.folds.graph import EdgeKind, Graph, Pair, ValueNode
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.records.log import SessionRow
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import Hop


class Provenance(StrEnum):
    """Whether the backbone made a node, or an injection did."""

    BACKBONE = auto()
    INJECTED = auto()


@dataclass(frozen=True)
class Version:
    """One value a pair held, and what wrote it."""

    value: ValueClass
    origin: Provenance


@dataclass(frozen=True)
class OtherHolder:
    """An entity of the held pair's type and relation, neither H nor a lure.

    Made by the backbone, a far sibling or a lookalike that is no lure; made
    by an injection, a decoy.
    """

    entity: NodeId
    origin: Provenance
    # Every value it held on the relation, oldest first.
    versions: tuple[Version, ...]


@dataclass(frozen=True)
class Covariates:
    """What the analysis reads accuracy against, beside the cell."""

    # The third of the scenario the version asked's session is in, on the
    # finished history; under absent, the source lure's.
    evidence_position: EvidencePosition
    # Where on the chain the version asked is.
    dated_position: DatedPosition
    # At hops 1, whether the hop link's role filter reads the asked relation;
    # None at hops 0.
    hop_filter_reads: bool | None
    # How many other holders held gold, either value of a conflict's, at
    # some version, a day offset counted by the day it names; None under
    # absent, which has no gold.
    coincidences: int | None


@dataclass(frozen=True)
class EvaluationKey:
    """What evaluation reads: the answer, and everything it could be.

    Where the relation asked is of class `DayOffset`, every value of it
    held here is the `CalendarDate` it names: offsets on two entities
    count from two sessions, so only their days compare.
    """

    # One value; under conflicting, the set of the two contested; under
    # absent, None.
    gold: ValueClass | frozenset[ValueClass] | None
    # Every session a gold value node was written or re-said in, in order;
    # under conflicting, the conflict's alone; empty under absent.
    gold_sessions: tuple[int, ...]
    # The session the hop link was disclosed in; None at hops 0 and under
    # absent.
    link_session: int | None
    # Every session disclosing H's pair, a lure's end pair, a lure's path or
    # the hop link, or making N, a lure's lookalike of N or an `event_other`
    # cue's entity, in order; under absent, the source lure's as a lure's.
    oracle_sessions: tuple[int, ...]
    # Every lookalike of the named entity, with its origin, by creation;
    # under absent, of the source lure.
    lookalikes: tuple[Lookalike, ...]
    # Per lookalike, and the source lure under absent, the sessions it
    # appears in, in order.
    appearances: Mapping[NodeId, tuple[int, ...]]
    # Per lure, and the source lure under absent, the values its end pair
    # held on the asked relation, oldest first.
    lure_values: Mapping[NodeId, tuple[ValueClass, ...]]
    # H's versions but the one asked, oldest first; empty under absent.
    other_versions: tuple[Version, ...]
    # Every other entity holding values on the asked relation of H's type,
    # by creation.
    other_holders: tuple[OtherHolder, ...]
    # H's type and the relation asked; under absent, where no H exists, the
    # pair the build targeted.
    asked: AskedRelation
    covariates: Covariates
    # Under dated mode, the cue's form, and each form ranked above it that
    # named no cue; None and empty under latest.
    cue_form: CueForm | None
    cue_fallbacks: tuple[CueFallback, ...]
    # The entity the question names; None under absent, where none exists.
    named: NodeId | None
    status: Status
    # The version asked, counted from 1 along H's pair; under conflicting,
    # the conflict, which follows the cell's versions.
    version_asked: int
    hops: int
    # Under absent, what the question's named entity was re-bound from.
    absence: Absence | None

    def __post_init__(self) -> None:
        """Hold the mappings read-only."""

        freeze_fields(self)

    @property
    def evidence(self) -> tuple[int, ...]:
        """The gold node's sessions and the link's, in order."""

        # The link's session may also be a gold node's, where H was created
        # by the INIT that wrote the link.
        link = () if self.link_session is None else (self.link_session,)

        return tuple(sorted({*self.gold_sessions, *link}))

    @property
    def golds(self) -> frozenset[ValueClass]:
        """Gold as values: the one, the conflict's two sides, or none."""

        if isinstance(self.gold, frozenset):
            return self.gold
        if self.gold is None:
            return frozenset()

        return frozenset({self.gold})

    @property
    def lookalike_sessions(self) -> tuple[int, ...]:
        """Every session a lookalike appears in, the source lure's too."""

        return tuple(
            sorted(
                {
                    session
                    for sessions in self.appearances.values()
                    for session in sessions
                }
            )
        )


@dataclass(frozen=True)
class Asked:
    """What the question asks, as challenge construction drew it."""

    spec: ChallengeSpec
    # The index on H's chain of the version asked.
    index: int
    dated_position: DatedPosition
    # Under dated mode, the cue's form and its fallbacks.
    cue_form: CueForm | None
    cue_fallbacks: tuple[CueFallback, ...]
    # The entity an `event_other` cue names; None for any other cue, and
    # under latest mode.
    cue_entity: NodeId | None


def evaluation_key(
    target: Candidate,
    asked: Asked,
    gold: frozenset[ValueNode],
    g_noisy: Graph,
    g_base: Graph,
    lookalikes: tuple[Lookalike, ...],
    absent: Absence | None,
    sessions: int,
    rows: Mapping[int, SessionRow],
) -> EvaluationKey:
    """The key, read once off G_noisy, G_base for origins, and the target."""

    # `sessions` is the scenario's length, which a last session holding no
    # disclosure leaves G_noisy short of. `rows` are the dated log's
    # session rows, which a day offset is counted from.

    # `gold` is the version asked's nodes on H's pair, a conflict's two;
    # under absent, the source lure's, which only placed the evidence.
    graph = _Read(g_noisy, g_base, rows)
    holder = target.holder
    pair = (holder.entity, holder.relation)
    lures = tuple(lookalike for lookalike in lookalikes if lookalike.lure)

    # The source lure is scored as a lure: its end pair is H's, its path
    # the hop link.
    link_session = graph.link_session(target.path, target.named, holder.entity)
    link_sessions = [link_session]
    oracle = set(graph.said(pair))
    for lure in lures:
        assert lure.end is not None, lure
        oracle.update(graph.said((lure.end, holder.relation)))
        link_sessions.append(
            graph.link_session(target.path, lure.entity, lure.end)
        )
    oracle.update(session for session in link_sessions if session is not None)
    # The graph names an entity by its id, and its anchor only in the
    # session making it: so N, each lure's lookalike of N, and the cue's
    # entity are identified from the oracle alone, and N's anchor is not
    # the only one shown. Under absent, N is the source lure.
    named = [target.named, *(lure.entity for lure in lures)]
    if asked.cue_entity is not None:
        named.append(asked.cue_entity)
    oracle.update(g_noisy.occurred_in(entity) for entity in named)

    appearances = {
        lookalike.entity: graph.appearances(lookalike.entity)
        for lookalike in lookalikes
    }
    lure_values = {
        lure.entity: graph.values((lure.end, holder.relation))
        for lure in lures
        if lure.end is not None
    }
    if absent is not None:
        source = absent.source_lure
        appearances[source] = graph.appearances(source)
        lure_values[source] = graph.values(pair)

    # H and the lures' ends hold what the question and its lures ask.
    taken = {holder.entity, *(lure.end for lure in lures)}
    others = tuple(
        OtherHolder(entity, graph.origin(entity), versions)
        for entity in graph.of_type(holder.type)
        if entity not in taken
        and (versions := graph.versions((entity, holder.relation)))
    )

    (gold_session,) = {g_noisy.occurred_in(node.id) for node in gold}
    # A conflict's two nodes share their session, and neither is said again.
    gold_sessions = tuple(
        sorted(
            {session for node in gold for session in graph.node_said(node.id)}
        )
    )
    held = frozenset(graph.value(node) for node in gold)
    # Counted on the key's values, so a day offset by the day it names; a
    # conflict's two nodes each hold one side.
    coincidences = sum(
        not held.isdisjoint(version.value for version in other.versions)
        for other in others
    )

    return EvaluationKey(
        gold=_gold(held) if absent is None else None,
        gold_sessions=() if absent is not None else gold_sessions,
        link_session=None if absent is not None else link_session,
        oracle_sessions=tuple(sorted(oracle)),
        lookalikes=lookalikes,
        appearances=appearances,
        lure_values=lure_values,
        other_versions=(
            ()
            if absent is not None
            else tuple(
                Version(graph.value(node), graph.origin(node.id))
                for node in g_noisy.update_chain(pair)
                if node not in gold
            )
        ),
        other_holders=others,
        asked=AskedRelation(holder.type, holder.relation),
        covariates=Covariates(
            evidence_position=position_of(gold_session, sessions),
            dated_position=asked.dated_position,
            hop_filter_reads=target.hop_filter_reads,
            coincidences=None if absent is not None else coincidences,
        ),
        cue_form=asked.cue_form,
        cue_fallbacks=asked.cue_fallbacks,
        named=None if absent is not None else target.named,
        status=asked.spec.status,
        version_asked=(
            asked.spec.versions + 1
            if asked.spec.status is Status.CONFLICTING
            else asked.index + 1
        ),
        hops=asked.spec.hops,
        absence=absent,
    )


def _gold(values: frozenset[ValueClass]) -> ValueClass | frozenset[ValueClass]:
    """The value asked; a conflict's two as their set."""

    if len(values) > 1:
        return values
    (value,) = values

    return value


class _Read:
    """G_noisy read for the key, each node's origin told by G_base."""

    def __init__(
        self, g_noisy: Graph, g_base: Graph, rows: Mapping[int, SessionRow]
    ) -> None:
        """Index the edges each entity has, and what the backbone made."""

        self._graph = g_noisy
        self._dated = DatedValues(g_noisy, rows)
        # Node ids are kept from G_base to G_noisy, so a node G_base holds
        # is the backbone's.
        self._base = frozenset(
            {node.id for node in g_base.entity_nodes()}
            | {node.id for node in g_base.value_nodes()}
        )
        # Per entity, the sessions its own nodes and its links entered.
        self._entered: dict[NodeId, set[int]] = defaultdict(set)
        for edge in g_noisy.edges():
            if edge.kind is EdgeKind.STRUCTURAL:
                assert isinstance(edge.target, str), edge
                # A link is disclosed with the INIT of the entity it leaves.
                session = g_noisy.occurred_in(edge.source)
                self._entered[edge.source].add(session)
                self._entered[NodeId(edge.target)].add(session)
            elif edge.kind is EdgeKind.VALUE:
                assert isinstance(edge.target, str), edge
                node = NodeId(edge.target)
                self._entered[edge.source].update(self.node_said(node))

    def value(self, node: ValueNode) -> ValueClass:
        """The node's value as the key holds it: an offset as its day."""

        return self._dated.value(node.id)

    def origin(self, node: NodeId) -> Provenance:
        """Whether the backbone made the node, or an injection did."""

        if node in self._base:
            return Provenance.BACKBONE

        return Provenance.INJECTED

    def node_said(self, node: NodeId) -> tuple[int, ...]:
        """The session the value node was written in, then each re-saying."""

        return (self._graph.occurred_in(node), *self._graph.mentions(node))

    def said(self, pair: Pair) -> Iterable[int]:
        """Every session a value of the pair was written or re-said in."""

        for node in self._graph.update_chain(pair):
            yield from self.node_said(node.id)

    def link_session(
        self, path: tuple[Hop, ...], start: NodeId, end: NodeId
    ) -> int | None:
        """The session the path's one link was disclosed in; none at hops 0."""

        # A link is disclosed once, by the INIT of the entity it leaves, so a
        # reader finds the holder only through that session.
        if not path:
            return None
        (hop,) = path

        return self._graph.occurred_in(hop.owner(start, end))

    def appearances(self, entity: NodeId) -> tuple[int, ...]:
        """The sessions the entity, a value of it or a link of it entered."""

        return tuple(
            sorted({self._graph.occurred_in(entity), *self._entered[entity]})
        )

    def values(self, pair: Pair) -> tuple[ValueClass, ...]:
        """The values the pair held, oldest first."""

        return tuple(
            self.value(node) for node in self._graph.update_chain(pair)
        )

    def versions(self, pair: Pair) -> tuple[Version, ...]:
        """The values the pair held with their origins, oldest first."""

        return tuple(
            Version(self.value(node), self.origin(node.id))
            for node in self._graph.update_chain(pair)
        )

    def of_type(self, entity_type: str) -> tuple[NodeId, ...]:
        """Every entity of the type, by creation."""

        return tuple(
            sorted(
                (
                    entity.id
                    for entity in self._graph.entity_nodes()
                    if entity.type == entity_type
                ),
                key=lambda entity: (self._graph.occurred_in(entity), entity),
            )
        )
