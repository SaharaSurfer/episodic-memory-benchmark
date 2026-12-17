import datetime
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum, auto
from random import Random

from mbench.challenge._anchors import Anchor, anchor_of, named_by
from mbench.config import CueWeights
from mbench.core.folds.graph import Graph, Pair, ValueNode
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack


class CueForm(StrEnum):
    """How a dated cue names the session of the version asked."""

    # The write of the version asked: "when the interest rate on it was
    # changed".
    EVENT_OWN = auto()
    # Another event of the session: "when the fraud report case 30551 was
    # opened".
    EVENT_OTHER = auto()
    # The session's month and year: "in the conversation in August 2022".
    COARSE = auto()
    # The session's date: "as of 4 August 2022".
    EXACT = auto()


class FallbackReason(StrEnum):
    """Why a cue form ranked above the one drawn named no cue."""

    # The version asked is a status, which its own write would say.
    STATUS_PAIR = auto()
    # The version asked is a once relation's, set when its entity is made.
    ONCE_RELATION = auto()
    # The version asked is a conflict's two values, with no one write.
    CONTESTED = auto()
    # The version asked's write is one the graph can't tell from another.
    OWN_WRITE_NOT_UNIQUE = auto()
    # No other event of the session is unique and off every path asked.
    NO_OTHER_EVENT = auto()
    # Another session falls in the session's month.
    MONTH_SHARED = auto()


@dataclass(frozen=True)
class CueFallback:
    """A form the drawn cue fell back past, and why it named no cue."""

    form: CueForm
    reason: FallbackReason


# The forms that name an event, which share one weight in the draw.
EVENT_FORMS = frozenset({CueForm.EVENT_OWN, CueForm.EVENT_OTHER})


@dataclass(frozen=True)
class CueEvent:
    """An event a cue names, by what the graph shows of it.

    Never its ActionType or its initiator: the graph shows neither, so a
    reader of the graph could not tell two events apart by them.
    """

    # The entity's type and anchor, as the selector names its entity; None
    # for the version asked's own write, whose entity is the one the
    # selector names ("it"): naming it again would say nothing, and under
    # absent would give away the source lure.
    entity: Anchor | None = None
    # The relation the event wrote; None for the INIT creating the entity.
    relation: str | None = None
    # The status a status move wrote; None for any other event, as a value
    # update is named by its relation alone.
    value: ValueClass | None = None

    def sessions(self, graph: Graph, it: NodeId) -> frozenset[int]:
        """Every session of the graph holding an event this describes."""

        # An own event is on "it", the entity the selector names; another
        # is on every entity its anchor could name.
        entities = {it} if self.entity is None else named_by(self.entity, graph)

        return frozenset(
            session
            for entity in entities
            for session in _GraphEvent(
                entity, self.relation, self.value
            ).sessions(graph)
        )


@dataclass(frozen=True)
class _GraphEvent:
    """An event as the graph shows it: on its entity's node."""

    entity: NodeId
    relation: str | None = None
    value: ValueClass | None = None

    def sessions(self, graph: Graph) -> frozenset[int]:
        """Every session of the graph holding an event on the entity like it."""

        if self.relation is None:
            return frozenset({graph.occurred_in(self.entity)})

        # The status chain's first value is its INIT's, which a move to the
        # same status would be told apart from by nothing the graph shows.
        chain = graph.update_chain((self.entity, self.relation))
        nodes = (
            chain[1:]
            if self.value is None
            else [node for node in chain if node.value == self.value]
        )

        return frozenset(graph.occurred_in(node.id) for node in nodes)


@dataclass(frozen=True)
class DatedCue:
    """A time the question gives, naming exactly one session, by its form.

    It holds what the form says and never the session's index, which
    evidence holds.
    """

    form: CueForm
    # The session's date; a date form says how much of it the question gives.
    date: datetime.date
    # The event an event form names; None for a date form.
    event: CueEvent | None = None

    def __post_init__(self) -> None:
        """Refuse an event form with no event, and a date form with one."""

        # An own event names no entity, and another event always one.
        if (self.form in EVENT_FORMS) != (self.event is not None) or (
            self.event is not None
            and (self.form is CueForm.EVENT_OWN) != (self.event.entity is None)
        ):
            raise ValueError(f"a {self.form} cue with event {self.event}")

    def names(self, log: Log, graph: Graph, it: NodeId) -> frozenset[int]:
        """Every session of the log the cue's words could name, on "it"."""

        # "It" is the entity the selector names, which a date form ignores.
        if self.event is None:
            return self._named_by_date(log)

        return self.event.sessions(graph, it)

    def entity(self, graph: Graph) -> NodeId | None:
        """The entity an `event_other` names; None for any other form."""

        # Its anchor names it alone in the graph it was drawn on.
        if self.event is None or self.event.entity is None:
            return None
        (entity,) = named_by(self.event.entity, graph)

        return entity

    def _named_by_date(self, log: Log) -> frozenset[int]:
        """Every session of the log a date form's words could name."""

        return frozenset(
            index
            for index, row in log.sessions.items()
            if row.date is not None and self._fits(row.date)
        )

    def _fits(self, date: datetime.date) -> bool:
        """Whether a session on the date is one a date form could name."""

        match self.form:
            case CueForm.COARSE:
                return (date.year, date.month) == (
                    self.date.year,
                    self.date.month,
                )
            case CueForm.EXACT:
                return date == self.date
            case _:
                raise ValueError(f"an {self.form} cue has no date to fit")


def cue_forms(
    log: Log,
    graph: Graph,
    pack: LoadedPack,
    pair: Pair,
    asked: frozenset[ValueNode],
    barred: frozenset[NodeId],
) -> tuple[DatedCue, ...]:
    """Every cue naming the session of the asked nodes on the pair alone."""

    # An event on a barred entity, or the pair's, is named only as the
    # version's own write, and on a status pair or a once relation not at
    # all.

    (session,) = {graph.occurred_in(node.id) for node in asked}
    date = _date_of(log, session)
    entity, _ = pair

    # Every status event fixes the value it writes, an INIT its type's entry
    # status, so a status's own write would say the answer. Another
    # entity's move to the status asked is named: refusing it would say
    # which status the answer is not. A once relation's value is set when
    # its entity is made, so naming that making reads oddly.
    events = []
    if (
        len(asked) == 1
        and not _is_status(graph, pack, pair)
        and not _is_once(graph, pack, pair)
    ):
        (node,) = asked
        own = _written_by(graph, pack, pair, node)
        if own is not None:
            # Its entity is "it", the one the selector names.
            event = CueEvent(None, own.relation, own.value)
            events.append(DatedCue(CueForm.EVENT_OWN, date, event))

    for written in _events(graph, pack, session):
        if written.entity in barred | {entity}:
            continue
        # Both twins show an own date beside its entity's events, which a
        # reader may date the cue by, and another version can be in force
        # on it than in the session saying the event.
        entity_type = pack.entity_types[_type_of(graph, written.entity)]
        if entity_type.own_date is not None:
            continue
        # Named by its anchor, as the selector names its entity, so only an
        # anchor naming it alone tells the question which entity it means.
        anchor = anchor_of(graph, pack, written.entity)
        if anchor is None or named_by(anchor, graph) != {written.entity}:
            continue
        event = CueEvent(anchor, written.relation, written.value)
        events.append(DatedCue(CueForm.EVENT_OTHER, date, event))

    # Another session the words fit would make the cue name two.
    return (
        *(cue for cue in events if cue.names(log, graph, entity) == {session}),
        *date_forms(log, session),
    )


def cue_fallbacks(
    cues: tuple[DatedCue, ...],
    drawn: CueForm,
    graph: Graph,
    pack: LoadedPack,
    pair: Pair,
    asked: frozenset[ValueNode],
) -> tuple[CueFallback, ...]:
    """Each form of a kind ranked above the drawn one's that had no cue."""

    # Events rank above a coarse date, which ranks above an exact one. A
    # kind with some cue left was the draw's to pass over by weight, so
    # only a kind with none is a fallback, each of its forms logged.
    available = {_kind(cue.form) for cue in cues}
    above = _RANKS[: _RANKS.index(_kind(drawn))]

    return tuple(
        CueFallback(form, _why_none(form, graph, pack, pair, asked))
        for kind in above
        if kind not in available
        for form in _FORMS[kind]
    )


def _why_none(
    form: CueForm,
    graph: Graph,
    pack: LoadedPack,
    pair: Pair,
    asked: frozenset[ValueNode],
) -> FallbackReason:
    """Why the form, which named no cue, had none."""

    match form:
        case CueForm.EVENT_OWN if len(asked) > 1:
            return FallbackReason.CONTESTED
        case CueForm.EVENT_OWN if _is_status(graph, pack, pair):
            return FallbackReason.STATUS_PAIR
        case CueForm.EVENT_OWN if _is_once(graph, pack, pair):
            return FallbackReason.ONCE_RELATION
        case CueForm.EVENT_OWN:
            return FallbackReason.OWN_WRITE_NOT_UNIQUE
        case CueForm.EVENT_OTHER:
            return FallbackReason.NO_OTHER_EVENT
        case CueForm.COARSE:
            return FallbackReason.MONTH_SHARED
        case CueForm.EXACT:
            # The lowest rank, which no drawn cue falls back past.
            raise ValueError("an exact form is never fallen back past")


def date_forms(log: Log, session: int) -> tuple[DatedCue, ...]:
    """Every date form naming the session of the log alone."""

    date = _date_of(log, session)
    cues = (DatedCue(CueForm.COARSE, date), DatedCue(CueForm.EXACT, date))

    return tuple(cue for cue in cues if cue._named_by_date(log) == {session})


def _date_of(log: Log, session: int) -> datetime.date:
    """The session's date, which every cue naming it holds."""

    date = log.sessions[session].date
    if date is None:
        raise ValueError(f"session {session} of the log is not dated")

    return date


def _events(
    graph: Graph, pack: LoadedPack, session: int
) -> Iterator[_GraphEvent]:
    """Each event of the session unique by what it wrote, in a stable order."""

    block = graph.block(session)
    nodes = {node.id: node for node in block.value_nodes}

    events = {_GraphEvent(entity.id) for entity in block.entity_nodes}
    for edge in block.value_edges:
        assert edge.relation is not None and isinstance(edge.target, str)
        node = nodes[NodeId(edge.target)]
        event = _written_by(graph, pack, (edge.source, edge.relation), node)
        if event is not None:
            events.add(event)

    # A session holds one event per entity and relation, as a write sharing
    # its session with another on the pair is never one; sorted, since the
    # graph's sets keep no order from run to run.
    yield from sorted(
        events, key=lambda event: (event.entity, event.relation or "")
    )


def _written_by(
    graph: Graph, pack: LoadedPack, pair: Pair, node: ValueNode
) -> _GraphEvent | None:
    """The event that wrote the node, if it is unique by what it wrote."""

    entity, relation = pair
    chain = graph.update_chain(pair)
    session = graph.occurred_in(node.id)

    # A pair's first value is written by the INIT creating its entity, and
    # an INIT is unique, as an entity is created once. A first value written
    # later has no event the graph tells apart.
    if node == chain[0]:
        if graph.occurred_in(entity) == session:
            return _GraphEvent(entity)
        return None

    # Two writes on one pair in one session are a conflict, whose event
    # would show that two figures were given.
    if sum(graph.occurred_in(other.id) == session for other in chain) > 1:
        return None

    # A status move is unique if its chain holds the status it wrote once;
    # a value update, if it is the pair's only write after the first.
    if _is_status(graph, pack, pair):
        if [other.value for other in chain].count(node.value) == 1:
            return _GraphEvent(entity, relation, node.value)
        return None
    if len(chain) == 2:
        return _GraphEvent(entity, relation)

    return None


def _is_status(graph: Graph, pack: LoadedPack, pair: Pair) -> bool:
    """Whether the pair's relation is its entity type's status."""

    entity, relation = pair

    return pack.entity_types[_type_of(graph, entity)].status == relation


def _is_once(graph: Graph, pack: LoadedPack, pair: Pair) -> bool:
    """Whether the pair's relation is a once relation: no MUTATE writes it."""

    entity, relation = pair

    return not pack.writers(_type_of(graph, entity), relation)


def _type_of(graph: Graph, entity: NodeId) -> str:
    """The entity's type."""

    return next(each.type for each in graph.entity_nodes() if each.id == entity)


def drawn_cue(
    cues: tuple[DatedCue, ...], weights: CueWeights, stream: Random
) -> DatedCue | None:
    """One of the cues, drawn by its kind's weight; None if there is none."""

    # The event forms are one kind, so a session of many events weighs no
    # more than one of a single event; within its kind a cue is drawn alike.

    if not cues:
        return None

    by_kind: dict[_Kind, list[DatedCue]] = {}
    for cue in cues:
        by_kind.setdefault(_kind(cue.form), []).append(cue)

    # Kinds that all weigh nothing are drawn alike: a weight ranks the
    # kinds, and never leaves a session no form names it by.
    weight_of = {kind: _weight(kind, weights) for kind in by_kind}
    if not any(weight_of.values()):
        weight_of = dict.fromkeys(by_kind, 1.0)

    # Drawn whatever the cues are, so the stream's use doesn't hang on them.
    roll = stream.random()

    # The exact date's chance is its weight's share, raised to the exact
    # share where that is short of it, so the weights hold wherever they
    # already give the exact date its share.
    if _Kind.EXACT in by_kind:
        chance = max(
            weights.exact_share,
            weight_of[_Kind.EXACT] / sum(weight_of.values()),
        )
        if roll < chance:
            (exact,) = by_kind[_Kind.EXACT]
            return exact
        del weight_of[_Kind.EXACT]

    # Left with no weight only when the exact date's chance was all of it.
    (kind,) = stream.choices(list(weight_of), list(weight_of.values()))

    return stream.choice(by_kind[kind])


class _Kind(StrEnum):
    """What a cue form names a session by, each kind with its own weight."""

    EVENT = auto()
    COARSE = auto()
    EXACT = auto()


# The kinds from the most preferred, and the forms of each.
_RANKS = (_Kind.EVENT, _Kind.COARSE, _Kind.EXACT)
_FORMS = {
    _Kind.EVENT: (CueForm.EVENT_OWN, CueForm.EVENT_OTHER),
    _Kind.COARSE: (CueForm.COARSE,),
    _Kind.EXACT: (CueForm.EXACT,),
}


def _kind(form: CueForm) -> _Kind:
    """The kind of the form."""

    match form:
        case CueForm.EVENT_OWN | CueForm.EVENT_OTHER:
            return _Kind.EVENT
        case CueForm.COARSE:
            return _Kind.COARSE
        case CueForm.EXACT:
            return _Kind.EXACT


def _weight(kind: _Kind, weights: CueWeights) -> float:
    """The kind's weight in the draw."""

    match kind:
        case _Kind.EVENT:
            return weights.event
        case _Kind.COARSE:
            return weights.coarse
        case _Kind.EXACT:
            return weights.exact
