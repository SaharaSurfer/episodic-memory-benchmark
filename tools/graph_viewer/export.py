from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum, auto
from typing import TypedDict, cast

from mbench.core.folds.graph import (
    EntityNode,
    Graph,
    Pair,
    ValueNode,
    fold_trace,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, InitEvent, Log
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import needs_writing_date, say
from mbench.packs.spec import EntityType, LoadedPack

# Tells a page which shape of export it reads, so a mismatch is noticed.
SCHEMA = "graph-viewer-export/4"

# A session's tier by its position among the config's tiers, shortest first.
TIER_NAMES = ("short", "medium", "long")


@dataclass(frozen=True)
class ScenarioFacts:
    """What the export says about the scenario, beside its graph."""

    pack: str
    seed: int
    num_sessions: int
    # Every `num_sessions` level of the config, so a page can offer them.
    levels: tuple[int, ...]


class Meta(TypedDict):
    """Which scenario the export is of."""

    pack: str
    seed: int
    num_sessions: int
    levels: list[int]


class SessionExportRow(TypedDict):
    """One session: its length tier and, once solved, its date."""

    index: int
    # Null only for a row no generator tiered, as in a hand-built log.
    tier: int | None
    tier_name: str | None
    # ISO; always null on a backbone, undated until challenges solve dates.
    date: str | None


class EntityTypeRow(TypedDict):
    """One entity type of the pack: its anchor and its relations."""

    name: str
    anchor: list[str]
    relations: list[str]


class EntityRow(TypedDict):
    """One entity node, named in words by its anchor values."""

    id: str
    type: str
    session: int
    anchor: dict[str, str]
    label: str
    # The latest status as said, both values for a contested one; null for a
    # type with no status relation.
    status: str | None
    # Whether the one latest status is terminal; null with no status relation
    # or a contested status, which is neither.
    terminal: bool | None
    # The ActionType of the INIT event that created it; null in a log of
    # disclosures alone, as a hand-built one may be.
    init_action: str | None


class Frame(TypedDict):
    """Who said a value node first, and under which ActionType."""

    source: str
    action_type: str
    initiator: str


class ValueRow(TypedDict):
    """One value node: what it says and where it stands in its chain."""

    id: str
    entity: str
    relation: str
    value: str
    # The value class's tag, as the log names it.
    value_class: str
    session: int
    # The node's place along the pair's update chain, from 1 to `versions`.
    # A contested pair's two values have no order, so they share the last.
    version: int
    versions: int
    # True for each node the fold calls latest: two for a contested pair.
    latest: bool
    # The id of the other value of a contested pair; null on every other node.
    contested: str | None
    # The later sessions that re-said this node, sorted. A READ re-says only
    # current values, so a superseded node's list is usually empty.
    said_in: list[int]
    # Whether the relation is part of its entity type's anchor.
    anchor_part: bool
    # The frame of the disclosure that made the node, never a fact of it.
    frame: Frame


class LinkRow(TypedDict):
    """One structural link, from its entity to the entity it points at."""

    source: str
    target: str
    relation: str
    # The session that created the source: a link is written by its INIT.
    session: int


class Role(StrEnum):
    """What a node is to a challenge, as the evaluation key has it."""

    # The entity the question names.
    NAMED = auto()
    # The entity holding the pair asked; at hops 0, the named entity too.
    HOLDER = auto()
    # The entity a lookalike's path reaches, when it is not the lookalike.
    PATH = auto()
    LURE = auto()
    # A lookalike that is no lure.
    LOOKALIKE = auto()
    # A node an injection the cell doesn't need made.
    DECOY = auto()


class Origin(StrEnum):
    """Whether the backbone made a node, or challenge construction did."""

    BASE = auto()
    # Injected: part of the challenge's delta.
    DELTA = auto()


class RoleRow(TypedDict):
    """One node's place in a challenge."""

    # In the order `Role` lists them; empty for a node with no role.
    roles: list[Role]
    origin: Origin


class CellRow(TypedDict):
    """The five axis levels of the cell the challenge was built for."""

    versions: int
    # A mode's and a status's name, as the config writes them.
    mode: str
    lures: int
    status: str
    hops: int


class AbsenceRow(TypedDict):
    """What an absent question's named entity was re-bound from."""

    # The entity whose anchor was edited, scored as a lure.
    source_lure: str
    # The anchor the question names, which no entity holds, said as the
    # selector says it.
    false_anchor: str
    # The one part the edit changed.
    edited_part: str


class ChallengeRow(TypedDict):
    """What the challenge asks, its answer, and what the oracle scope keeps."""

    cell: CellRow
    # A plain rendering of the target spec for checking by eye, never the
    # question's wording.
    selector: str
    # Null under latest mode, which gives no time.
    cue: str | None
    oracle_sessions: list[int]
    # N and H by node id; both null under absent, where no entity is named.
    named: str | None
    holder: str | None
    # The gold value nodes on H's pair: one, a conflict's two, none under
    # absent.
    gold: list[str]
    # Null unless the status is absent.
    absence: AbsenceRow | None


class Export(TypedDict):
    """The viewer export: one scenario's graph as JSON-ready data."""

    schema: str
    meta: Meta
    sessions: list[SessionExportRow]
    entity_types: list[EntityTypeRow]
    entities: list[EntityRow]
    values: list[ValueRow]
    links: list[LinkRow]
    # Keyed by node id, a row for every entity and value node once a
    # challenge is exported; empty for a backbone.
    roles: dict[str, RoleRow]
    # Null for a backbone.
    challenge: ChallengeRow | None


def viewer_export(log: Log, pack: LoadedPack, facts: ScenarioFacts) -> Export:
    """The viewer export of the scenario the log records."""

    graph = fold_trace(log.records, pack)
    blocks = [graph.block(session) for session in graph.session_nodes()]
    created_in = {
        **{e.id: block.session for block in blocks for e in block.entity_nodes},
        **{v.id: block.session for block in blocks for v in block.value_nodes},
    }
    # A value is said as of the session that wrote it, which dates a DayOffset.
    said = {
        node.id: say_as_of(node.value, log.sessions[created_in[node.id]].date)
        for node in graph.value_nodes()
    }
    entities = sorted(graph.entity_nodes(), key=lambda e: e.id)
    init_actions = {
        record.new_id: record.action_type
        for record in log.records
        if isinstance(record, InitEvent)
    }
    frames = _frames(log)

    return {
        "schema": SCHEMA,
        "meta": {
            "pack": facts.pack,
            "seed": facts.seed,
            "num_sessions": facts.num_sessions,
            "levels": list(facts.levels),
        },
        "sessions": [
            {
                "index": row.index,
                "tier": row.tier,
                "tier_name": None if row.tier is None else TIER_NAMES[row.tier],
                "date": None if row.date is None else row.date.isoformat(),
            }
            for row in sorted(log.sessions.values(), key=lambda s: s.index)
        ],
        "entity_types": [
            {
                "name": entity_type.name,
                "anchor": list(entity_type.anchor),
                "relations": list(entity_type.relations),
            }
            for entity_type in pack.entity_types.values()
        ],
        "entities": [
            _entity(
                graph,
                entity,
                pack.entity_types[entity.type],
                created_in[entity.id],
                said,
                init_actions.get(entity.id),
            )
            for entity in entities
        ],
        "values": [
            value
            for entity in entities
            for relation in sorted(pack.entity_types[entity.type].relations)
            for value in _chain(
                graph,
                (entity.id, relation),
                relation in pack.entity_types[entity.type].anchor,
                created_in,
                said,
                frames,
            )
        ],
        "links": sorted(
            (
                {
                    "source": edge.source,
                    "target": str(edge.target),
                    "relation": str(edge.relation),
                    "session": block.session,
                }
                for block in blocks
                for edge in block.structural_edges
            ),
            # Relation last, so one entity's two links keep one order too.
            key=lambda link: (
                link["session"],
                link["source"],
                link["relation"],
            ),
        ),
        "roles": {},
        "challenge": None,
    }


def _entity(
    graph: Graph,
    entity: EntityNode,
    entity_type: EntityType,
    session: int,
    said: Mapping[NodeId, str],
    init_action: str | None,
) -> EntityRow:
    """The entity's row, its anchor values said as the dialogue says them."""

    anchor = {
        relation: _latest_said(graph, (entity.id, relation), said)
        for relation in entity_type.anchor
        if graph.versions((entity.id, relation))
    }

    status, terminal = _status(graph, entity, entity_type, said)

    return {
        "id": entity.id,
        "type": entity.type,
        "session": session,
        "anchor": anchor,
        "label": " · ".join(anchor.values()),
        "status": status,
        "terminal": terminal,
        "init_action": init_action,
    }


def _status(
    graph: Graph,
    entity: EntityNode,
    entity_type: EntityType,
    said: Mapping[NodeId, str],
) -> tuple[str | None, bool | None]:
    """The entity's latest status as said, and whether it is terminal."""

    if entity_type.status is None:
        return None, None

    pair = (entity.id, entity_type.status)
    latest = graph.latest(pair)
    if len(latest) != 1:
        # A contested status is neither terminal nor live, as the registry's
        # liveness has it. A status never said, as in a log whose INIT skipped
        # the status it fixes, is null.
        return _latest_said(graph, pair, said) or None, None

    (only,) = latest
    return said[only.id], only.value in entity_type.terminal


def _chain(
    graph: Graph,
    pair: Pair,
    anchor_part: bool,
    created_in: Mapping[NodeId, int],
    said: Mapping[NodeId, str],
    frames: Mapping[NodeId, Frame],
) -> list[ValueRow]:
    """The rows of the pair's value nodes, in update-chain order."""

    entity, relation = pair
    chain = graph.update_chain(pair)
    latest = graph.latest(pair)
    # The latest nodes end the chain and share its last place.
    places = len(chain) - len(latest) + 1
    contested = _contested(latest)

    return [
        {
            "id": node.id,
            "entity": entity,
            "relation": relation,
            "value": said[node.id],
            "value_class": node.value.tag,
            "session": created_in[node.id],
            "version": min(index, places),
            "versions": places,
            "latest": node in latest,
            "contested": contested.get(node.id),
            "said_in": sorted(graph.mentions(node.id)),
            "anchor_part": anchor_part,
            "frame": frames[node.id],
        }
        for index, node in enumerate(chain, start=1)
    ]


def _contested(latest: frozenset[ValueNode]) -> dict[NodeId, str]:
    """The other value's id, by its own, for a contested pair's latest two."""

    if len(latest) != 2:
        return {}

    first, second = latest

    return {first.id: second.id, second.id: first.id}


def _frames(log: Log) -> dict[NodeId, Frame]:
    """The frame of each node id's first disclosure in the log."""

    # A node is made by the first disclosure that names its id; a later one
    # naming it only re-says it, as a mention.
    frames: dict[NodeId, Frame] = {}
    for record in log.records:
        if isinstance(record, Disclosure) and record.node_id not in frames:
            frames[record.node_id] = {
                "source": record.source,
                "action_type": record.action_type,
                "initiator": record.initiator,
            }

    return frames


def _latest_said(graph: Graph, pair: Pair, said: Mapping[NodeId, str]) -> str:
    """The pair's latest value as said; both, for a contested one."""

    return " / ".join(sorted(said[node.id] for node in graph.latest(pair)))


def say_as_of(value: ValueClass, writing_date: date | None) -> str:
    """The value as the dialogue says it, given its session's date."""

    # A backbone's sessions are undated until challenges solve the dates, so
    # a date can only be said as the days from the session that wrote it.
    if writing_date is None and needs_writing_date(type(value)):
        days = int(cast(DayOffset, value).payload)
        return f"{days:+d} day" if abs(days) == 1 else f"{days:+d} days"

    return say(value, writing_date)
