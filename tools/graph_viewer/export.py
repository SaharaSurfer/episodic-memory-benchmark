from dataclasses import dataclass
from typing import TypedDict

from mbench.core.folds.graph import EntityNode, Graph, fold_trace
from mbench.core.records.log import Log
from mbench.core.values.rendering import say
from mbench.packs.spec import EntityType, LoadedPack

# Tells a page which shape of export it reads, so a mismatch is noticed.
SCHEMA = "graph-viewer-export/1"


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


class Export(TypedDict):
    """The viewer export: one scenario's graph as JSON-ready data."""

    schema: str
    meta: Meta
    entity_types: list[EntityTypeRow]
    entities: list[EntityRow]
    # Filled once challenges exist, keyed by node id; empty for a backbone.
    roles: dict[str, object]


def viewer_export(log: Log, pack: LoadedPack, facts: ScenarioFacts) -> Export:
    """The viewer export of the scenario the log records."""

    graph = fold_trace(log.records, pack)
    created_in = {
        entity.id: session
        for session in graph.session_nodes()
        for entity in graph.block(session).entity_nodes
    }

    return {
        "schema": SCHEMA,
        "meta": {
            "pack": facts.pack,
            "seed": facts.seed,
            "num_sessions": facts.num_sessions,
            "levels": list(facts.levels),
        },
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
            )
            for entity in sorted(graph.entity_nodes(), key=lambda e: e.id)
        ],
        "roles": {},
    }


def _entity(
    graph: Graph, entity: EntityNode, entity_type: EntityType, session: int
) -> EntityRow:
    """The entity's row, its anchor values said as the dialogue says them."""

    anchor = {
        relation: _latest_said(graph, entity, relation)
        for relation in entity_type.anchor
        if graph.versions((entity.id, relation))
    }

    return {
        "id": entity.id,
        "type": entity.type,
        "session": session,
        "anchor": anchor,
        "label": " · ".join(anchor.values()),
    }


def _latest_said(graph: Graph, entity: EntityNode, relation: str) -> str:
    """The pair's latest value as said; both, for a contested one."""

    latest = graph.latest((entity.id, relation))

    return " / ".join(sorted(say(node.value) for node in latest))
