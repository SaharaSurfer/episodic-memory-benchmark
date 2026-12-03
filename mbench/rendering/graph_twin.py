import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from mbench.core.folds.graph import Edge, EdgeKind, Graph
from mbench.core.records.ids import NodeId
from mbench.core.records.log import SessionRow
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.rendering import (
    said_date,
    session_label,
    stored_string,
)

type _Json = dict[str, Any]


@dataclass(frozen=True)
class GraphTwin:
    """G_noisy written for a Subject: one block per session, in index order."""

    # Each block on one line, ended by its newline.
    lines: tuple[str, ...]


def graph_twin(graph: Graph, sessions: Mapping[int, SessionRow]) -> GraphTwin:
    """The graph twin of G_noisy, a block for every session of the table."""

    entity_types = {node.id: node.type for node in graph.entity_nodes()}
    values = {node.id: node.value for node in graph.value_nodes()}

    def entity(node: NodeId) -> _Json:
        """An entity node written whole: its type and id."""

        return {"type": entity_types[node], "id": node}

    def value_node(node: NodeId) -> _Json:
        """A value node written whole: its id and stored value."""

        value = values[node]
        if isinstance(value, DayOffset):
            raise ValueError("a day offset is not written yet")

        return {"id": node, "value": stored_string(value)}

    def session_node(index: int) -> _Json:
        """A session node written whole: its label's short name and date."""

        day = sessions[index].date
        # The build pass always hands over a dated table.
        if day is None:
            raise ValueError(f"session {index} has no date")

        return {"id": session_label(index), "date": said_date(day)}

    def written_edge(edge: Edge) -> _Json:
        """An edge with its source and target nodes written whole."""

        match edge.kind:
            case EdgeKind.VALUE:
                source = entity(edge.source)
                relation = edge.relation
                target = value_node(cast(NodeId, edge.target))
            case EdgeKind.STRUCTURAL:
                # A link points only at an entity that already exists.
                source = entity(edge.source)
                relation = edge.relation
                target = entity(cast(NodeId, edge.target))
            case EdgeKind.SAID_IN:
                source = value_node(edge.source)
                relation = EdgeKind.SAID_IN.value
                target = session_node(cast(int, edge.target))
            case EdgeKind.OCCURRED_IN:
                # A block stands for its nodes' `occurredIn`: never printed.
                raise ValueError("an occurredIn edge is never written")

        return {"source": source, "relation": relation, "target": target}

    lines = []
    for index in sorted(sessions):
        block = {
            **session_node(index),
            "edges": [written_edge(edge) for edge in graph.block(index).edges],
        }
        lines.append(_line(block))

    return GraphTwin(tuple(lines))


def _line(block: _Json) -> str:
    """A block as one line of JSON, non-ASCII written as it is."""

    return json.dumps(block, ensure_ascii=False, separators=(", ", ": ")) + "\n"
