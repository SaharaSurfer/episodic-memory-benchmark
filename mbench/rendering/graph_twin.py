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

    def written_edge(edge: Edge) -> _Json:
        """An edge with its source and target nodes written whole."""

        if edge.kind is not EdgeKind.VALUE:
            raise ValueError(f"{edge.kind.name} edges are not written yet")
        # A value edge targets a value node; only a mention targets a session.
        target = cast(NodeId, edge.target)
        value = values[target]
        if isinstance(value, DayOffset):
            raise ValueError("a day offset is not written yet")

        return {
            "source": {"type": entity_types[edge.source], "id": edge.source},
            "relation": edge.relation,
            "target": {"id": target, "value": stored_string(value)},
        }

    lines = []
    for index in sorted(sessions):
        day = sessions[index].date
        # The build pass always hands over a dated table.
        if day is None:
            raise ValueError(f"session {index} has no date")

        block = {
            "id": session_label(index),
            "date": said_date(day),
            "edges": [written_edge(edge) for edge in graph.block(index).edges],
        }
        lines.append(_line(block))

    return GraphTwin(tuple(lines))


def _line(block: _Json) -> str:
    """A block as one line of JSON, non-ASCII written as it is."""

    return json.dumps(block, ensure_ascii=False, separators=(", ", ": ")) + "\n"
