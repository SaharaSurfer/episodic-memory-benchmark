import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, cast

from mbench.core.folds.dated_values import DatedValues
from mbench.core.folds.graph import Edge, EdgeKind, Graph
from mbench.core.records.frozen import freeze
from mbench.core.records.ids import NodeId
from mbench.core.records.log import SessionRow
from mbench.core.values.rendering import said_date, session_label, twin_form

type _Json = dict[str, Any]


@dataclass(frozen=True)
class GraphTwin:
    """G_noisy written for a Subject: one block per session, in index order."""

    # Each session's block by its index, in index order: one line, ended by
    # its newline.
    _blocks: Mapping[int, str]

    @property
    def lines(self) -> tuple[str, ...]:
        """Every session's block, in index order."""

        return tuple(self._blocks.values())

    def lines_for(self, sessions: Iterable[int]) -> tuple[str, ...]:
        """The blocks of the chosen sessions, in index order, as written."""

        chosen = set(sessions)
        absent = chosen - self._blocks.keys()
        if absent:
            raise ValueError(f"sessions {sorted(absent)} are not in the twin")

        # Chosen from the written blocks, so a scope never writes a block
        # differently from the full twin.
        return tuple(
            line for index, line in self._blocks.items() if index in chosen
        )


def graph_twin(graph: Graph, sessions: Mapping[int, SessionRow]) -> GraphTwin:
    """The graph twin of G_noisy, a block for every session of the table."""

    entity_types = {node.id: node.type for node in graph.entity_nodes()}
    dated = DatedValues(graph, sessions)

    def entity(node: NodeId) -> _Json:
        """An entity node written whole: its type and id."""

        return {"type": entity_types[node], "id": node}

    def session_date(index: int) -> date:
        """The session's date, which the build pass always hands over."""

        day = sessions[index].date
        if day is None:
            raise ValueError(f"session {index} has no date")

        return day

    def value_node(node: NodeId) -> _Json:
        """A value node written whole: its id and value as the twin says it."""

        # A day offset is read as the day it names, so the twin writes the
        # day the key holds, wherever the node is written.
        return {"id": node, "value": twin_form(dated.value(node))}

    def session_node(index: int) -> _Json:
        """A session node written whole: its label's short name and date."""

        return {
            "id": session_label(index),
            "date": said_date(session_date(index)),
        }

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

    blocks = {}
    for index in sorted(sessions):
        block = {
            **session_node(index),
            "edges": [written_edge(edge) for edge in graph.block(index).edges],
        }
        blocks[index] = _line(block)

    return GraphTwin(freeze(blocks))


def _line(block: _Json) -> str:
    """A block as one line of JSON, non-ASCII written as it is."""

    return json.dumps(block, ensure_ascii=False, separators=(", ", ": ")) + "\n"
