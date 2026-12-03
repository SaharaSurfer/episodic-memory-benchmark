import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, get_type_hints

from mbench.core.folds.graph import (
    Edge,
    EdgeKind,
    EntityNode,
    Graph,
    Pair,
    ValueNode,
)
from mbench.core.records.frozen import freeze
from mbench.core.records.ids import NodeId
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack

# Written out here rather than imported, so a mistake in the writer's table
# is not mirrored in the reader's.
_MONTHS = {
    name: number
    for number, name in enumerate(
        (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
        start=1,
    )
}
_DATE = re.compile(r"([1-9][0-9]?) ([A-Z][a-z]+) ([0-9]{4})")
_LABEL = re.compile(r"S-([0-9]{2,})")

# The field set that tells each kind of node, in the order it is written.
_ENTITY_FIELDS = ("type", "id")
_VALUE_FIELDS = ("id", "value")
_SESSION_FIELDS = ("id", "date")
_SAID_IN = "saidIn"


class TwinParseError(ValueError):
    """A graph twin that reads back into no graph: what, and where."""


def assert_round_trips(
    lines: Iterable[str],
    graph: Graph,
    pack: LoadedPack,
    dates: Mapping[int, date],
) -> None:
    """Assert the twin parses back into the graph, each block in its order."""

    parsed = parse_graph_twin(lines, pack, dates)

    assert parsed == graph
    # Equality ignores the order a block holds its edges in, so it is
    # compared on its own.
    for session in dates:
        assert parsed.block(session).edges == graph.block(session).edges, (
            f"session {session}"
        )


def parse_graph_twin(
    lines: Iterable[str], pack: LoadedPack, dates: Mapping[int, date]
) -> Graph:
    """The graph a twin's lines write, given the pack and the session dates."""

    reader = _Reader(pack, dates)
    for line in lines:
        reader.block(line)

    return reader.graph()


@dataclass(frozen=True)
class OracleReading:
    """What an oracle text tells of its nodes, short of a graph."""

    # Each node the text writes, by id, as it first writes it.
    written: Mapping[str, dict[str, Any]]
    # Each node whose first block is in the text: the session it entered in.
    occurred_in: Mapping[NodeId, int]
    # Each node whose first block lies outside the text, so it can't be
    # placed, nor a day offset's value told from its date.
    unplaced: frozenset[NodeId]


def read_oracle_text(
    lines: Iterable[str], pack: LoadedPack, dates: Mapping[int, date]
) -> OracleReading:
    """An oracle text's nodes, placing only those its own blocks created."""

    reader = _Reader(pack, dates, oracle=True)
    for line in lines:
        reader.block(line)

    return reader.oracle_reading()


class _Reader:
    """Rebuilds a graph block by block, each node from its first writing."""

    def __init__(
        self,
        pack: LoadedPack,
        dates: Mapping[int, date],
        *,
        oracle: bool = False,
    ) -> None:
        """Start from no node, reading values through the pack's classes."""

        self._pack = pack
        self._dates = dates
        # An oracle text may write a node first in a later block than its
        # own, which lies outside it: such a node is left unplaced.
        self._oracle = oracle
        self._unplaced: set[NodeId] = set()
        # Each node's first writing, by id, which every repeat must equal.
        self._written: dict[str, dict[str, Any]] = {}
        self._occurred_in: dict[NodeId, int] = {}
        self._entity_nodes: dict[NodeId, EntityNode] = {}
        self._value_nodes: dict[NodeId, ValueNode] = {}
        self._value_nodes_by_pair: dict[Pair, set[NodeId]] = {}
        self._said_in: dict[NodeId, set[int]] = {}
        self._links: dict[Pair, NodeId] = {}
        self._edge_order: dict[int, list[Edge]] = {}

    def block(self, line: str) -> None:
        """Read one line: a session node and the edges it added."""

        if not line.endswith("\n") or "\n" in line[:-1]:
            raise TwinParseError(f"a block is not one line: {line!r}")
        block = json.loads(line)
        if not isinstance(block, dict) or list(block) != [
            "id",
            "date",
            "edges",
        ]:
            raise TwinParseError(f"no block: {line!r}")

        session = self._session({"id": block["id"], "date": block["date"]})
        if session in self._edge_order:
            raise TwinParseError(f"session {block['id']} has two blocks")

        known = set(self._entity_nodes)
        edges = [self._edge(edge, session) for edge in block["edges"]]
        self._edge_order[session] = edges
        if self._oracle:
            self._place(self._entity_nodes.keys() - known, edges)

    def graph(self) -> Graph:
        """The graph read so far."""

        return Graph(
            _occurred_in=freeze(self._occurred_in),
            _entity_nodes=freeze(self._entity_nodes),
            _value_nodes=freeze(self._value_nodes),
            _value_nodes_by_pair=freeze(
                {
                    pair: frozenset(nodes)
                    for pair, nodes in self._value_nodes_by_pair.items()
                }
            ),
            _said_in=freeze(
                {node: frozenset(said) for node, said in self._said_in.items()}
            ),
            _links=freeze(self._links),
            _edge_order=freeze(
                {
                    session: tuple(edges)
                    for session, edges in self._edge_order.items()
                }
            ),
        )

    def oracle_reading(self) -> OracleReading:
        """The nodes read so far, placed where their own block was read."""

        return OracleReading(
            written=freeze(self._written),
            occurred_in=freeze(self._occurred_in),
            unplaced=frozenset(self._unplaced),
        )

    def _place(self, entities: Iterable[NodeId], edges: list[Edge]) -> None:
        """Keep each new entity in the block only if it wrote its anchor."""

        # An entity's block is its INIT's, the one block writing its anchor:
        # no other action writes an anchor part, and an INIT discloses all
        # it writes. One first written anywhere else entered outside the
        # text. The built tasks' twins check this holds.
        anchored = set()
        for edge in edges:
            if edge.kind is not EdgeKind.VALUE:
                continue
            entity_type = self._entity_nodes[edge.source].type
            if edge.relation in self._pack.entity_types[entity_type].anchor:
                anchored.add(edge.source)

        for node in entities:
            if node not in anchored:
                del self._occurred_in[node]
                self._unplaced.add(node)

    def _edge(self, edge: Any, session: int) -> Edge:
        """One edge, its kind told by its ends' field sets and its relation."""

        if not isinstance(edge, dict) or list(edge) != [
            "source",
            "relation",
            "target",
        ]:
            raise TwinParseError(f"no edge: {edge!r}")
        source, relation, target = (
            edge["source"],
            edge["relation"],
            edge["target"],
        )

        if _kind(source) == _VALUE_FIELDS and relation == _SAID_IN:
            if _kind(target) != _SESSION_FIELDS:
                raise TwinParseError(f"a mention of no session: {edge!r}")
            node = self._mentioned(source)
            said_in = self._session(target)
            if said_in != session:
                raise TwinParseError(f"a mention outside its block: {edge!r}")
            self._said_in.setdefault(node, set()).add(session)
            return Edge(EdgeKind.SAID_IN, node, session)

        if _kind(source) != _ENTITY_FIELDS:
            raise TwinParseError(f"an edge from no entity: {edge!r}")
        entity = self._entity(source, session)

        if _kind(target) == _ENTITY_FIELDS:
            linked = self._entity(target, session)
            self._links[(entity.id, relation)] = linked.id
            return Edge(EdgeKind.STRUCTURAL, entity.id, linked.id, relation)

        if _kind(target) == _VALUE_FIELDS:
            cls = self._pack.entity_types[entity.type].relations[relation]
            node = self._value(target, cls, session)
            pair = (entity.id, relation)
            self._value_nodes_by_pair.setdefault(pair, set()).add(node)
            return Edge(EdgeKind.VALUE, entity.id, node, relation)

        raise TwinParseError(f"an edge to no entity or value: {edge!r}")

    def _session(self, written: dict[str, Any]) -> int:
        """A session node's index, its date checked against the table's."""

        self._repeat(written)
        match = _LABEL.fullmatch(written["id"])
        if match is None:
            raise TwinParseError(f"no session label: {written['id']!r}")
        index = int(match[1])
        if index not in self._dates:
            raise TwinParseError(f"{written['id']} is in no session table")
        if f"S-{index:02d}" != written["id"]:
            raise TwinParseError(f"no session label: {written['id']!r}")

        if _date(written["date"]) != self._dates[index]:
            raise TwinParseError(f"{written['id']} has the wrong date")

        return index

    def _entity(self, written: dict[str, Any], session: int) -> EntityNode:
        """An entity node, entering in the session if it is new."""

        node = NodeId(written["id"])
        if not self._repeat(written):
            self._entity_nodes[node] = EntityNode(node, written["type"])
            self._occurred_in[node] = session

        return self._entity_nodes[node]

    def _value(
        self, written: dict[str, Any], cls: type[ValueClass], session: int
    ) -> NodeId:
        """A value node of the class, entering in the session if it is new."""

        node = NodeId(written["id"])
        if self._repeat(written):
            return node

        said = written["value"]
        value: ValueClass
        # A day offset is written as the date it names, counted from the
        # session the node entered in, which this one is.
        if issubclass(cls, DayOffset):
            days = (_date(said) - self._dates[session]).days
            value = DayOffset(Decimal(days))
        # Built through its class as stored, valid or not: whether a value
        # is valid is no concern of the twin, which writes what it is given.
        elif get_type_hints(cls)["payload"] is Decimal:
            value = cls(Decimal(said))  # type: ignore[call-arg]
        else:
            value = cls(said)  # type: ignore[call-arg]
        self._value_nodes[node] = ValueNode(node, value)
        self._occurred_in[node] = session

        return node

    def _mentioned(self, written: dict[str, Any]) -> NodeId:
        """The value node a mention re-says, which an earlier edge wrote."""

        node = NodeId(written["id"])
        if not self._repeat(written):
            if not self._oracle:
                raise TwinParseError(f"node {node} first written re-said")
            # Re-said here, it entered outside the text.
            self._unplaced.add(node)

        return node

    def _repeat(self, written: dict[str, Any]) -> bool:
        """Whether the node was written before, refusing a differing repeat."""

        first = self._written.setdefault(written["id"], written)
        if first is written:
            return False
        if first != written or list(first) != list(written):
            raise TwinParseError(
                f"node {written['id']} differs from its first writing:"
                f" {written!r}, first {first!r}"
            )

        return True


def _kind(written: Any) -> tuple[str, ...] | None:
    """The field set a node is written with, None for no node."""

    if not isinstance(written, dict):
        return None

    return tuple(written)


def _date(said: Any) -> date:
    """The date a twin writes as in "4 August 2022"."""

    match = _DATE.fullmatch(said) if isinstance(said, str) else None
    if match is None or match[2] not in _MONTHS:
        raise TwinParseError(f"no date: {said!r}")

    return date(int(match[3]), _MONTHS[match[2]], int(match[1]))
