from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum, auto

from mbench.core.records.frozen import freeze
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, Link, Record
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack


class EdgeKind(Enum):
    """What an edge joins: an entity to a value node or entity, or a session."""

    VALUE = auto()
    STRUCTURAL = auto()
    OCCURRED_IN = auto()
    # The relation a mention is written with, the same for every pack.
    SAID_IN = "saidIn"


@dataclass(frozen=True)
class EntityNode:
    """A thing with a history: its id and its type, nothing else."""

    id: NodeId
    type: str


@dataclass(frozen=True)
class ValueNode:
    """One version of one fact: a value at one write."""

    id: NodeId
    value: ValueClass


@dataclass(frozen=True)
class Edge:
    """An edge, a value or structural edge is labelled with its relation."""

    kind: EdgeKind
    source: NodeId
    target: NodeId | int
    relation: str | None = None


type Pair = tuple[NodeId, str]


@dataclass(frozen=True)
class SessionBlock:
    """What one session added to the graph."""

    session: int
    entity_nodes: frozenset[EntityNode]
    value_nodes: frozenset[ValueNode]
    value_edges: frozenset[Edge]
    structural_edges: frozenset[Edge]
    # The earlier value nodes this session re-said. Whole nodes, not ids, so a
    # reader of the block has each value without looking it up.
    mentions: frozenset[ValueNode]
    # The value and structural edges above and a `saidIn` edge per mention,
    # in the order the fold met their disclosures: layout, not a fact.
    edges: tuple[Edge, ...] = ()


@dataclass(frozen=True)
class Graph:
    """The knowledge trace: every node something disclosed, and its edges."""

    # The session each entity node and value node entered the trace in.
    _occurred_in: Mapping[NodeId, int] = field(
        default_factory=lambda: freeze({})
    )
    _entity_nodes: Mapping[NodeId, EntityNode] = field(
        default_factory=lambda: freeze({})
    )
    _value_nodes: Mapping[NodeId, ValueNode] = field(
        default_factory=lambda: freeze({})
    )
    # Each pair's value nodes, unordered: version order is read from the
    # sessions they occurred in, so storing an order could only contradict it.
    _value_nodes_by_pair: Mapping[Pair, frozenset[NodeId]] = field(
        default_factory=lambda: freeze({})
    )
    # The later sessions that re-said each value node, for those that have any.
    _said_in: Mapping[NodeId, frozenset[int]] = field(
        default_factory=lambda: freeze({})
    )
    # Each link disclosed, by its INIT only: a link is never re-said.
    _links: Mapping[Pair, NodeId] = field(default_factory=lambda: freeze({}))
    # Each session's edges in the order the fold met them, for a block to be
    # written in. Layout, not a fact, so two graphs equal but for it are equal.
    _edge_order: Mapping[int, tuple[Edge, ...]] = field(
        default_factory=lambda: freeze({}), compare=False
    )

    def entity_nodes(self) -> frozenset[EntityNode]:
        """Every entity something was said about."""

        return frozenset(self._entity_nodes.values())

    def value_nodes(self) -> frozenset[ValueNode]:
        """Every value node."""

        return frozenset(self._value_nodes.values())

    def session_nodes(self) -> frozenset[int]:
        """The index of every session something entered or was re-said in."""

        return frozenset(self._occurred_in.values()).union(
            *self._said_in.values()
        )

    def update_chain(self, pair: Pair) -> tuple[ValueNode, ...]:
        """The pair's value nodes in session order, oldest first."""

        # Nodes of one session (a conflict's two halves) have no order of
        # their own, the id only makes the chain the same on every run.
        nodes = sorted(
            self._value_nodes_by_pair.get(pair, ()),
            key=lambda node: (self._occurred_in[node], node),
        )

        return tuple(self._value_nodes[node] for node in nodes)

    def versions(self, pair: Pair) -> int:
        """How many writes the pair has had, one value node each."""

        return len(self._value_nodes_by_pair.get(pair, ()))

    def latest(self, pair: Pair) -> frozenset[ValueNode]:
        """The pair's value nodes of its latest session, two for a conflict."""

        nodes = self._value_nodes_by_pair.get(pair, frozenset())
        if not nodes:
            return frozenset()

        last = max(self._occurred_in[node] for node in nodes)

        return frozenset(
            self._value_nodes[node]
            for node in nodes
            if self._occurred_in[node] == last
        )

    def occurred_in(self, node: NodeId) -> int:
        """The session the entity or value node entered the trace in."""

        return self._occurred_in[node]

    def mentions(self, node: NodeId) -> frozenset[int]:
        """The later sessions that re-said the value node."""

        return self._said_in.get(node, frozenset())

    def links(self) -> Mapping[Pair, NodeId]:
        """Every structural link, by its entity and relation, in its order."""

        return self._links

    def block(self, session: int) -> SessionBlock:
        """What the session created, plus its mentions."""

        created = {
            node
            for node, entered in self._occurred_in.items()
            if entered == session
        }

        return SessionBlock(
            session=session,
            entity_nodes=frozenset(
                entity
                for node, entity in self._entity_nodes.items()
                if node in created
            ),
            value_nodes=frozenset(
                value
                for node, value in self._value_nodes.items()
                if node in created
            ),
            value_edges=frozenset(
                edge for edge in self._value_edges() if edge.target in created
            ),
            # A link is written by its entity's INIT, so it enters with it.
            structural_edges=frozenset(
                edge
                for edge in self._structural_edges()
                if edge.source in created
            ),
            mentions=frozenset(
                self._value_nodes[node]
                for node, sessions in self._said_in.items()
                if session in sessions
            ),
            edges=self._edge_order.get(session, ()),
        )

    def edges(self) -> frozenset[Edge]:
        """Every edge: value, structural, each `occurredIn`, each mention."""

        occurred_in = {
            Edge(EdgeKind.OCCURRED_IN, node, session)
            for node, session in self._occurred_in.items()
        }
        said_in = {
            Edge(EdgeKind.SAID_IN, node, session)
            for node, sessions in self._said_in.items()
            for session in sessions
        }

        return (
            self._value_edges()
            | self._structural_edges()
            | occurred_in
            | said_in
        )

    def contains(self, other: "Graph") -> bool:
        """Whether this graph has every node, by id, and edge of the other."""

        # Every node has an `occurredIn` edge and every session node an edge
        # into it, so holding the edges holds the nodes.
        return other.edges() <= self.edges()

    def _value_edges(self) -> frozenset[Edge]:
        """The edge from each value node's entity to the node."""

        return frozenset(
            Edge(EdgeKind.VALUE, entity, node, relation)
            for (entity, relation), nodes in self._value_nodes_by_pair.items()
            for node in nodes
        )

    def _structural_edges(self) -> frozenset[Edge]:
        """The edge of each link, from its entity to the link's target."""

        return frozenset(
            Edge(EdgeKind.STRUCTURAL, entity, target, relation)
            for (entity, relation), target in self._links.items()
        )


def evolve_trace(
    graph: Graph, disclosure: Disclosure, pack: LoadedPack
) -> Graph:
    """The graph after one disclosure: a node, an edge, a mention or nothing."""

    pair = (disclosure.entity, disclosure.relation)
    if isinstance(disclosure.value, Link):
        # A link is disclosed once, by its INIT, so it never re-says one.
        graph = _with_entity(graph, disclosure, pack)
        target = disclosure.value.target
        # Said again, the link adds nothing, so it is not ordered twice.
        if graph._links.get(pair) == target:
            return graph

        graph = replace(graph, _links=freeze({**graph._links, pair: target}))
        edge = Edge(
            EdgeKind.STRUCTURAL, disclosure.entity, target, disclosure.relation
        )

        return _with_edge(graph, edge, disclosure.session)

    restated = _restated(graph, disclosure)
    if restated is not None:
        return _mentioned(graph, restated, disclosure.session)

    graph = _with_entity(graph, disclosure, pack)
    nodes = graph._value_nodes_by_pair.get(pair, frozenset())
    node = ValueNode(disclosure.node_id, disclosure.value)

    graph = replace(
        graph,
        _occurred_in=freeze(
            {**graph._occurred_in, node.id: disclosure.session}
        ),
        _value_nodes=freeze({**graph._value_nodes, node.id: node}),
        _value_nodes_by_pair=freeze(
            {**graph._value_nodes_by_pair, pair: nodes | {node.id}}
        ),
    )
    edge = Edge(EdgeKind.VALUE, disclosure.entity, node.id, disclosure.relation)

    return _with_edge(graph, edge, disclosure.session)


def _with_edge(graph: Graph, edge: Edge, session: int) -> Graph:
    """The graph with the edge last in its session's order."""

    order = graph._edge_order.get(session, ())

    return replace(
        graph,
        _edge_order=freeze({**graph._edge_order, session: (*order, edge)}),
    )


def _with_entity(
    graph: Graph, disclosure: Disclosure, pack: LoadedPack
) -> Graph:
    """The graph with the disclosure's entity node, entering in its session."""

    if disclosure.entity in graph._entity_nodes:
        return graph

    # A disclosure names no type, its ActionType knows the entity's. Only an
    # entity's first disclosure is read for it, since a later one may be
    # framed by an action type the pack does not hold (a READ).
    action = pack.action_types[disclosure.action_type]
    entity = EntityNode(disclosure.entity, action.referent_type)

    return replace(
        graph,
        _occurred_in=freeze(
            {**graph._occurred_in, entity.id: disclosure.session}
        ),
        _entity_nodes=freeze({**graph._entity_nodes, entity.id: entity}),
    )


def _restated(graph: Graph, disclosure: Disclosure) -> ValueNode | None:
    """The pair's latest value node that the disclosure re-says, if any."""

    # Every write changes its pair's value, and every disclosure states the
    # world, so a disclosure equal to the latest value can only re-say it.
    latest = graph.latest((disclosure.entity, disclosure.relation))

    return next(
        (node for node in latest if node.value == disclosure.value), None
    )


def _mentioned(graph: Graph, node: ValueNode, session: int) -> Graph:
    """The graph with the node re-said in the session, if that is later."""

    # Re-said in its own session, the node is the second half of an agreeing
    # double disclosure, or a READ beside the write: nothing new is said.
    # In an earlier session the node did not yet exist to be re-said.
    if session <= graph._occurred_in[node.id]:
        return graph

    # Re-said twice in one later session, it is still one mention.
    said_in = graph._said_in.get(node.id, frozenset())
    if session in said_in:
        return graph

    graph = replace(
        graph, _said_in=freeze({**graph._said_in, node.id: said_in | {session}})
    )

    return _with_edge(graph, Edge(EdgeKind.SAID_IN, node.id, session), session)


def fold_trace(
    records: Iterable[Record],
    pack: LoadedPack,
    start: Graph | None = None,
) -> Graph:
    """The graph of the log's disclosures, from the given or empty state."""

    graph = Graph() if start is None else start

    for record in records:
        if isinstance(record, Disclosure):
            graph = evolve_trace(graph, record, pack)

    return graph
