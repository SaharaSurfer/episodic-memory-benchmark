from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from mbench.core.folds.graph import Graph
from mbench.core.records.ids import NodeId
from mbench.packs.declared import Direction


@dataclass(frozen=True)
class Hop:
    """One structural link a question's path walks, and which way."""

    link: str
    direction: Direction

    def owner(self, start: NodeId, end: NodeId) -> NodeId:
        """The entity whose INIT wrote the link: the one it leaves."""

        return start if self.direction is Direction.FORWARD else end


class Paths:
    """A graph's entities and structural links, walkable either way."""

    def __init__(self, graph: Graph) -> None:
        """Index the graph's links from each end."""

        self._types = {node.id: node.type for node in graph.entity_nodes()}
        # Per entity, its links out and the links into it, each in the
        # order the graph disclosed them: by the linking entity's creation.
        self._out: dict[NodeId, list[tuple[str, NodeId]]] = defaultdict(list)
        self._in: dict[NodeId, list[tuple[str, NodeId]]] = defaultdict(list)
        for (entity, link), target in graph.links().items():
            self._out[entity].append((link, target))
            self._in[target].append((link, entity))

    def type_of(self, entity: NodeId) -> str:
        """The entity's type."""

        return self._types[entity]

    def steps(self, entity: NodeId) -> Iterator[tuple[Hop, NodeId]]:
        """Every one-link step from the entity, and where it lands."""

        for link, target in self._out.get(entity, ()):
            yield Hop(link, Direction.FORWARD), target
        for link, source in self._in.get(entity, ()):
            yield Hop(link, Direction.BACKWARD), source

    def ends(self, entity: NodeId, hop: Hop) -> tuple[NodeId, ...]:
        """Every entity one hop from the entity reaches, in order."""

        # A backward hop reaches every entity linking to this one by the
        # link, whatever its type.
        linked = self._out if hop.direction is Direction.FORWARD else self._in

        return tuple(
            other for link, other in linked.get(entity, ()) if link == hop.link
        )

    def end(self, entity: NodeId, path: Sequence[Hop]) -> NodeId | None:
        """The one entity the path reaches; None if a hop forks or breaks."""

        for hop in path:
            ends = self.ends(entity, hop)
            if len(ends) != 1:
                return None
            (entity,) = ends

        return entity
