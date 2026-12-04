from collections.abc import Mapping

from mbench.core.folds.graph import Graph
from mbench.core.records.ids import NodeId
from mbench.core.records.log import SessionRow
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass


class DatedValues:
    """G_noisy's value nodes read with their sessions' dates."""

    def __init__(
        self, graph: Graph, sessions: Mapping[int, SessionRow]
    ) -> None:
        """Hold the value nodes and the session table that dates them."""

        self._graph = graph
        self._values = {node.id: node.value for node in graph.value_nodes()}
        self._sessions = sessions

    def value(self, node: NodeId) -> ValueClass:
        """The node's value as compared: an offset as the day it names."""

        value = self._values[node]
        # Counted from the session that created the node, never from a later
        # one that re-said it.
        if not isinstance(value, DayOffset):
            return value

        session = self._graph.occurred_in(node)
        day = self._sessions[session].date
        if day is None:
            raise ValueError(f"session {session} has no date")

        return CalendarDate(value.day(day))
