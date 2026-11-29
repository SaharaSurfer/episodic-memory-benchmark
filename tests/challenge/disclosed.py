import datetime

from mbench.core.folds.graph import Graph, ValueNode, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, Log, SessionRow
from mbench.core.values.protocol import ValueClass
from tests.challenge.writer import PACK
from tests.packs.base.pack import ASTRONOMER, INSTALL_TELESCOPE

# The first session's date; each later one is a day on, so every session
# has an exact form and shares its month with the ones beside it.
FIRST_DATE = datetime.date(2022, 3, 1)


class Disclosed:
    """A graph written disclosure by disclosure, every node id named.

    Legality never sees it, so a test writes exactly the graph it reads,
    a conflict's two halves included.
    """

    def __init__(self) -> None:
        """Start a graph of no disclosure."""

        self._said: list[Disclosure] = []

    def say(
        self, session: int, entity: str, relation: str, value: ValueClass
    ) -> NodeId:
        """Disclose a telescope's value in the session; return its node id."""

        node = NodeId(f"{entity}-{relation}-{len(self._said)}")
        # The ActionType gives the entity its type, and nothing else here.
        self._said.append(
            Disclosure(
                session,
                ASTRONOMER.name,
                INSTALL_TELESCOPE,
                ASTRONOMER.name,
                NodeId(entity),
                relation,
                value,
                node,
            )
        )

        return node

    @property
    def graph(self) -> Graph:
        """The graph of every disclosure so far."""

        return fold_trace(self._said, PACK)

    @property
    def log(self) -> Log:
        """A log of the sessions alone, each dated a day after the last."""

        sessions = {disclosure.session for disclosure in self._said}

        return Log(
            sessions={
                index: SessionRow(
                    index, date=FIRST_DATE + datetime.timedelta(index - 1)
                )
                for index in range(1, max(sessions) + 1)
            }
        )

    def node(self, node: NodeId) -> ValueNode:
        """The value node of the id."""

        (found,) = [
            each for each in self.graph.value_nodes() if each.id == node
        ]

        return found
