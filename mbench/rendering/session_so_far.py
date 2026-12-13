from dataclasses import dataclass
from typing import NamedTuple

from mbench.rendering.broker_view import DisclosureView
from mbench.rendering.planner import PlannedTurn


@dataclass(frozen=True)
class AcceptedTurn:
    """A reply that passed the per-turn checks, as the session keeps it."""

    speaker: str
    # Stripped of surrounding whitespace, nothing else.
    text: str
    # The labels the reply cited, repeats removed, in their first order.
    cited: tuple[str, ...]


@dataclass(frozen=True)
class Said:
    """An accepted reply, with the planned turn it says."""

    accepted: AcceptedTurn
    turn: PlannedTurn

    @property
    def stated(self) -> tuple[DisclosureView, ...]:
        """The disclosures the turn states that its reply cited, in order."""

        return tuple(
            disclosure
            for disclosure in self.turn.stated
            if disclosure.label in self.accepted.cited
        )


class Line(NamedTuple):
    """A line of the transcript: who said it, and what."""

    speaker: str
    text: str


@dataclass(frozen=True)
class SessionSoFar:
    """The turns a session has accepted, in order, each with its plan."""

    turns: tuple[Said, ...] = ()

    def accept(
        self, accepted: AcceptedTurn, turn: PlannedTurn
    ) -> "SessionSoFar":
        """The session so far once a reply that passed `check_turn` says it."""

        # That check keeps the reply's citations to the turn's own, so they
        # are not checked again here.
        return SessionSoFar((*self.turns, Said(accepted, turn)))

    @property
    def named(self) -> frozenset[str]:
        """The handles of the entities the accepted turns have named."""

        # A link's target is named when a reply cites the link, never by a
        # raise, which states nothing.
        entities = (
            handle for said in self.turns for handle in said.turn.entities
        )
        targets = (
            disclosure.target.handle
            for disclosure in self.stated
            if disclosure.target is not None
        )

        return frozenset((*entities, *targets))

    @property
    def stated(self) -> tuple[DisclosureView, ...]:
        """Every disclosure the accepted turns stated, in the order said."""

        # The plan states each disclosure in one turn only, so none repeats.
        return tuple(
            disclosure for said in self.turns for disclosure in said.stated
        )

    @property
    def transcript(self) -> tuple[Line, ...]:
        """Each accepted turn's speaker and text, in order."""

        return tuple(
            Line(said.accepted.speaker, said.accepted.text)
            for said in self.turns
        )
