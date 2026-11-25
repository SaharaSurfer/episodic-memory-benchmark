from dataclasses import dataclass
from enum import Enum, auto
from random import Random
from typing import Protocol

from mbench.config import Band
from mbench.core.records.ids import NodeId

# The entities an intent's roles are bound to, in the roles' order.
type Binding = tuple[NodeId, ...]


@dataclass(frozen=True)
class SessionContext:
    """The session a pick is made in, and how much it has said so far."""

    index: int
    tier: int
    band: Band
    said: int


class CandidateKind(Enum):
    """Whether a candidate starts an intent or runs an arc's due step."""

    START = auto()
    DUE = auto()


@dataclass(frozen=True)
class Candidate:
    """One entry of the legal list, as the Chooser sees it."""

    intent: str
    kind: CandidateKind
    # For a due step, the binding its arc started with.
    binding: Binding
    # The backbone disclosures its step group would add to the session.
    disclosures: int
    # For a due step, its arc's intent instance and its own step number;
    # None for a start, whose instance is numbered only once it is picked.
    instance: int | None = None
    step: int | None = None


class Chooser(Protocol):
    """The seam that picks one candidate from the legal list, or none."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """The candidate picked from the legal list, or None to pick none."""
        ...


class Uniform:
    """Picks an intent to start or a due step uniformly, then a binding."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """A uniform choice, then a uniform binding of it; none if none."""

        if not legal:
            return None

        # Two stages, so an intent with many bindings is no likelier to be
        # picked than one with a single binding. Each due step is a choice
        # of its own, with one candidate, alike with each intent to start.
        choices = list(dict.fromkeys(_choice(candidate) for candidate in legal))
        choice = rng.choice(choices)

        return rng.choice(
            [candidate for candidate in legal if _choice(candidate) == choice]
        )


def _choice(candidate: Candidate) -> tuple[str, int | None, int | None]:
    """What Uniform's first stage draws: an intent to start or a due step."""

    return (candidate.intent, candidate.instance, candidate.step)


@dataclass(frozen=True)
class Pick:
    """One pick: its session, how many candidates were offered, the choice."""

    session: int
    offered: int
    chosen: Candidate


@dataclass(frozen=True)
class ChooserLog:
    """Every pick of one scenario, in order."""

    picks: tuple[Pick, ...] = ()
