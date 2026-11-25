from dataclasses import dataclass
from random import Random
from typing import Protocol

from mbench.config import Band


@dataclass(frozen=True)
class SessionContext:
    """The session a pick is made in, and how much it has said so far."""

    index: int
    tier: int
    band: Band
    said: int


@dataclass(frozen=True)
class Candidate:
    """One entry of the legal list, as the Chooser sees it."""

    intent: str


class Chooser(Protocol):
    """The seam that picks one candidate from the legal list, or none."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """The candidate picked from the legal list, or None to pick none."""
        ...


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
