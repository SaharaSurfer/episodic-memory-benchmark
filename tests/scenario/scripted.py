from collections.abc import Iterable
from dataclasses import dataclass
from random import Random

from mbench.scenario.choosers import Binding, Candidate, SessionContext


@dataclass(frozen=True)
class Offer:
    """What the chooser was shown at one call: the session and the list."""

    session: int
    legal: tuple[Candidate, ...]


class Scripted:
    """A chooser that picks named candidates in order, then picks none."""

    def __init__(self, script: Iterable[str | tuple[str, Binding]]) -> None:
        """Pick these in order, each an intent name or (intent, binding)."""

        self._script = [
            (wish, ()) if isinstance(wish, str) else wish for wish in script
        ]
        self.offers: list[Offer] = []

    @property
    def done(self) -> bool:
        """Whether every scripted candidate was picked."""

        return not self._script

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """The next scripted candidate, failing the test if it isn't legal."""

        self.offers.append(Offer(ctx.index, tuple(legal)))

        if not self._script:
            return None

        intent, binding = self._script.pop(0)
        for candidate in legal:
            if candidate.intent == intent and candidate.binding == binding:
                return candidate

        raise AssertionError(f"{intent} {binding} is not offered in {legal}")


class PickNothing:
    """A chooser that never picks, so every session ends empty."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """None, whatever is offered."""

        return None
