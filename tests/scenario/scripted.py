from collections.abc import Iterable
from dataclasses import dataclass
from random import Random

from mbench.config import BenchmarkConfig
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import (
    Binding,
    Candidate,
    Chooser,
    ChooserLog,
    SessionContext,
)
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport


@dataclass(frozen=True)
class Offer:
    """What the chooser was shown at one call: the session and the list."""

    session: int
    legal: tuple[Candidate, ...]


@dataclass(frozen=True)
class First:
    """A wish for the intent's first binding offered, by entity id."""

    intent: str


# An intent name for its empty binding, an (intent, binding) pair, or a
# `First` for a binding whose ids the test can't know yet.
type Wish = str | tuple[str, Binding] | First


class Scripted:
    """A chooser that picks named candidates in order, then picks none."""

    def __init__(self, script: Iterable[Wish]) -> None:
        """Pick these in order, each a wish as `Wish` reads."""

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

        wish = self._script.pop(0)
        for candidate in legal:
            if _grants(wish, candidate):
                return candidate

        raise AssertionError(f"{wish} is not offered in {legal}")


def _grants(wish: First | tuple[str, Binding], candidate: Candidate) -> bool:
    """Whether the candidate is the one wished for, the list sorted by id."""

    if isinstance(wish, First):
        return candidate.intent == wish.intent

    return (candidate.intent, candidate.binding) == wish


class Recording:
    """A chooser that picks as another does, keeping what it was shown."""

    def __init__(self, chooser: Chooser) -> None:
        """Pick as `chooser` picks."""

        self._chooser = chooser
        self.offers: list[Offer] = []

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """The wrapped chooser's pick, after noting the list."""

        self.offers.append(Offer(ctx.index, tuple(legal)))

        return self._chooser.choose(ctx, legal, rng)


class PickNothing:
    """A chooser that never picks, so every session ends empty."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """None, whatever is offered."""

        return None


@dataclass(frozen=True)
class Generated:
    """What a scripted generation gave, and what its chooser was shown."""

    base_log: Log
    chooser_log: ChooserLog
    report: GenerationReport
    offers: list[Offer]


def generate_scripted(
    script: Iterable[Wish],
    pack: LoadedPack,
    config: BenchmarkConfig,
    key: ScenarioKey,
) -> Generated:
    """Generate picking as scripted, every wish granted."""

    chooser = Scripted(script)

    outputs = generate(key, pack, config, chooser)

    # A wish left over means the loop stopped before the test meant it to.
    assert chooser.done
    return Generated(*outputs, offers=chooser.offers)
