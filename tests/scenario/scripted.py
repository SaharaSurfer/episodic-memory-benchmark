from collections.abc import Iterable
from dataclasses import dataclass, replace
from random import Random

from hypothesis import strategies as st

from mbench.config import BenchmarkConfig, Grid, Tiers
from mbench.core.records.log import InitEvent, IntentStep, Log
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import (
    Binding,
    Candidate,
    CandidateKind,
    Chooser,
    ChooserLog,
    SessionContext,
)
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport

SEEDS = st.integers(min_value=0, max_value=2**64 - 1)

# Bands the synthetic pack can fill under Uniform: the mount codes run out
# after three telescopes, and the errands bound to them keep the later
# sessions going. The levels need not be the config's: the key alone says
# how many sessions.
UNIFORM_CONFIG = BenchmarkConfig(
    pack="synthetic",
    tiers=Tiers(edges=(4, 8, 12, 16), mix=(1, 2, 1)),
    grid=Grid(num_sessions=(4,)),
)
UNIFORM_KEYS = st.builds(ScenarioKey, seed=SEEDS, num_sessions=st.just(4))

# Wide enough that a session ends only when the script picks nothing.
WIDE = (50, 100)


def uncapped(pack: Pack) -> LoadedPack:
    """The pack loaded with no live caps, so none cuts a script short."""

    assert pack.behaviour is not None

    return load(replace(pack, behaviour=replace(pack.behaviour, live_caps={})))


@dataclass(frozen=True)
class Offer:
    """What the chooser was shown at one call: the session and the list."""

    session: int
    legal: tuple[Candidate, ...]


@dataclass(frozen=True)
class First:
    """A wish for the intent's first binding offered, by entity id."""

    intent: str


@dataclass(frozen=True)
class Last:
    """A wish for the intent's last binding offered, by entity id."""

    intent: str


@dataclass(frozen=True)
class Due:
    """A wish for the intent's first due step offered."""

    intent: str


# An intent name for its empty binding, an (intent, binding) pair, or a
# `First` or `Last` for a binding whose ids the test can't know yet, each a
# start; a `Due` for a due step; None to pick nothing, which ends the
# session.
type Wish = str | tuple[str, Binding] | First | Last | Due | None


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
        if wish is None:
            return None

        in_order = reversed(legal) if isinstance(wish, Last) else legal
        for candidate in in_order:
            if _grants(wish, candidate):
                return candidate

        raise AssertionError(f"{wish} is not offered in {legal}")


def _grants(
    wish: First | Last | Due | tuple[str, Binding], candidate: Candidate
) -> bool:
    """Whether the candidate is the one wished for, the list sorted by id."""

    if isinstance(wish, Due):
        return (candidate.intent, candidate.kind) == (
            wish.intent,
            CandidateKind.DUE,
        )
    if candidate.kind is not CandidateKind.START:
        return False
    if isinstance(wish, First | Last):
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


def generate_in_band(
    script: Iterable[Wish],
    pack: LoadedPack,
    band: tuple[int, int],
    num_sessions: int = 1,
    seed: int = 1,
) -> Generated:
    """Generate with every session in the band, picking as scripted."""

    low, high = band
    config = BenchmarkConfig(
        pack="synthetic",
        tiers=Tiers(edges=(low, high), mix=(1,)),
        grid=Grid(num_sessions=(1,)),
    )

    return generate_scripted(
        script, pack, config, ScenarioKey(seed, num_sessions)
    )


def created(base_log: Log, action_type: str) -> list[InitEvent]:
    """The INIT events of the ActionType, in log order."""

    return [
        record
        for record in base_log.records
        if isinstance(record, InitEvent) and record.action_type == action_type
    ]


def due(intent: str, legal: tuple[Candidate, ...]) -> list[Candidate]:
    """The intent's due steps on the list."""

    return [
        candidate
        for candidate in legal
        if (candidate.intent, candidate.kind) == (intent, CandidateKind.DUE)
    ]


def due_sessions(generated: Generated, intent: str) -> set[int]:
    """The sessions in which the intent's step was offered as due."""

    return {
        offer.session for offer in generated.offers if due(intent, offer.legal)
    }


def intent_steps(base_log: Log) -> list[tuple[int, IntentStep | None]]:
    """Per accepted command, its session and intent step."""

    return [
        (accepted.command.session, accepted.intent_step)
        for accepted in base_log.accepted
    ]
