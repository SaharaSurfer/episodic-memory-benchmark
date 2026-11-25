from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from random import Random

from mbench.config import Band, BenchmarkConfig
from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import DryRun, LogBuilder
from mbench.core.records.log import Log, SessionRow
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.values.factory import FillRefusal
from mbench.packs.spec import LoadedIntent, LoadedPack
from mbench.scenario.calendar import plan_calendar
from mbench.scenario.choosers import (
    Binding,
    Candidate,
    CandidateKind,
    Chooser,
    ChooserLog,
    Pick,
    SessionContext,
)
from mbench.scenario.intents import (
    StepRefusal,
    bindings,
    count_disclosures,
    dry_run_group,
)
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport, SessionReport


def generate(
    key: ScenarioKey,
    pack: LoadedPack,
    config: BenchmarkConfig,
    chooser: Chooser,
) -> tuple[Log, ChooserLog, GenerationReport]:
    """The base log, chooser log and generation report the key decides."""

    tiers = config.tiers
    calendar = tuple(enumerate(plan_calendar(key, tiers), start=1))

    # The world starts empty; only the session table is known up front.
    builder = LogBuilder(
        pack,
        id_seed=fork_seed(key.seed, "ids"),
        sessions={index: SessionRow(index, tier) for index, tier in calendar},
    )
    caps = _draw_live_caps(key, pack)
    generation = _Generation(key, pack, builder, chooser, caps)

    sessions = tuple(
        generation.fill(SessionContext(index, tier, tiers.band(tier), said=0))
        for index, tier in calendar
    )

    report = GenerationReport(
        key=key,
        sessions=sessions,
        live_caps=caps,
        refusals=generation.refusals,
    )

    return builder.log, ChooserLog(tuple(generation.picks)), report


class _Generation:
    """One scenario's sessions being filled, and what they log."""

    def __init__(
        self,
        key: ScenarioKey,
        pack: LoadedPack,
        builder: LogBuilder,
        chooser: Chooser,
        caps: Mapping[str, int],
    ) -> None:
        """Start with no intent started, no pick and no refusal."""

        self._key = key
        self._pack = pack
        self._builder = builder
        self._chooser = chooser
        self._caps = caps
        self._chooser_stream: Random = fork_stream(key.seed, "chooser")
        self._started = 0
        self.picks: list[Pick] = []
        # Per (intent, reason), the dry runs refused for it.
        self.refusals: Counter[tuple[str, str]] = Counter()

    def fill(self, ctx: SessionContext) -> SessionReport:
        """Pick until the session reaches its band or nothing legal fits."""

        said = 0
        # The (intent, binding) pairs started in this session.
        started: set[tuple[str, Binding]] = set()

        while said < ctx.band.low:
            legal = self._legal_list(ctx.index, ctx.band, said, started)
            if not legal:
                break

            pick = self._chooser.choose(
                replace(ctx, said=said),
                list(legal),
                self._chooser_stream,
            )
            if pick is None:
                break
            if pick not in legal:
                raise ValueError(f"{pick} is not on the legal list")

            # As dry-run: nothing is drawn or checked a second time.
            self._builder.commit(legal[pick])
            self._started += 1
            started.add((pick.intent, pick.binding))
            self.picks.append(Pick(ctx.index, len(legal), pick))
            said += pick.disclosures

        return SessionReport(
            ctx.index,
            ctx.tier,
            ctx.band,
            length=said,
            shortfall=max(0, ctx.band.low - said),
        )

    def _legal_list(
        self,
        session: int,
        band: Band,
        said: int,
        started: set[tuple[str, Binding]],
    ) -> dict[Candidate, DryRun]:
        """Each candidate whose dry run passes and fits, with its dry run."""

        legal: dict[Candidate, DryRun] = {}

        for intent in self._pack.intents.values():
            if not _startable(intent):
                continue

            # Every binding of its roles; one with none has the empty one.
            for binding in bindings(intent, self._builder.registry, self._pack):
                if (intent.name, binding) in started:
                    continue

                run = self._dry_run(intent, binding, session)
                if not isinstance(run, DryRun):
                    self.refusals[(intent.name, str(run))] += 1
                    continue

                disclosures = count_disclosures(run)
                if said + disclosures < band.high:
                    candidate = Candidate(
                        intent.name, CandidateKind.START, binding, disclosures
                    )
                    legal[candidate] = run

        return legal

    def _dry_run(
        self, intent: LoadedIntent, binding: Binding, session: int
    ) -> DryRun | Refusal | FillRefusal | StepRefusal:
        """The intent's first step group tried for the binding, or a refusal."""

        # Its own stream, so the same candidate draws the same values each
        # time it is offered in the session, whatever else was tried.
        seed = fork_seed(
            self._key.seed, "start", session, intent.name, *binding
        )

        return dry_run_group(
            self._builder,
            self._pack,
            intent,
            intent.step_groups[0],
            session,
            instance=self._started + 1,
            seed=seed,
            binding=binding,
            caps=self._caps,
        )


def _draw_live_caps(key: ScenarioKey, pack: LoadedPack) -> dict[str, int]:
    """Per type with a range, the scenario's cap drawn from it."""

    stream = fork_stream(key.seed, "caps")

    # By name, so the draws don't hang on the order the pack declares types.
    return {
        entity_type: stream.randint(bounds.lo, bounds.hi)
        for entity_type, bounds in sorted(pack.live_caps.items())
    }


def _startable(intent: LoadedIntent) -> bool:
    """Whether the loop starts the intent: one with one step group."""

    # Arcs are not started yet.
    return len(intent.step_groups) == 1
