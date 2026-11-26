from collections import Counter
from dataclasses import replace
from random import Random

from mbench.config import Band, BenchmarkConfig
from mbench.core.log_builder import LogBuilder
from mbench.core.records.log import Log, SessionRow
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.packs.spec import LoadedPack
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
from mbench.scenario.commitments import Commitments
from mbench.scenario.dry_runs import (
    DryRuns,
    GroupRun,
    SkipReason,
    first_step,
)
from mbench.scenario.intents import bindings
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import (
    GenerationReport,
    GroupTally,
    SessionReport,
    SkippedStep,
)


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
    commitments = Commitments(len(calendar))
    dry_runs = DryRuns(key, pack, builder, caps, commitments, len(calendar))
    generation = _Generation(key, pack, builder, chooser, commitments, dry_runs)

    sessions = tuple(
        generation.fill(SessionContext(index, tier, tiers.band(tier), said=0))
        for index, tier in calendar
    )
    # Arcs may stay unfinished: a scenario is not a completed story.
    commitments.end_scenario()

    report = GenerationReport(
        key=key,
        sessions=sessions,
        live_caps=caps,
        refusals=dict(dry_runs.refusals),
        arc_steps=commitments.arc_steps,
        # Those inside a run and those of a group skipped whole, merged.
        skipped_steps=tuple(
            sorted(
                [*generation.skipped_steps, *commitments.skipped_steps],
                key=lambda skipped: (skipped.instance, skipped.step),
            )
        ),
        blocked_one_ofs=generation.blocked_one_ofs,
        step_groups=generation.step_groups(),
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
        commitments: Commitments,
        dry_runs: DryRuns,
    ) -> None:
        """Start with no pick."""

        self._pack = pack
        self._builder = builder
        self._chooser = chooser
        self._commitments = commitments
        self._dry_runs = dry_runs
        self._chooser_stream: Random = fork_stream(key.seed, "chooser")
        self.picks: list[Pick] = []
        # Steps a run left out for a role it never bound.
        self.skipped_steps: list[SkippedStep] = []
        # Per (intent, step) of a `one_of`, its runs that left out a refused
        # alternative.
        self.blocked_one_ofs: Counter[tuple[str, int]] = Counter()
        # Per (intent, step) of a step group's first step: those offered, and
        # its runs.
        self._offered: Counter[tuple[str, int]] = Counter()
        self._ran: Counter[tuple[str, int]] = Counter()

    def fill(self, ctx: SessionContext) -> SessionReport:
        """Run the forced steps, then pick until the band or nothing fits."""

        # Outside the band: an obligation runs however much it says.
        said = self._force(ctx.index)
        # Past the most the band holds, only forced steps can have put it.
        overshoot = max(0, said - (ctx.band.high - 1))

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
            run = legal[pick]
            if pick.instance is None:
                intent = self._pack.intents[pick.intent]
                instance = self._commitments.start(
                    intent, pick.binding, run.entities, ctx.index
                )
                self._commit(pick.intent, first_step(intent), instance, run)
                started.add((pick.intent, pick.binding))
            else:
                # A due step names its own.
                assert pick.step is not None
                self._commit(pick.intent, pick.step, pick.instance, run)
                self._commitments.advance(
                    pick.instance, run.entities, ctx.index
                )
            self.picks.append(Pick(ctx.index, len(legal), pick))
            said += pick.disclosures

        self._commitments.end_session(ctx.index)

        return SessionReport(
            ctx.index,
            ctx.tier,
            ctx.band,
            length=said,
            shortfall=max(0, ctx.band.low - said),
            forced_overshoot=overshoot,
        )

    def _force(self, session: int) -> int:
        """Run each obligation whose window ends now; the disclosures said."""

        said = 0

        for commitment in self._commitments.forced(session):
            run = self._dry_runs.due(commitment, session)
            if not isinstance(run, GroupRun):
                self._commitments.refused(commitment.instance, run, session)
                continue

            self._commit(
                commitment.intent.name,
                commitment.step,
                commitment.instance,
                run,
            )
            self._commitments.advance(
                commitment.instance, run.entities, session, forced=True
            )
            said += run.disclosures

        return said

    def _commit(
        self, intent: str, step: int, instance: int, run: GroupRun
    ) -> None:
        """Add the run of the step's group to the log, and to the report."""

        self._builder.commit(run.run)
        self._ran[(intent, step)] += 1

        for skipped in run.skipped:
            self.skipped_steps.append(
                SkippedStep(intent, instance, skipped, SkipReason.ROLE_UNBOUND)
            )
        for one_of in run.blocked:
            self.blocked_one_ofs[(intent, one_of)] += 1

    def _legal_list(
        self,
        session: int,
        band: Band,
        said: int,
        started: set[tuple[str, Binding]],
    ) -> dict[Candidate, GroupRun]:
        """Each candidate whose dry run passes and fits, with its dry run."""

        legal: dict[Candidate, GroupRun] = {}

        for intent in self._pack.intents.values():
            # Every binding of its roles; one with none has the empty one.
            for binding in bindings(intent, self._builder.registry, self._pack):
                if (intent.name, binding) in started:
                    continue

                run = self._dry_runs.start(intent, binding, session)
                if not isinstance(run, GroupRun):
                    continue

                disclosures = run.disclosures
                if said + disclosures < band.high:
                    candidate = Candidate(
                        intent.name, CandidateKind.START, binding, disclosures
                    )
                    legal[candidate] = run
                    self._offered[(intent.name, first_step(intent))] += 1

        # Due steps continue an errand already started, so none is left out
        # for having started this session.
        for commitment in self._commitments.due(session):
            run = self._dry_runs.due(commitment, session)
            if not isinstance(run, GroupRun):
                self._commitments.refused(commitment.instance, run, session)
                continue
            self._commitments.passed(commitment.instance)

            # One kept out by the band alone stays pending.
            disclosures = run.disclosures
            if said + disclosures < band.high:
                candidate = Candidate(
                    commitment.intent.name,
                    CandidateKind.DUE,
                    commitment.binding,
                    disclosures,
                    instance=commitment.instance,
                    step=commitment.step,
                )
                legal[candidate] = run
                self._offered[(commitment.intent.name, commitment.step)] += 1

        return legal

    def step_groups(self) -> dict[tuple[str, int], GroupTally]:
        """Per step group tried, how its dry runs fared, in name order."""

        tried = self._dry_runs.tried
        passed = self._dry_runs.passed

        return {
            group: GroupTally(
                tried=tried[group],
                passed=passed.get(group, 0),
                offered=self._offered[group],
                ran=self._ran[group],
            )
            for group in sorted(tried)
        }


def _draw_live_caps(key: ScenarioKey, pack: LoadedPack) -> dict[str, int]:
    """Per type with a range, the scenario's cap drawn from it."""

    stream = fork_stream(key.seed, "caps")

    # By name, so the draws don't hang on the order the pack declares types.
    return {
        entity_type: stream.randint(bounds.lo, bounds.hi)
        for entity_type, bounds in sorted(pack.live_caps.items())
    }
