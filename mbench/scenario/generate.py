from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from random import Random

from mbench.config import Band, BenchmarkConfig
from mbench.core.dates import LogBounds, dating
from mbench.core.log_builder import DryRun, LogBuilder
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log, SessionRow
from mbench.core.records.seeds import fork_seed, fork_stream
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
from mbench.scenario.commitments import Commitment, Commitments
from mbench.scenario.intents import (
    DateTest,
    GroupRefusal,
    GroupRun,
    SkipReason,
    bindings,
    bound_roles,
    count_disclosures,
    dry_run_group,
)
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
    generation = _Generation(
        key, pack, builder, chooser, caps, len(calendar), commitments
    )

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
        refusals=generation.refusals,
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
        caps: Mapping[str, int],
        num_sessions: int,
        commitments: Commitments,
    ) -> None:
        """Start with no pick and no refusal."""

        self._key = key
        self._pack = pack
        self._builder = builder
        self._chooser = chooser
        self._caps = caps
        self._num_sessions = num_sessions
        self._commitments = commitments
        self._chooser_stream: Random = fork_stream(key.seed, "chooser")
        self._log_bounds: _Committed | None = None
        self.picks: list[Pick] = []
        # Per (intent, reason), the starts' dry runs refused for it.
        self.refusals: Counter[tuple[str, str]] = Counter()
        # Steps a run left out for a role it never bound.
        self.skipped_steps: list[SkippedStep] = []
        # Per (intent, step) of a `one_of`, its runs that left out a refused
        # alternative.
        self.blocked_one_ofs: Counter[tuple[str, int]] = Counter()
        # Per (intent, step) of a step group's first step: its dry runs, those
        # that passed, those offered, and its runs.
        self._tried: Counter[tuple[str, int]] = Counter()
        self._passed: Counter[tuple[str, int]] = Counter()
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
                self._commit(pick.intent, _first_step(intent), instance, run)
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
            run = self._dry_run_due(commitment, session)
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
            said += count_disclosures(run.run)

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

                run = self._dry_run(intent, binding, session)
                if not isinstance(run, GroupRun):
                    self.refusals[(intent.name, str(run))] += 1
                    continue

                disclosures = count_disclosures(run.run)
                if said + disclosures < band.high:
                    candidate = Candidate(
                        intent.name, CandidateKind.START, binding, disclosures
                    )
                    legal[candidate] = run
                    self._offered[(intent.name, _first_step(intent))] += 1

        # Due steps continue an errand already started, so none is left out
        # for having started this session.
        for commitment in self._commitments.due(session):
            run = self._dry_run_due(commitment, session)
            if not isinstance(run, GroupRun):
                self._commitments.refused(commitment.instance, run, session)
                continue
            self._commitments.passed(commitment.instance)

            # One kept out by the band alone stays pending.
            disclosures = count_disclosures(run.run)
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

    def _dry_run(
        self, intent: LoadedIntent, binding: Binding, session: int
    ) -> GroupRun | GroupRefusal:
        """The intent's first step group tried for the binding, or a refusal."""

        # Its own stream, so the same candidate draws the same values each
        # time it is offered in the session, whatever else was tried.
        seed = fork_seed(
            self._key.seed, "start", session, intent.name, *binding
        )

        run = dry_run_group(
            self._builder,
            self._pack,
            intent,
            intent.step_groups[0],
            session,
            instance=self._commitments.next_instance,
            seed=seed,
            entities=bound_roles(intent, binding),
            caps=self._caps,
            date_test=self._date_test(intent, 0, session, continues=None),
        )

        return self._tally(intent.name, _first_step(intent), run)

    def _dry_run_due(
        self, commitment: Commitment, session: int
    ) -> GroupRun | GroupRefusal:
        """The arc's next step group tried as the arc left it, or a refusal."""

        # Its own stream, as a start's, keyed by the step rather than the
        # binding: two instances of an arc may share one.
        seed = fork_seed(
            self._key.seed,
            "due",
            session,
            commitment.instance,
            commitment.step,
        )

        run = dry_run_group(
            self._builder,
            self._pack,
            commitment.intent,
            commitment.steps,
            session,
            instance=commitment.instance,
            seed=seed,
            entities=commitment.entities,
            caps=self._caps,
            date_test=self._date_test(
                commitment.intent,
                commitment.group,
                session,
                continues=commitment.instance,
            ),
        )

        return self._tally(commitment.intent.name, commitment.step, run)

    def _tally(
        self, intent: str, step: int, run: GroupRun | GroupRefusal
    ) -> GroupRun | GroupRefusal:
        """Count the dry run of the step's group, and whether it passed."""

        self._tried[(intent, step)] += 1
        if isinstance(run, GroupRun):
            self._passed[(intent, step)] += 1

        return run

    def step_groups(self) -> dict[tuple[str, int], GroupTally]:
        """Per step group tried, how its dry runs fared, in name order."""

        return {
            group: GroupTally(
                tried=self._tried[group],
                passed=self._passed[group],
                offered=self._offered[group],
                ran=self._ran[group],
            )
            for group in sorted(self._tried)
        }

    def _committed(self) -> "_Committed":
        """The date bounds of the log as committed so far, and a dating."""

        # Read again only once the log has moved on: every dry run of a pick
        # starts at the same log.
        log = self._builder.log
        if self._log_bounds is None or self._log_bounds.log is not log:
            bounds = LogBounds(log, self._pack)
            days = dating(self._num_sessions, bounds.constraints())
            self._log_bounds = _Committed(log, bounds, days)

        return self._log_bounds

    def _date_test(
        self,
        intent: LoadedIntent,
        group: int,
        session: int,
        continues: int | None,
    ) -> DateTest:
        """The date test of a dry run of the intent's group in the session."""

        committed = self._committed()

        def test(run: DryRun, entities: Mapping[str, NodeId]) -> bool:
            """Whether the log with the run, and every tail, can be dated."""

            tried = committed.bounds.after(run.accepted)
            reserved = self._commitments.reservation(
                intent, group, session, entities, continues=continues
            )

            # From the committed log's dating, which meets all but the few
            # bounds the run and the tails add.
            days = dating(
                self._num_sessions,
                [*tried.constraints(), *tried.planned(reserved)],
                near=committed.days,
            )
            return days is not None

        return test


@dataclass(frozen=True)
class _Committed:
    """A committed log's date bounds and a dating that meets them, if any."""

    log: Log
    bounds: LogBounds
    days: list[int] | None


def _first_step(intent: LoadedIntent) -> int:
    """The number of the intent's first step, the one a start is tallied by."""

    return intent.step_groups[0][0]


def _draw_live_caps(key: ScenarioKey, pack: LoadedPack) -> dict[str, int]:
    """Per type with a range, the scenario's cap drawn from it."""

    stream = fork_stream(key.seed, "caps")

    # By name, so the draws don't hang on the order the pack declares types.
    return {
        entity_type: stream.randint(bounds.lo, bounds.hi)
        for entity_type, bounds in sorted(pack.live_caps.items())
    }
