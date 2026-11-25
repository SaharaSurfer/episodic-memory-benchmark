from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from random import Random

from mbench.config import Band, BenchmarkConfig
from mbench.core.dates import LogBounds, PlannedStep, dating
from mbench.core.log_builder import DryRun, LogBuilder
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log, SessionRow
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.packs.spec import (
    LoadedDisclosureStep,
    LoadedEventStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedPack,
    Then,
    Window,
)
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
    DateTest,
    GroupRefusal,
    GroupRun,
    SkipReason,
    StepRefusal,
    bindings,
    bound_roles,
    count_disclosures,
    dry_run_group,
    unbound,
)
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    GenerationReport,
    GroupTally,
    SchedulingReason,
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
    generation = _Generation(key, pack, builder, chooser, caps, len(calendar))

    sessions = tuple(
        generation.fill(SessionContext(index, tier, tiers.band(tier), said=0))
        for index, tier in calendar
    )
    # Arcs may stay unfinished: a scenario is not a completed story.
    generation.end()

    report = GenerationReport(
        key=key,
        sessions=sessions,
        live_caps=caps,
        refusals=generation.refusals,
        arc_steps=tuple(generation.arc_steps),
        skipped_steps=tuple(generation.skipped_steps),
        blocked_one_ofs=generation.blocked_one_ofs,
        step_groups=generation.step_groups(),
    )

    return builder.log, ChooserLog(tuple(generation.picks)), report


@dataclass(frozen=True)
class _Commitment:
    """An arc's next step group, waiting for its window: plan state only."""

    # Held beside the registry, never in it or in the log.

    intent: LoadedIntent
    instance: int
    # The group's place among the intent's step groups.
    group: int
    # The binding the arc started with, shown on its candidates.
    binding: Binding
    # Per role, the entity the arc bound or created for it so far.
    entities: Mapping[str, NodeId]
    # The session the previous step group ran in.
    previous: int

    def __post_init__(self) -> None:
        """Hold the entities read-only."""

        freeze_fields(self)

    @property
    def steps(self) -> tuple[int, ...]:
        """The step numbers of the group."""

        return self.intent.step_groups[self.group]

    @property
    def step(self) -> int:
        """The group's windowed step, the one the arc waits for."""

        return self.steps[0]

    @property
    def window(self) -> Window:
        """The windowed step's window."""

        window = self.intent.steps[self.step].window
        # A group after the first starts at a windowed step.
        assert window is not None
        return window

    def due(self, session: int) -> bool:
        """Whether the session is inside the step's window."""

        return (
            self.previous + self.window.min_sessions
            <= session
            <= self.previous + self.window.max_sessions
        )

    def gap(self, session: int) -> int:
        """Sessions from the previous step group's to this one."""

        return session - self.previous

    def last_session(self, session: int) -> bool:
        """Whether the session is the window's last."""

        return session == self.previous + self.window.max_sessions

    def forced(self, session: int) -> bool:
        """Whether the step is an obligation whose window ends now."""

        return self.window.then is Then.FORCE and self.last_session(session)

    @property
    def unbound(self) -> bool:
        """Whether every step of the group uses a role the arc never made."""

        return all(
            unbound(self.intent, self.intent.steps[number], self.entities)
            for number in self.steps
        )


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
    ) -> None:
        """Start with no intent started, no pick and no refusal."""

        self._key = key
        self._pack = pack
        self._builder = builder
        self._chooser = chooser
        self._caps = caps
        self._num_sessions = num_sessions
        self._chooser_stream: Random = fork_stream(key.seed, "chooser")
        self._started = 0
        self._log_bounds: _Committed | None = None
        # Per intent instance, its arc's next step group, if it has one.
        self._pending: dict[int, _Commitment] = {}
        self.picks: list[Pick] = []
        # Per (intent, reason), the starts' dry runs refused for it.
        self.refusals: Counter[tuple[str, str]] = Counter()
        self.arc_steps: list[ArcStepReport] = []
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
            # A start's group is its intent's first; a due step names its own.
            step = (
                _first_step(self._pack.intents[pick.intent])
                if pick.step is None
                else pick.step
            )
            self._commit(pick.intent, step, pick.instance, legal[pick])
            if pick.instance is None:
                self._start(pick, legal[pick], ctx.index)
                started.add((pick.intent, pick.binding))
            else:
                self._advance(pick.instance, legal[pick], ctx.index)
            self.picks.append(Pick(ctx.index, len(legal), pick))
            said += pick.disclosures

        self._expire(ctx.index)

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

        # By intent instance, then step, so the order hangs on no pick.
        forced = sorted(
            (c for c in self._pending.values() if c.forced(session)),
            key=lambda c: (c.instance, c.step),
        )

        for commitment in forced:
            run = self._dry_run_due(commitment, session)
            if not isinstance(run, GroupRun):
                # Refused, it can never run: the arc ends here.
                self._drop(commitment, str(run), commitment.gap(session))
                continue

            self._commit(
                commitment.intent.name,
                commitment.step,
                commitment.instance,
                run,
            )
            self._advance(commitment.instance, run, session, ArcOutcome.FORCED)
            said += count_disclosures(run.run)

        return said

    def end(self) -> None:
        """Drop every step still pending once the last session is filled."""

        for commitment in list(self._pending.values()):
            self._drop(commitment, SchedulingReason.SCENARIO_ENDED, gap=None)

    def _start(self, pick: Candidate, run: GroupRun, session: int) -> None:
        """Number the started intent, and commit its arc's next step."""

        self._started += 1
        intent = self._pack.intents[pick.intent]

        self._pend(
            _Commitment(
                intent,
                self._started,
                group=1,
                binding=pick.binding,
                entities=run.entities,
                previous=session,
            )
        )

    def _advance(
        self,
        instance: int,
        run: GroupRun,
        session: int,
        outcome: ArcOutcome = ArcOutcome.CHOSEN,
    ) -> None:
        """Report the due step run, and commit its arc's next, if any."""

        commitment = self._pending.pop(instance)
        self._report(commitment, outcome, commitment.gap(session))

        self._pend(
            replace(
                commitment,
                group=commitment.group + 1,
                entities=run.entities,
                previous=session,
            )
        )

    def _pend(self, commitment: _Commitment) -> None:
        """Hold the arc's next step group pending, if it has one to run."""

        groups = len(commitment.intent.step_groups)

        # A group that can only be skipped is settled now, and the window
        # of the one after it runs from the session the arc last ran in.
        while commitment.group < groups and commitment.unbound:
            for number in commitment.steps:
                self._skip(commitment.intent.name, commitment.instance, number)
            self._report(
                commitment,
                ArcOutcome.SKIPPED,
                gap=None,
                reason=SkipReason.ROLE_UNBOUND,
            )
            commitment = replace(commitment, group=commitment.group + 1)

        if commitment.group < groups:
            self._pending[commitment.instance] = commitment

    def _commit(
        self, intent: str, step: int, instance: int | None, run: GroupRun
    ) -> None:
        """Add the run of the step's group to the log, and to the report."""

        self._builder.commit(run.run)
        self._ran[(intent, step)] += 1

        # A start's instance is numbered only once it is committed.
        number = self._started + 1 if instance is None else instance
        for skipped in run.skipped:
            self._skip(intent, number, skipped)
        for step in run.blocked:
            self.blocked_one_ofs[(intent, step)] += 1

    def _skip(self, intent: str, instance: int, step: int) -> None:
        """Report a step of an arc skipped for a role it never bound."""

        self.skipped_steps.append(
            SkippedStep(intent, instance, step, SkipReason.ROLE_UNBOUND)
        )

    def _expire(self, session: int) -> None:
        """Drop each step whose window ends with the session, still unpicked."""

        # Only options are left: each obligation that ends now already ran
        # or was dropped at the session's start.
        for commitment in list(self._pending.values()):
            if commitment.last_session(session):
                self._drop(
                    commitment,
                    SchedulingReason.WINDOW_MISSED,
                    gap=commitment.gap(session),
                )

    def _drop(
        self, commitment: _Commitment, reason: str, gap: int | None
    ) -> None:
        """End the arc at its pending step, reporting why."""

        del self._pending[commitment.instance]
        self._report(commitment, ArcOutcome.DROPPED, gap, reason)

    def _report(
        self,
        commitment: _Commitment,
        outcome: ArcOutcome,
        gap: int | None,
        reason: str | None = None,
    ) -> None:
        """Add the arc step's outcome to the report."""

        self.arc_steps.append(
            ArcStepReport(
                commitment.intent.name,
                commitment.instance,
                commitment.step,
                outcome,
                gap,
                reason,
            )
        )

    def _legal_list(
        self,
        session: int,
        band: Band,
        said: int,
        started: set[tuple[str, Binding]],
    ) -> dict[Candidate, GroupRun]:
        """Each candidate whose dry run passes and fits, with its dry run."""

        legal: dict[Candidate, GroupRun] = {}
        # The same for every start: none continues a pending arc.
        reserved = self._reserved()

        for intent in self._pack.intents.values():
            # Every binding of its roles; one with none has the empty one.
            for binding in bindings(intent, self._builder.registry, self._pack):
                if (intent.name, binding) in started:
                    continue

                run = self._dry_run(intent, binding, session, reserved)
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
        for commitment in list(self._pending.values()):
            if not commitment.due(session):
                continue

            run = self._dry_run_due(commitment, session)
            # One kept out by its dates alone may fit a later session.
            if run is StepRefusal.DATE_INFEASIBLE:
                continue
            if not isinstance(run, GroupRun):
                # Refused by legality, the factory or the live cap, so it
                # never runs: the arc ends here.
                self._drop(commitment, str(run), commitment.gap(session))
                continue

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
        self,
        intent: LoadedIntent,
        binding: Binding,
        session: int,
        reserved: list[PlannedStep],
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
            instance=self._started + 1,
            seed=seed,
            entities=bound_roles(intent, binding),
            caps=self._caps,
            date_test=self._date_test(intent, 0, session, reserved),
        )

        return self._tally(intent.name, _first_step(intent), run)

    def _dry_run_due(
        self, commitment: _Commitment, session: int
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
                self._reserved(continues=commitment.instance),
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

    def _reserved(self, continues: int | None = None) -> list[PlannedStep]:
        """Every pending arc's forced tail, but the arc a run continues."""

        # The arc the run continues leaves a new tail, which the date test
        # reads from the run.
        return [
            planned
            for commitment in self._pending.values()
            if commitment.instance != continues
            for planned in _forced_tail(
                commitment.intent,
                commitment.group,
                commitment.previous,
                commitment.entities,
                self._num_sessions,
            )
        ]

    def _date_test(
        self,
        intent: LoadedIntent,
        group: int,
        session: int,
        reserved: list[PlannedStep],
    ) -> DateTest:
        """The date test of a dry run of the intent's group in the session."""

        committed = self._committed()

        def test(run: DryRun, entities: Mapping[str, NodeId]) -> bool:
            """Whether the log with the run, and every tail, can be dated."""

            tried = committed.bounds.after(run.accepted)
            own = _forced_tail(
                intent, group + 1, session, entities, self._num_sessions
            )

            # From the committed log's dating, which meets all but the few
            # bounds the run and the tails add.
            days = dating(
                self._num_sessions,
                [*tried.constraints(), *tried.planned([*reserved, *own])],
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


def _forced_tail(
    intent: LoadedIntent,
    group: int,
    previous: int,
    entities: Mapping[str, NodeId],
    num_sessions: int,
) -> Iterator[PlannedStep]:
    """The arc's `FORCE` steps from the group on, each where it is forced."""

    # Each lands at its window's last session, counted from the one before,
    # up to the first `DROP` step, which may never run.
    for steps in intent.step_groups[group:]:
        step = intent.steps[steps[0]]
        window = step.window
        # A group after the first starts at a windowed step.
        assert window is not None
        if window.then is not Then.FORCE:
            return

        session = previous + window.max_sessions
        # The scenario ends first, so it and the steps after it never run.
        if session > num_sessions:
            return

        if step.eta is not None:
            yield PlannedStep(
                step.eta, previous, session, _referent(step, entities)
            )
        previous = session


def _referent(
    step: LoadedIntentStep, entities: Mapping[str, NodeId]
) -> NodeId | None:
    """The entity the step acts on, if the arc holds one for its role."""

    match step:
        case LoadedDisclosureStep():
            return entities.get(step.role)
        case LoadedEventStep() if step.referent is not None:
            return entities.get(step.referent)
        case _:
            return None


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
