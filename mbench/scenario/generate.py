from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from random import Random

from mbench.config import Band, BenchmarkConfig
from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import LogBuilder
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log, SessionRow
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.values.factory import FillRefusal
from mbench.packs.spec import (
    LoadedIntent,
    LoadedOneOf,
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
    GroupRun,
    StepRefusal,
    bindings,
    bound_roles,
    count_disclosures,
    dry_run_group,
)
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    GenerationReport,
    SchedulingReason,
    SessionReport,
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
    generation = _Generation(key, pack, builder, chooser, caps)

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
        # Per intent instance, its arc's next step group, if it has one.
        self._pending: dict[int, _Commitment] = {}
        self.picks: list[Pick] = []
        # Per (intent, reason), the starts' dry runs refused for it.
        self.refusals: Counter[tuple[str, str]] = Counter()
        self.arc_steps: list[ArcStepReport] = []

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
            self._builder.commit(legal[pick].run)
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

            self._builder.commit(run.run)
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

        if len(intent.step_groups) > 1:
            self._pending[self._started] = _Commitment(
                intent,
                self._started,
                group=1,
                binding=pick.binding,
                entities=run.entities,
                previous=session,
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

        if commitment.group + 1 < len(commitment.intent.step_groups):
            self._pending[instance] = replace(
                commitment,
                group=commitment.group + 1,
                entities=run.entities,
                previous=session,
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

        for intent in self._pack.intents.values():
            if not _startable(intent):
                continue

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

        # Due steps continue an errand already started, so none is left out
        # for having started this session.
        for commitment in list(self._pending.values()):
            if not commitment.due(session):
                continue

            run = self._dry_run_due(commitment, session)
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

        return legal

    def _dry_run(
        self, intent: LoadedIntent, binding: Binding, session: int
    ) -> GroupRun | Refusal | FillRefusal | StepRefusal:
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
            entities=bound_roles(intent, binding),
            caps=self._caps,
        )

    def _dry_run_due(
        self, commitment: _Commitment, session: int
    ) -> GroupRun | Refusal | FillRefusal | StepRefusal:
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

        return dry_run_group(
            self._builder,
            self._pack,
            commitment.intent,
            commitment.steps,
            session,
            instance=commitment.instance,
            seed=seed,
            entities=commitment.entities,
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
    """Whether the loop starts the intent: one with no `one_of` step."""

    # A `one_of` step's draw among its alternatives is not built yet.
    return not any(isinstance(step, LoadedOneOf) for step in intent.steps)
