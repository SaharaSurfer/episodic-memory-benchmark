from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from mbench.core.dates import PlannedStep
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.packs.spec import (
    LoadedIntent,
    LoadedIntentStep,
    LoadedOneOf,
    Then,
    Window,
    counts_from,
)
from mbench.scenario.bindings import Binding, unbound
from mbench.scenario.dry_runs import GroupRun
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    DropReason,
    GroupRefusal,
    SchedulingReason,
    SkippedStep,
    SkipReason,
    StepRefusal,
)


@dataclass(frozen=True)
class Commitment:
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
    # The session each step group before ran in, in their order.
    ran_in: tuple[int, ...]

    def __post_init__(self) -> None:
        """Hold the entities read-only."""

        freeze_fields(self)

    @property
    def previous(self) -> int:
        """The session the group's window and ETA count from."""

        return counts_from(self.ran_in)

    @property
    def steps(self) -> tuple[int, ...]:
        """The step numbers of the group."""

        return self.intent.step_groups[self.group]

    @property
    def step(self) -> int:
        """The group's windowed step, the one the arc waits for."""

        return self.intent.first_step(self.group)


class Commitments:
    """Every arc's pending next step group, from its start to its end."""

    def __init__(self, num_sessions: int) -> None:
        """Start with no intent started and nothing pending."""

        self._num_sessions = num_sessions
        self._started = 0
        # Per intent instance, its arc's next step group, if it has one.
        self._pending: dict[int, Commitment] = {}
        # Per intent instance whose step's latest dry run was refused for
        # its dates and nothing else, the session it was refused in.
        self._held_by_dates: dict[int, int] = {}
        self._arc_steps: list[ArcStepReport] = []
        self._skipped_steps: list[SkippedStep] = []

    @property
    def next_instance(self) -> int:
        """The intent instance the next start is numbered."""

        return self._started + 1

    @property
    def arc_steps(self) -> tuple[ArcStepReport, ...]:
        """Every arc step chosen, forced, dropped or skipped, as settled."""

        return tuple(self._arc_steps)

    @property
    def skipped_steps(self) -> tuple[SkippedStep, ...]:
        """Every step skipped for a role never bound, by instance, then step."""

        return tuple(
            sorted(
                self._skipped_steps,
                key=lambda skipped: (skipped.instance, skipped.step),
            )
        )

    def forced(self, session: int) -> list[Commitment]:
        """Each `FORCE` step whose window ends with the session."""

        # By intent instance, then step, so the order hangs on no pick.
        return sorted(
            (c for c in self._pending.values() if _forced(c, session)),
            key=lambda c: (c.instance, c.step),
        )

    def due(self, session: int) -> list[Commitment]:
        """Each step whose window holds the session."""

        return [c for c in self._pending.values() if _due(c, session)]

    def start(
        self,
        intent: LoadedIntent,
        binding: Binding,
        run: GroupRun,
        session: int,
    ) -> int:
        """Number the started intent, and pend its arc's next step group."""

        self._started += 1
        self._skip_steps(intent, self._started, run.skipped)

        self._pend(
            Commitment(
                intent,
                self._started,
                group=1,
                binding=binding,
                entities=run.entities,
                ran_in=(session,),
            )
        )

        return self._started

    def advance(
        self,
        instance: int,
        run: GroupRun,
        session: int,
        forced: bool = False,
    ) -> None:
        """Report the arc's step run, and pend its next group, if any."""

        commitment = self._pending.pop(instance)
        self._held_by_dates.pop(instance, None)
        outcome = ArcOutcome.FORCED if forced else ArcOutcome.CHOSEN
        self._report(commitment, outcome, _gap(commitment, session))
        self._skip_steps(commitment.intent, instance, run.skipped)

        self._pend(
            replace(
                commitment,
                group=commitment.group + 1,
                entities=run.entities,
                ran_in=(*commitment.ran_in, session),
            )
        )

    def refused(
        self, instance: int, reason: GroupRefusal, session: int
    ) -> None:
        """End the arc whose step a dry run refused, unless it may fit later."""

        commitment = self._pending[instance]

        # One kept out by its dates alone may fit a later session of its
        # window; at the last session of a `FORCE` step's, none is left.
        if reason is StepRefusal.DATE_INFEASIBLE and not _forced(
            commitment, session
        ):
            self._held_by_dates[instance] = session
            return

        self._drop(commitment, reason, _gap(commitment, session))

    def passed(self, instance: int) -> None:
        """Note that the arc's step passed a dry run, so no refusal holds it."""

        self._held_by_dates.pop(instance, None)

    def end_session(self, session: int) -> None:
        """Drop each step whose window ends with the session, never run."""

        # Only options are left: each obligation that ends now already ran
        # or was dropped at the session's start.
        for commitment in list(self._pending.values()):
            if not _last_session(commitment, session):
                continue

            # Kept out by its dates to the end, it was never the chooser's
            # to pick.
            reason: DropReason = SchedulingReason.WINDOW_MISSED
            if self._held_by_dates.get(commitment.instance) == session:
                reason = StepRefusal.DATE_INFEASIBLE
            self._drop(commitment, reason, _gap(commitment, session))

    def end_scenario(self) -> None:
        """Drop every step still pending once the last session is filled."""

        for commitment in list(self._pending.values()):
            self._drop(commitment, SchedulingReason.SCENARIO_ENDED, gap=None)

    def reservation(
        self,
        intent: LoadedIntent,
        group: int,
        session: int,
        entities: Mapping[str, NodeId],
        continues: int | None,
    ) -> list[PlannedStep]:
        """Every forced tail a run of the intent's group would leave pending."""

        # The arc the run continues leaves the tail from the run on, with the
        # entities the run binds, in place of the one it had.
        held = [
            planned
            for commitment in self._pending.values()
            if commitment.instance != continues
            for planned in self._placed_tail(
                commitment.intent,
                commitment.group,
                commitment.ran_in,
                commitment.entities,
            )
        ]
        own = self._placed_tail(intent, group + 1, (session,), entities)

        return [*held, *own]

    def _placed_tail(
        self,
        intent: LoadedIntent,
        group: int,
        ran_in: tuple[int, ...],
        entities: Mapping[str, NodeId],
    ) -> Iterator[PlannedStep]:
        """The arc's forced tail from the group on, each where it is forced."""

        # `ran_in` holds the session each group before the tail ran in. Each
        # lands where its window places a forced step, counted from the one
        # before.
        for number in intent.forced_tail(group):
            step = intent.steps[intent.first_step(number)]
            previous = counts_from(ran_in)
            session = _window(step).placed(previous)
            # The scenario ends first, so it and the steps after it never run.
            if session > self._num_sessions:
                return

            if step.eta is not None:
                # A `one_of`'s alternatives may act on different roles.
                role = None if isinstance(step, LoadedOneOf) else step.acts_on
                referent = None if role is None else entities.get(role)
                yield PlannedStep(step.eta, previous, session, referent)
            ran_in = (*ran_in, session)

    def _pend(self, commitment: Commitment) -> None:
        """Hold the arc's next step group pending, if it has one to run."""

        groups = len(commitment.intent.step_groups)

        # A group that can only be skipped is settled now, and the window
        # of the one after it runs from the session the arc last ran in.
        while commitment.group < groups and _unbound(commitment):
            self._skip_steps(
                commitment.intent, commitment.instance, commitment.steps
            )
            self._report(
                commitment,
                ArcOutcome.SKIPPED,
                gap=None,
                reason=SkipReason.ROLE_UNBOUND,
            )
            commitment = replace(commitment, group=commitment.group + 1)

        if commitment.group < groups:
            self._pending[commitment.instance] = commitment

    def _skip_steps(
        self, intent: LoadedIntent, instance: int, steps: Iterable[int]
    ) -> None:
        """Record the arc's steps as skipped for a role it never bound."""

        self._skipped_steps.extend(
            SkippedStep(intent.name, instance, number, SkipReason.ROLE_UNBOUND)
            for number in steps
        )

    def _drop(
        self, commitment: Commitment, reason: DropReason, gap: int | None
    ) -> None:
        """End the arc at its pending step, reporting why."""

        del self._pending[commitment.instance]
        self._held_by_dates.pop(commitment.instance, None)
        self._report(commitment, ArcOutcome.DROPPED, gap, reason)

    def _report(
        self,
        commitment: Commitment,
        outcome: ArcOutcome,
        gap: int | None,
        reason: DropReason | None = None,
    ) -> None:
        """Add the arc step's outcome to the report."""

        self._arc_steps.append(
            ArcStepReport(
                commitment.intent.name,
                commitment.instance,
                commitment.step,
                outcome,
                gap,
                reason,
            )
        )


def _window(step: LoadedIntentStep) -> Window:
    """The windowed step's window."""

    window = step.window
    # A group after the first starts at a windowed step.
    assert window is not None
    return window


def _due(commitment: Commitment, session: int) -> bool:
    """Whether the session is inside the step's window."""

    window = _window(commitment.intent.steps[commitment.step])

    return (
        window.first_session(commitment.previous)
        <= session
        <= window.last_session(commitment.previous)
    )


def _gap(commitment: Commitment, session: int) -> int:
    """Sessions from the previous step group's to this one."""

    return session - commitment.previous


def _last_session(commitment: Commitment, session: int) -> bool:
    """Whether the session is the window's last."""

    window = _window(commitment.intent.steps[commitment.step])

    return session == window.last_session(commitment.previous)


def _forced(commitment: Commitment, session: int) -> bool:
    """Whether the step is an obligation whose window ends now."""

    window = _window(commitment.intent.steps[commitment.step])

    return window.then is Then.FORCE and _last_session(commitment, session)


def _unbound(commitment: Commitment) -> bool:
    """Whether every step of the group uses a role the arc never made."""

    intent = commitment.intent

    return all(
        unbound(intent, intent.steps[number], commitment.entities)
        for number in commitment.steps
    )
