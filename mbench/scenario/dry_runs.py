from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from mbench.core.dates import LogBounds, dating
from mbench.core.folds.registry import Liveness, liveness
from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import DryRun, LogBuilder
from mbench.core.records.commands import (
    InitCommand,
    MutateCommand,
    ReadCommand,
)
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
)
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.spec import (
    LoadedAlt,
    LoadedDisclosureStep,
    LoadedEventStep,
    LoadedIntent,
    LoadedOneOf,
    LoadedPack,
    LoadedStep,
)
from mbench.scenario.choosers import Binding
from mbench.scenario.intents import each_matches, existing_roles, unbound
from mbench.scenario.key import ScenarioKey

# Imported for types alone: the commitments read this module's refusals.
if TYPE_CHECKING:
    from mbench.scenario.commitments import Commitment, Commitments


class StepRefusal(StrEnum):
    """Why generation refused a step legality would not judge, a stable code."""

    # Its type already holds as many live entities as the scenario allows.
    LIVE_CAP = auto()
    # The session dates could not meet the constraints with it in the log.
    DATE_INFEASIBLE = auto()


class SkipReason(StrEnum):
    """Why a step was skipped rather than run or refused, a stable code."""

    # It uses a role created only in an alternative that wasn't drawn.
    ROLE_UNBOUND = auto()


type GroupRefusal = Refusal | FillRefusal | StepRefusal


@dataclass(frozen=True)
class GroupRun:
    """A step group's passing dry run, and the entities its roles stand for."""

    run: DryRun
    # Per role, the entity bound to it or created for it by the group's end.
    entities: Mapping[str, NodeId]
    # The group's steps skipped `role_unbound`, by number; a `one_of` is
    # here when a step of its drawn alternative was.
    skipped: tuple[int, ...] = ()
    # The group's `one_of` steps, by number, whose draw left out an
    # alternative its dry run refused.
    blocked: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Hold the entities read-only."""

        freeze_fields(self)

    @property
    def disclosures(self) -> int:
        """The disclosures the run would add to a session."""

        return sum(
            isinstance(record, Disclosure)
            for accepted in self.run.accepted
            for record in accepted.records
        )


class DryRuns:
    """Each candidate tried on the log so far: a run, or why it is refused."""

    def __init__(
        self,
        key: ScenarioKey,
        pack: LoadedPack,
        builder: LogBuilder,
        caps: Mapping[str, int],
        commitments: "Commitments",
        num_sessions: int,
    ) -> None:
        """Start with no dry run tried."""

        # The commitments are read for instances and reserved tails, never
        # told anything: what a refusal does to an arc is the caller's call.
        self._key = key
        self._pack = pack
        self._builder = builder
        self._caps = caps
        self._commitments = commitments
        self._num_sessions = num_sessions
        self._log_bounds: _Committed | None = None
        self._tried: Counter[tuple[str, int]] = Counter()
        self._passed: Counter[tuple[str, int]] = Counter()
        self._refusals: Counter[tuple[str, str]] = Counter()

    @property
    def tried(self) -> Mapping[tuple[str, int], int]:
        """Per step group, by its first step, the dry runs tried."""

        return self._tried

    @property
    def passed(self) -> Mapping[tuple[str, int], int]:
        """Per step group, by its first step, the dry runs that passed."""

        return self._passed

    @property
    def refusals(self) -> Mapping[tuple[str, str], int]:
        """Per (intent, reason), the starts' dry runs refused for it."""

        return self._refusals

    def start(
        self, intent: LoadedIntent, binding: Binding, session: int
    ) -> GroupRun | GroupRefusal:
        """The intent's first step group tried for the binding, or a refusal."""

        # Its own stream, so the same candidate draws the same values each
        # time it is offered in the session, whatever else was tried.
        seed = fork_seed(
            self._key.seed, "start", session, intent.name, *binding
        )
        trial = _Trial(
            intent,
            group=0,
            session=session,
            instance=self._commitments.next_instance,
            continues=None,
        )

        run = self._run_group(trial, seed, _bound_roles(intent, binding))

        self._tally(intent.name, first_step(intent), run)
        if not isinstance(run, GroupRun):
            self._refusals[(intent.name, str(run))] += 1
        return run

    def due(
        self, commitment: "Commitment", session: int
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
        trial = _Trial(
            commitment.intent,
            group=commitment.group,
            session=session,
            instance=commitment.instance,
            continues=commitment.instance,
        )

        run = self._run_group(trial, seed, commitment.entities)

        self._tally(commitment.intent.name, commitment.step, run)
        return run

    def _tally(
        self, intent: str, step: int, run: GroupRun | GroupRefusal
    ) -> None:
        """Count the dry run of the step's group, and whether it passed."""

        self._tried[(intent, step)] += 1
        if isinstance(run, GroupRun):
            self._passed[(intent, step)] += 1

    def _run_group(
        self, trial: "_Trial", seed: int, entities: Mapping[str, NodeId]
    ) -> GroupRun | GroupRefusal:
        """The steps of the trial's group tried on copies, or a refusal."""

        # `entities` holds, per role, the entity the arc bound or created for
        # it so far: a start's binding, or what an earlier step group left.

        # Built per dry run, so a refused or unchosen candidate shifts no
        # draw of any other.
        attempt = _Attempt(
            self._builder.dry_run(),
            Factory(seed, self._pack),
            # Per role, the entity it stands for: bound up front, or as its
            # creating step makes it.
            dict(entities),
            # Per `Each` role, its matches by id, judged now on the registry
            # as it is.
            each_matches(
                trial.intent, self._builder.registry, self._pack, entities
            ),
        )
        skipped: list[int] = []
        blocked: list[int] = []
        # Whether the run as it stands already passed the date test, as a
        # `one_of`'s drawn alternative did.
        dated = False

        for number in trial.intent.step_groups[trial.group]:
            step = trial.intent.steps[number]

            if isinstance(step, LoadedOneOf):
                drawn = self._draw(trial, step, number, attempt, seed)
                if not isinstance(drawn, _Drawn):
                    return drawn
                # The steps after the draw fill from the group's own stream,
                # so their values hang on no alternative's draws.
                attempt = replace(drawn.attempt, factory=attempt.factory)
                if drawn.skipped:
                    skipped.append(number)
                if drawn.blocked:
                    blocked.append(number)
                dated = True
                continue

            outcome = self._run_step(trial, step, number, attempt)
            if outcome is SkipReason.ROLE_UNBOUND:
                skipped.append(number)
            elif outcome is not None:
                return outcome
            dated = False

        # Only once its steps pass, as the dates read what they drew.
        if not dated and not self._dates_fit(trial, attempt):
            return StepRefusal.DATE_INFEASIBLE

        return GroupRun(
            attempt.run, attempt.roles, tuple(skipped), tuple(blocked)
        )

    def _draw(
        self,
        trial: "_Trial",
        step: LoadedOneOf,
        number: int,
        attempt: "_Attempt",
        seed: int,
    ) -> "_Drawn | GroupRefusal":
        """One alternative drawn by weight among those whose dry run passes."""

        tried: list[tuple[LoadedAlt, _Attempt, bool]] = []
        refusals: list[GroupRefusal] = []

        for index, alternative in enumerate(step.alternatives):
            # Each on its own copy and stream, so one alternative's dry run
            # shifts nothing in another's, nor in the steps after the draw.
            branch = _Attempt(
                attempt.run.fork(),
                Factory(fork_seed(seed, number, index), self._pack),
                dict(attempt.roles),
                attempt.each,
            )
            outcome = self._run_alternative(trial, alternative, number, branch)
            if not isinstance(outcome, bool):
                refusals.append(outcome)
            elif not self._dates_fit(trial, branch):
                refusals.append(StepRefusal.DATE_INFEASIBLE)
            else:
                tried.append((alternative, branch, outcome))

        # With none passing, one refused by its dates alone may pass in a
        # later session, so it stands for all; else the first refusal does.
        if not tried:
            if StepRefusal.DATE_INFEASIBLE in refusals:
                return StepRefusal.DATE_INFEASIBLE
            return refusals[0]

        stream = fork_stream(seed, "one_of", number)
        _, drawn, skipped = stream.choices(
            tried, weights=[alternative.weight for alternative, _, _ in tried]
        )[0]

        return _Drawn(drawn, skipped, blocked=bool(refusals))

    def _run_alternative(
        self,
        trial: "_Trial",
        alternative: LoadedAlt,
        number: int,
        attempt: "_Attempt",
    ) -> bool | GroupRefusal:
        """Whether a step was skipped running the alternative, or a refusal."""

        skipped = False

        for step in alternative.steps:
            outcome = self._run_step(trial, step, number, attempt)
            if outcome is SkipReason.ROLE_UNBOUND:
                skipped = True
            elif outcome is not None:
                return outcome

        return skipped

    def _run_step(
        self,
        trial: "_Trial",
        step: LoadedStep,
        number: int,
        attempt: "_Attempt",
    ) -> GroupRefusal | SkipReason | None:
        """Run the step in the attempt: None if it passed, else what stopped."""

        if unbound(trial.intent, step, attempt.roles):
            return SkipReason.ROLE_UNBOUND

        intent_step = IntentStep(trial.intent.name, number, trial.instance)
        run = attempt.run

        # One run per entity of an `Each` role, none if it binds nothing.
        for bound in _expanded(trial.intent, step, attempt.roles, attempt.each):
            outcome: AcceptedCommand | Refusal | FillRefusal
            match step:
                case LoadedDisclosureStep():
                    # A READ states values already held, so nothing is drawn.
                    outcome = run.decide(
                        _read(step, trial.session, bound), intent_step
                    )
                case LoadedEventStep() if _at_cap(
                    step, run, self._pack, self._caps
                ):
                    return StepRefusal.LIVE_CAP
                case LoadedEventStep():
                    outcome = run.fill_and_decide(
                        _command(step, trial.session, bound),
                        attempt.factory,
                        intent_step,
                    )
            if not isinstance(outcome, AcceptedCommand):
                return outcome

            if isinstance(step, LoadedEventStep) and step.creates is not None:
                attempt.roles[step.creates] = _new_entity(outcome)

        return None

    def _dates_fit(self, trial: "_Trial", attempt: "_Attempt") -> bool:
        """Whether the log with the run, and every forced tail, can be dated."""

        committed = self._committed()
        tried = committed.bounds.after(attempt.run.accepted)
        reserved = self._commitments.reservation(
            trial.intent,
            trial.group,
            trial.session,
            attempt.roles,
            continues=trial.continues,
        )

        # From the committed log's dating, which meets all but the few
        # bounds the run and the tails add.
        days = dating(
            self._num_sessions,
            [*tried.constraints(), *tried.planned(reserved)],
            near=committed.days,
        )
        return days is not None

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


@dataclass(frozen=True)
class _Trial:
    """The step group one dry run tries, and the arc it is part of."""

    intent: LoadedIntent
    # The group's place among the intent's step groups.
    group: int
    session: int
    instance: int
    # The intent instance whose arc the run continues; None for a start.
    continues: int | None


@dataclass
class _Attempt:
    """A group's dry run in progress: its run, factory and roles so far."""

    run: DryRun
    factory: Factory
    # Per role, the entity bound to it or created for it so far.
    roles: dict[str, NodeId]
    # Per `Each` role, the entities it binds by id.
    each: Mapping[str, tuple[NodeId, ...]]


@dataclass(frozen=True)
class _Drawn:
    """A `one_of`'s drawn alternative, run, and what its draw met."""

    attempt: _Attempt
    # Whether a step of the drawn alternative was skipped `role_unbound`.
    skipped: bool
    # Whether the draw left out an alternative its dry run refused.
    blocked: bool


@dataclass(frozen=True)
class _Committed:
    """A committed log's date bounds and a dating that meets them, if any."""

    log: Log
    bounds: LogBounds
    days: list[int] | None


def first_step(intent: LoadedIntent) -> int:
    """The number of the intent's first step, the one a start is tallied by."""

    return intent.step_groups[0][0]


def _bound_roles(intent: LoadedIntent, binding: Binding) -> dict[str, NodeId]:
    """Per role a binding holds, the entity it binds."""

    return dict(zip(existing_roles(intent), binding, strict=True))


def _at_cap(
    step: LoadedEventStep,
    run: DryRun,
    pack: LoadedPack,
    caps: Mapping[str, int],
) -> bool:
    """Whether the step creates an entity of a type already at its cap."""

    if step.creates is None:
        return False

    entity_type = pack.action_types[step.action_type].referent_type
    cap = caps.get(entity_type)
    if cap is None:
        return False

    # Judged on the run's registry, so an INIT earlier in the group counts.
    # A contested status might be live, so only a terminal one frees room.
    held = sum(
        entry.type == entity_type
        and liveness(entry, pack) is not Liveness.TERMINAL
        for entry in run.registry.entries()
    )
    return held >= cap


def _expanded(
    intent: LoadedIntent,
    step: LoadedStep,
    entities: Mapping[str, NodeId],
    each: Mapping[str, tuple[NodeId, ...]],
) -> list[dict[str, NodeId]]:
    """The entities each run of the step reads: one run per `Each` match."""

    acted_on = _acted_on(intent, step)
    if acted_on is None or acted_on not in each:
        return [dict(entities)]

    return [{**entities, acted_on: entity} for entity in each[acted_on]]


def _acted_on(intent: LoadedIntent, step: LoadedStep) -> str | None:
    """The existing role the step acts on; None for an INIT."""

    match step:
        case LoadedDisclosureStep():
            return step.role
        case LoadedEventStep() if step.creates is None:
            return step.referent
        case LoadedEventStep():
            # The pack checks let an INIT link to an `Each` role only by
            # opting out, and no intent does yet.
            linked = [intent.roles.get(role) for role in step.links.values()]
            if any(role is not None and role.each for role in linked):
                raise NotImplementedError(
                    f"an INIT of {intent.name} linking to an Each role"
                )
            return None


def _read(
    step: LoadedDisclosureStep, session: int, entities: dict[str, NodeId]
) -> ReadCommand:
    """The READ of the role's entity, by the step's source and initiator."""

    return ReadCommand(
        session,
        step.initiator,
        step.source,
        entity=entities[step.role],
    )


def _command(
    step: LoadedEventStep, session: int, entities: dict[str, NodeId]
) -> InitCommand | MutateCommand:
    """The step's command, its values left for the factory to fill."""

    if step.creates is not None:
        return InitCommand(
            session,
            step.initiator,
            step.action_type,
            writes={},
            source=step.source,
            links={link: entities[role] for link, role in step.links.items()},
            filters=step.filters,
        )

    # The step fit check gives every step that creates nothing a referent.
    assert step.referent is not None

    return MutateCommand(
        session,
        step.initiator,
        step.action_type,
        referent=entities[step.referent],
        source=step.source,
    )


def _new_entity(accepted: AcceptedCommand) -> NodeId:
    """The id of the entity an accepted INIT made."""

    return next(
        record.new_id
        for record in accepted.records
        if isinstance(record, InitEvent)
    )
