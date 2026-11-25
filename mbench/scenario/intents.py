from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum, auto

from mbench.core.folds.registry import Entry, Liveness, Registry, liveness
from mbench.core.legality.predicate import Refusal
from mbench.core.legality.role_filters import Verdict, judge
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
)
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.spec import (
    LoadedAlt,
    LoadedDisclosureStep,
    LoadedEventStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedOneOf,
    LoadedPack,
    LoadedRole,
    LoadedStep,
)
from mbench.scenario.choosers import Binding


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

# Whether a run whose steps passed can be dated, given the entities its
# roles stand for by its end.
type DateTest = Callable[[DryRun, Mapping[str, NodeId]], bool]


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


def bound_roles(intent: LoadedIntent, binding: Binding) -> dict[str, NodeId]:
    """Per role a binding holds, the entity it binds."""

    return dict(zip(_existing(intent), binding, strict=True))


def bindings(
    intent: LoadedIntent, registry: Registry, pack: LoadedPack
) -> tuple[Binding, ...]:
    """Every way to bind the intent's roles to entities their filters pass."""

    # An `Each` role binds all its matches, so it adds no binding.

    # Bound in declaration order, so an `of` reads the roles before it.
    partial: list[dict[str, NodeId]] = [{}]
    entries = _by_id(registry)

    for name, role in _existing(intent).items():
        partial = [
            {**bound, name: entry.id}
            for bound in partial
            for entry in entries
            if _binds(role, entry, registry, pack, bound)
        ]

    return tuple(tuple(bound.values()) for bound in partial)


def dry_run_group(
    builder: LogBuilder,
    pack: LoadedPack,
    intent: LoadedIntent,
    group: tuple[int, ...],
    session: int,
    instance: int,
    seed: int,
    entities: Mapping[str, NodeId],
    caps: Mapping[str, int],
    date_test: DateTest,
) -> GroupRun | GroupRefusal:
    """The steps of one group tried on copies, or why one was refused."""

    # `entities` holds, per role, the entity the arc bound or created for it
    # so far: a start's binding, or what an earlier step group left.

    # Built per dry run, so a refused or unchosen candidate shifts no draw of
    # any other.
    attempt = _Attempt(
        builder.dry_run(),
        Factory(seed, pack),
        # Per role, the entity it stands for: bound up front, or as its
        # creating step makes it.
        dict(entities),
        # Per `Each` role, its matches by id, judged now on the registry as
        # it is.
        _each_matches(intent, builder.registry, pack, entities),
    )
    trial = _Trial(pack, intent, session, instance, caps, date_test)
    skipped: list[int] = []
    blocked: list[int] = []
    # Whether the run as it stands already passed the date test, as a
    # `one_of`'s drawn alternative did.
    dated = False

    for number in group:
        step = intent.steps[number]

        if isinstance(step, LoadedOneOf):
            drawn = trial.draw(step, number, attempt, seed)
            if not isinstance(drawn, _Drawn):
                return drawn
            # The steps after the draw fill from the group's own stream, so
            # their values hang on no alternative's draws.
            attempt = replace(drawn.attempt, factory=attempt.factory)
            if drawn.skipped:
                skipped.append(number)
            if drawn.blocked:
                blocked.append(number)
            dated = True
            continue

        outcome = trial.run_step(step, number, attempt)
        if outcome is SkipReason.ROLE_UNBOUND:
            skipped.append(number)
        elif outcome is not None:
            return outcome
        dated = False

    # Only once its steps pass, as the dates read what they drew.
    if not dated and not date_test(attempt.run, attempt.roles):
        return StepRefusal.DATE_INFEASIBLE

    return GroupRun(attempt.run, attempt.roles, tuple(skipped), tuple(blocked))


def unbound(
    intent: LoadedIntent,
    step: LoadedIntentStep,
    entities: Mapping[str, NodeId],
) -> bool:
    """Whether the step uses a role with no entity: one never created."""

    # A `one_of`'s alternatives are judged one by one as each is tried.
    if isinstance(step, LoadedOneOf):
        return False

    # An `Each` role binds its matches as the step runs, never up front.
    each = {name for name, role in intent.roles.items() if role.each}

    return any(
        role not in entities and role not in each for role in _uses(step)
    )


def _uses(step: LoadedStep) -> tuple[str, ...]:
    """The roles whose entities the step reads."""

    match step:
        case LoadedDisclosureStep():
            return (step.role,)
        case LoadedEventStep() if step.creates is None:
            assert step.referent is not None
            return (step.referent,)
        case LoadedEventStep():
            return tuple(step.links.values())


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
class _Trial:
    """What every step of one group's dry run is tried with."""

    pack: LoadedPack
    intent: LoadedIntent
    session: int
    instance: int
    caps: Mapping[str, int]
    date_test: DateTest

    def draw(
        self, step: LoadedOneOf, number: int, attempt: _Attempt, seed: int
    ) -> _Drawn | GroupRefusal:
        """One alternative drawn by weight among those whose dry run passes."""

        tried: list[tuple[LoadedAlt, _Attempt, bool]] = []
        refusals: list[GroupRefusal] = []

        for index, alternative in enumerate(step.alternatives):
            # Each on its own copy and stream, so one alternative's dry run
            # shifts nothing in another's, nor in the steps after the draw.
            branch = _Attempt(
                attempt.run.fork(),
                Factory(fork_seed(seed, number, index), self.pack),
                dict(attempt.roles),
                attempt.each,
            )
            outcome = self.run_alternative(alternative, number, branch)
            if not isinstance(outcome, bool):
                refusals.append(outcome)
            elif not self.date_test(branch.run, branch.roles):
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

    def run_alternative(
        self, alternative: LoadedAlt, number: int, attempt: _Attempt
    ) -> bool | GroupRefusal:
        """Whether a step was skipped running the alternative, or a refusal."""

        skipped = False

        for step in alternative.steps:
            outcome = self.run_step(step, number, attempt)
            if outcome is SkipReason.ROLE_UNBOUND:
                skipped = True
            elif outcome is not None:
                return outcome

        return skipped

    def run_step(
        self, step: LoadedStep, number: int, attempt: _Attempt
    ) -> GroupRefusal | SkipReason | None:
        """Run the step in the attempt: None if it passed, else what stopped."""

        if unbound(self.intent, step, attempt.roles):
            return SkipReason.ROLE_UNBOUND

        intent_step = IntentStep(self.intent.name, number, self.instance)
        run = attempt.run

        # One run per entity of an `Each` role, none if it binds nothing.
        for bound in _expanded(self.intent, step, attempt.roles, attempt.each):
            outcome: AcceptedCommand | Refusal | FillRefusal
            match step:
                case LoadedDisclosureStep():
                    # A READ states values already held, so nothing is drawn.
                    outcome = run.decide(
                        _read(step, self.session, bound), intent_step
                    )
                case LoadedEventStep() if _at_cap(
                    step, run, self.pack, self.caps
                ):
                    return StepRefusal.LIVE_CAP
                case LoadedEventStep():
                    outcome = run.fill_and_decide(
                        _command(step, self.session, bound),
                        attempt.factory,
                        intent_step,
                    )
            if not isinstance(outcome, AcceptedCommand):
                return outcome

            if isinstance(step, LoadedEventStep) and step.creates is not None:
                attempt.roles[step.creates] = _new_entity(outcome)

        return None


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


def count_disclosures(run: DryRun) -> int:
    """The disclosures the run's accepted commands would add to a session."""

    return sum(
        isinstance(record, Disclosure)
        for accepted in run.accepted
        for record in accepted.records
    )


def _existing(intent: LoadedIntent) -> dict[str, LoadedRole]:
    """The intent's roles a binding holds, in declaration order."""

    return {name: role for name, role in intent.roles.items() if not role.each}


def _by_id(registry: Registry) -> list[Entry]:
    """The registry's entries by id, the order an `Each` role expands in."""

    return sorted(registry.entries(), key=lambda entry: entry.id)


def _each_matches(
    intent: LoadedIntent,
    registry: Registry,
    pack: LoadedPack,
    bound: Mapping[str, NodeId],
) -> dict[str, tuple[NodeId, ...]]:
    """Per `Each` role, every entity it binds by id, `of` read from `bound`."""

    entries = _by_id(registry)

    return {
        name: tuple(
            entry.id
            for entry in entries
            if _binds(role, entry, registry, pack, bound)
        )
        for name, role in intent.roles.items()
        if role.each
    }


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


def _binds(
    role: LoadedRole,
    entry: Entry,
    registry: Registry,
    pack: LoadedPack,
    bound: Mapping[str, NodeId],
) -> bool:
    """Whether the role may bind the entity, given the roles bound before."""

    if role.entity_type not in (None, entry.type):
        return False
    if role.filter is None:
        return True

    # An undecided verdict rests on a contested value: it doesn't bind.
    verdict = judge(
        pack.role_filters[role.filter], entry, registry, pack, bound
    )
    return verdict is Verdict.PASS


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
