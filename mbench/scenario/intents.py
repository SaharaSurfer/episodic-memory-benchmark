from collections.abc import Mapping
from dataclasses import dataclass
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
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.spec import (
    LoadedDisclosureStep,
    LoadedEventStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedPack,
    LoadedRole,
)
from mbench.scenario.choosers import Binding


class StepRefusal(StrEnum):
    """Why generation refused a step legality would not judge, a stable code."""

    # Its type already holds as many live entities as the scenario allows.
    LIVE_CAP = auto()


@dataclass(frozen=True)
class GroupRun:
    """A step group's passing dry run, and the entities its roles stand for."""

    run: DryRun
    # Per role, the entity bound to it or created for it by the group's end.
    entities: Mapping[str, NodeId]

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
) -> GroupRun | Refusal | FillRefusal | StepRefusal:
    """The steps of one group tried on copies, or why one was refused."""

    # `entities` holds, per role, the entity the arc bound or created for it
    # so far: a start's binding, or what an earlier step group left.

    run = builder.dry_run()
    # Built per dry run, so a refused or unchosen candidate shifts no draw of
    # any other.
    factory = Factory(seed, pack)
    # Per role, the entity it stands for: bound up front, or as its
    # creating step makes it.
    roles = dict(entities)
    # Per `Each` role, its matches by id, judged now on the registry as it is.
    each = _each_matches(intent, builder.registry, pack, roles)

    for number in group:
        step = intent.steps[number]
        intent_step = IntentStep(intent.name, number, instance)

        # One run per entity of an `Each` role, none if it binds nothing.
        for bound in _expanded(intent, step, roles, each):
            outcome: AcceptedCommand | Refusal | FillRefusal
            match step:
                case LoadedDisclosureStep():
                    # A READ states values already held, so nothing is drawn.
                    outcome = run.decide(
                        _read(step, session, bound), intent_step
                    )
                case LoadedEventStep() if _at_cap(step, run, pack, caps):
                    return StepRefusal.LIVE_CAP
                case LoadedEventStep():
                    outcome = run.fill_and_decide(
                        _command(step, session, bound), factory, intent_step
                    )
            if not isinstance(outcome, AcceptedCommand):
                return outcome

            if isinstance(step, LoadedEventStep) and step.creates is not None:
                roles[step.creates] = _new_entity(outcome)

    return GroupRun(run, roles)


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
    step: LoadedIntentStep,
    entities: Mapping[str, NodeId],
    each: Mapping[str, tuple[NodeId, ...]],
) -> list[dict[str, NodeId]]:
    """The entities each run of the step reads: one run per `Each` match."""

    acted_on = _acted_on(intent, step)
    if acted_on is None or acted_on not in each:
        return [dict(entities)]

    return [{**entities, acted_on: entity} for entity in each[acted_on]]


def _acted_on(intent: LoadedIntent, step: LoadedIntentStep) -> str | None:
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
        case _:
            raise NotImplementedError(
                f"{type(step).__name__} of {intent.name} is not dry-run yet"
            )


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
