from collections.abc import Mapping

from mbench.core.folds.registry import Entry, Registry
from mbench.core.legality.predicate import Refusal
from mbench.core.legality.role_filters import Verdict, judge
from mbench.core.log_builder import DryRun, LogBuilder
from mbench.core.records.commands import (
    InitCommand,
    MutateCommand,
    ReadCommand,
)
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
    LoadedPack,
    LoadedRole,
)
from mbench.scenario.choosers import Binding


def bindings(
    intent: LoadedIntent, registry: Registry, pack: LoadedPack
) -> tuple[Binding, ...]:
    """Every way to bind the intent's roles to entities their filters pass."""

    if any(role.each for role in intent.roles.values()):
        raise NotImplementedError(f"the Each roles of {intent.name}")

    # Bound in declaration order, so an `of` reads the roles before it.
    partial: list[dict[str, NodeId]] = [{}]
    # By id, as an `Each` role expands, not as the registry stores them.
    entries = sorted(registry.entries(), key=lambda entry: entry.id)

    for name, role in intent.roles.items():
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
    binding: Binding,
) -> DryRun | Refusal | FillRefusal:
    """The steps of one group tried on copies, or why one was refused."""

    run = builder.dry_run()
    # Built per dry run, so a refused or unchosen candidate shifts no draw of
    # any other.
    factory = Factory(seed, pack)
    # Per role, the entity it stands for: bound up front, or as its
    # creating step makes it.
    entities: dict[str, NodeId] = dict(zip(intent.roles, binding, strict=True))

    for number in group:
        step = intent.steps[number]
        intent_step = IntentStep(intent.name, number, instance)

        outcome: AcceptedCommand | Refusal | FillRefusal
        match step:
            case LoadedDisclosureStep():
                # A READ states values already held, so nothing is drawn.
                outcome = run.decide(
                    _read(step, session, entities), intent_step
                )
            case LoadedEventStep():
                outcome = run.fill_and_decide(
                    _command(step, session, entities), factory, intent_step
                )
            case _:
                raise NotImplementedError(
                    f"{type(step).__name__} of {intent.name} is not dry-run yet"
                )
        if not isinstance(outcome, AcceptedCommand):
            return outcome

        if isinstance(step, LoadedEventStep) and step.creates is not None:
            entities[step.creates] = _new_entity(outcome)

    return run


def count_disclosures(run: DryRun) -> int:
    """The disclosures the run's accepted commands would add to a session."""

    return sum(
        isinstance(record, Disclosure)
        for accepted in run.accepted
        for record in accepted.records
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
