from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import DryRun, LogBuilder
from mbench.core.records.commands import InitCommand, MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    IntentStep,
)
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.spec import LoadedEventStep, LoadedIntent, LoadedPack


def dry_run_group(
    builder: LogBuilder,
    pack: LoadedPack,
    intent: LoadedIntent,
    group: tuple[int, ...],
    session: int,
    instance: int,
    seed: int,
) -> DryRun | Refusal | FillRefusal:
    """The steps of one group tried on copies, or why one was refused."""

    run = builder.dry_run()
    # Built per dry run, so a refused or unchosen candidate shifts no draw of
    # any other.
    factory = Factory(seed, pack)
    # Per role, the entity it stands for, as its creating step makes it.
    entities: dict[str, NodeId] = {}

    for number in group:
        step = intent.steps[number]
        if not isinstance(step, LoadedEventStep):
            raise NotImplementedError(
                f"{type(step).__name__} of {intent.name} is not dry-run yet"
            )

        outcome = run.fill_and_decide(
            _command(step, session, entities),
            factory,
            IntentStep(intent.name, number, instance),
        )
        if not isinstance(outcome, AcceptedCommand):
            return outcome

        if step.creates is not None:
            entities[step.creates] = _new_entity(outcome)

    return run


def count_disclosures(run: DryRun) -> int:
    """The disclosures the run's accepted commands would add to a session."""

    return sum(
        isinstance(record, Disclosure)
        for accepted in run.accepted
        for record in accepted.records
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
