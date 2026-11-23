from collections.abc import Iterator

from mbench.core.values.protocol import ValueClass
from mbench.packs.checks import resolve_names, run_checks, run_warnings
from mbench.packs.declared import Fixed, Init, Move, Pack, Sampled, TypeBlock
from mbench.packs.spec import (
    ActionType,
    ByType,
    Copy,
    CopyLink,
    EntityType,
    InitAction,
    LoadedPack,
    MutateAction,
    Speaker,
)


def load(pack: Pack) -> LoadedPack:
    """The pack as the core reads it, its ActionTypes derived."""

    # The checks and everything after read resolved names, so a dangling
    # one, or a persona file the pack lacks, stops the load first.
    resolve_names(pack)
    run_checks(pack)
    run_warnings(pack)

    entity_types = [_entity_type(block) for block in pack.types]
    action_types = [
        action for block in pack.types for action in _action_types(block)
    ]
    dialogue = pack.dialogue

    return LoadedPack(
        entity_types={entity.name: entity for entity in entity_types},
        action_types={action.name: action for action in action_types},
        actors={actor.name: actor for actor in dialogue.actors},
        speakers={
            speaker.id: Speaker(speaker.id, speaker.represents)
            for speaker in dialogue.speakers
        },
        sources={source.id: source for source in dialogue.sources},
        owner=dialogue.owner,
        pools=pack.values.pools,
        init_samplers=pack.values.init_samplers,
        step_samplers=pack.values.step_samplers,
    )


def _entity_type(block: TypeBlock) -> EntityType:
    """The type's relations with their classes, links, anchor and statuses."""

    return EntityType(
        block.name,
        relations={name: rel.cls for name, rel in block.relations.items()},
        status=block.status,
        terminal=_terminal_statuses(block),
        links=block.links,
        anchor=block.anchor,
        nameable=block.nameable,
    )


def _terminal_statuses(block: TypeBlock) -> frozenset[ValueClass]:
    """The statuses an entity can reach, by INIT or move, but never leave."""

    reached = {init.entry for init in block.inits if init.entry is not None}
    reached |= {move.to for move in block.status_moves}
    left = {status for move in block.status_moves for status in move.from_}

    return frozenset(reached - left)


def _action_types(block: TypeBlock) -> Iterator[ActionType]:
    """The MUTATEs the type's relations name, its status moves, its INITs."""

    for relation, rel in block.relations.items():
        if rel.extended_by is not None:
            yield MutateAction(
                rel.extended_by,
                referent_type=block.name,
                relation=relation,
                gate=rel.gate,
            )

    if block.status is not None:
        for move in block.status_moves:
            yield _move_action(block.name, block.status, move)

    for init in block.inits:
        yield _init_action(block, init)


def _move_action(entity_type: str, status: str, move: Move) -> MutateAction:
    """The MUTATE writing the move's target, gated on its source statuses."""

    return MutateAction(
        move.name,
        referent_type=entity_type,
        relation=status,
        gate={**move.gate, status: frozenset(move.from_)},
        fixes=move.to,
    )


def _init_action(block: TypeBlock, init: Init) -> InitAction:
    """The INIT on its block's type, its links, fixed and derived values."""

    fixes: dict[str, ValueClass] = {}
    derives: dict[str, Copy | ByType] = {}
    copied_links: dict[str, CopyLink] = {}

    for name, provenance in init.provenance.items():
        match provenance:
            # The values block holds the sampler, the action keeps nothing.
            case Sampled():
                pass
            case Fixed(value):
                fixes[name] = value
            case Copy() | ByType():
                derives[name] = provenance
            case CopyLink():
                copied_links[name] = provenance

    if block.status is not None and init.entry is not None:
        fixes[block.status] = init.entry

    return InitAction(
        init.name,
        referent_type=block.name,
        links=init.links,
        fixes=fixes,
        derives=derives,
        copied_links=copied_links,
    )
