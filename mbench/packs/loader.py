from collections.abc import Iterator

from mbench.packs.declared import Fixed, Init, Pack, TypeBlock
from mbench.packs.spec import (
    ActionType,
    EntityType,
    InitAction,
    LoadedPack,
    MutateAction,
    Speaker,
)


def load(pack: Pack) -> LoadedPack:
    """The pack as the core reads it, its ActionTypes derived."""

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
    """The type's relations with their classes, and its anchor."""

    return EntityType(
        block.name,
        relations={name: rel.cls for name, rel in block.relations.items()},
        anchor=block.anchor,
        nameable=block.nameable,
    )


def _action_types(block: TypeBlock) -> Iterator[ActionType]:
    """The MUTATEs the type's relations name, then its INITs."""

    for relation, rel in block.relations.items():
        if rel.extended_by is not None:
            yield MutateAction(
                rel.extended_by,
                referent_type=block.name,
                relation=relation,
                gate=rel.gate,
            )

    for init in block.inits:
        yield _init_action(block, init)


def _init_action(block: TypeBlock, init: Init) -> InitAction:
    """The INIT on its block's type, fixing each of its `Fixed` values."""

    return InitAction(
        init.name,
        referent_type=block.name,
        fixes={
            relation: provenance.value
            for relation, provenance in init.provenance.items()
            if isinstance(provenance, Fixed)
        },
    )
