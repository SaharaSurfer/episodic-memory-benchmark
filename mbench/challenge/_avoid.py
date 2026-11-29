from collections.abc import Iterable

from mbench.core.folds.registry import Registry
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, MutateEvent
from mbench.core.values.contested import Contested
from mbench.core.values.protocol import UniquenessScope, ValueClass
from mbench.packs.spec import LoadedPack


def held_later(
    later: Iterable[AcceptedCommand],
    registry: Registry,
    pack: LoadedPack,
    entity_type: str,
    relation: str,
) -> frozenset[ValueClass]:
    """The relation's scoped identifiers the later commands write in scope."""

    cls = pack.entity_types[entity_type].relations[relation]
    if cls.scope is UniquenessScope.NONE:
        return frozenset()

    # The entities the later commands create, by type.
    created: dict[NodeId, str] = {}
    held: set[ValueClass] = set()

    for accepted in later:
        for record in accepted.records:
            if isinstance(record, InitEvent):
                owner = pack.action_types[record.action_type].referent_type
                created[record.new_id] = owner
            elif isinstance(record, MutateEvent):
                # The registry is the one at the step's point, so it knows
                # every entity a later command writes but does not create.
                owner = created.get(record.referent) or _type_of(
                    record.referent, registry
                )
            else:
                continue

            # A type-scoped identifier clashes only within its type.
            if cls.scope is UniquenessScope.TYPE and owner != entity_type:
                continue

            for value in record.writes.values():
                # Either side of a conflict may be what the entity is called.
                members = (
                    value.members if isinstance(value, Contested) else (value,)
                )
                held.update(member for member in members if type(member) is cls)

    return frozenset(held)


def held_later_per_relation(
    later: tuple[AcceptedCommand, ...],
    registry: Registry,
    pack: LoadedPack,
    entity_type: str,
) -> dict[str, frozenset[ValueClass]]:
    """Per relation of the type, the scoped identifiers held after a point."""

    # A relation that is no scoped identifier holds nothing to avoid.
    return {
        name: held_later(later, registry, pack, entity_type, name)
        for name in pack.entity_types[entity_type].relations
    }


def _type_of(entity: NodeId, registry: Registry) -> str:
    """The type of an entity the registry holds."""

    entry = registry.entry(entity)
    # A later write names an entity made before it, so a merged log that
    # replays clean never gets here with one unknown.
    assert entry is not None, entity

    return entry.type
