from collections.abc import Mapping

from mbench.core.folds.registry import Entry, Registry
from mbench.core.legality.role_filters import Verdict, judge
from mbench.core.records.ids import NodeId
from mbench.packs.spec import (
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


def bindings(
    intent: LoadedIntent, registry: Registry, pack: LoadedPack
) -> tuple[Binding, ...]:
    """Every way to bind the intent's roles to entities their filters pass."""

    # An `Each` role binds all its matches, so it adds no binding.

    # Bound in declaration order, so an `of` reads the roles before it.
    partial: list[dict[str, NodeId]] = [{}]
    entries = _by_id(registry)

    for name, role in existing_roles(intent).items():
        partial = [
            {**bound, name: entry.id}
            for bound in partial
            for entry in entries
            if _binds(role, entry, registry, pack, bound)
        ]

    return tuple(tuple(bound.values()) for bound in partial)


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


def existing_roles(intent: LoadedIntent) -> dict[str, LoadedRole]:
    """The intent's roles a binding holds, in declaration order."""

    return {name: role for name, role in intent.roles.items() if not role.each}


def each_matches(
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


def _by_id(registry: Registry) -> list[Entry]:
    """The registry's entries by id, the order an `Each` role expands in."""

    return sorted(registry.entries(), key=lambda entry: entry.id)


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
