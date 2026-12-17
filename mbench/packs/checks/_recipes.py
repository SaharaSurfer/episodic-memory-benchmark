from collections import Counter
from collections.abc import Iterable, Iterator

from mbench.core.records.log import CONTEST, READ
from mbench.core.values.day_offset import DayOffset
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import (
    Init,
    Sampled,
    TypeBlock,
)
from mbench.packs.resolved import ResolvedPack
from mbench.packs.spec import (
    ActionType,
    InitAction,
    MutateAction,
    shared_class_tags,
)


def recipe_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each relation set never, twice or by the wrong means, once each."""

    pack = resolved.pack

    broken = set[tuple[str, ...]]()
    sampled = set[tuple[str, ...]]()

    for block in pack.types:
        broken |= _move_failures(block)
        for init in block.inits:
            broken |= _init_recipe_failures(init, block)
            sampled |= {
                (init.name, relation)
                for relation, provenance in init.provenance.items()
                if isinstance(provenance, Sampled)
            }

    # One mistake can break both rules, as a dropped `Sampled` leaves its
    # sampler unmatched, so each relation is reported once.
    broken |= sampled ^ pack.values.init_samplers.keys()
    for names in sorted(broken):
        yield Failure(Check.ONE_RECIPE_PER_RELATION, names)


def _move_failures(block: TypeBlock) -> set[tuple[str, ...]]:
    """Moves on a type with no status, and move gates on its status."""

    if block.status is None:
        return {(block.name, move.name) for move in block.status_moves}

    # A move's source statuses are its whole gate on the status.
    return {
        (block.name, move.name, block.status)
        for move in block.status_moves
        if block.status in move.gate
    }


def _init_recipe_failures(init: Init, block: TypeBlock) -> set[tuple[str, ...]]:
    """An INIT's relations set never or twice, or an entry with no status."""

    if block.status is None:
        status = set[str]()
        set_by_entry = set[str]()
    else:
        status = {block.status}
        set_by_entry = status if init.entry is not None else set[str]()

    missing = block.relations.keys() - init.provenance.keys() - set_by_entry
    # The entry status alone sets the status relation, no provenance may.
    doubled = status & init.provenance.keys()
    broken: set[tuple[str, ...]] = {
        (init.name, relation) for relation in missing | doubled
    }

    if block.status is None and init.entry is not None:
        broken.add((init.name,))

    return broken


def extended_relations(actions: Iterable[ActionType]) -> set[str]:
    """The relations of a type that some of its ActionTypes extend."""

    return {
        action.relation
        for action in actions
        if isinstance(action, MutateAction)
    }


def inits(actions: Iterable[ActionType]) -> Iterator[InitAction]:
    """The INITs among the ActionTypes."""

    return (action for action in actions if isinstance(action, InitAction))


def anchor_writer_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each anchor part that some ActionType extends."""

    pack, actions = resolved.pack, resolved.actions

    for block in pack.types:
        extended = extended_relations(actions[block.name])
        for part in sorted(extended & set(block.anchor)):
            yield Failure(Check.NO_WRITER_ON_ANCHOR, (block.name, part))


def derived_writer_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each relation some INIT derives and some ActionType extends."""

    pack, actions = resolved.pack, resolved.actions

    for block in pack.types:
        block_actions = actions[block.name]
        derived = {
            relation
            for init in inits(block_actions)
            for relation in init.derives
        }
        # A derived status is already a broken recipe, so it is not reported
        # again here.
        derived.discard(block.status)
        for relation in sorted(extended_relations(block_actions) & derived):
            yield Failure(Check.NO_WRITER_ON_DERIVED, (block.name, relation))


def day_offset_writer_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each relation of class `DayOffset` that some ActionType extends."""

    pack, actions = resolved.pack, resolved.actions

    for block in pack.types:
        for relation in sorted(extended_relations(actions[block.name])):
            if issubclass(block.relations[relation].cls, DayOffset):
                yield Failure(
                    Check.NO_WRITER_ON_DAY_OFFSET, (block.name, relation)
                )


def own_date_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each type whose own date is a relation not of class `DayOffset`."""

    for block in resolved.pack.types:
        own_date = block.own_date
        # One the type lacks is an undeclared name, which that check reports.
        if own_date is None or own_date not in block.relations:
            continue
        if not issubclass(block.relations[own_date].cls, DayOffset):
            yield Failure(
                Check.OWN_DATE_IS_A_DAY_OFFSET, (block.name, own_date)
            )


def action_name_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each ActionType name given twice or taken from the core, once each."""

    pack = resolved.pack

    counts = Counter(
        name for block in pack.types for name in block.action_type_names()
    )
    shared = {name for name, count in counts.items() if count > 1}
    core_names = counts.keys() & {READ, CONTEST}

    for name in sorted(shared | core_names):
        yield Failure(Check.DISTINCT_ACTION_TYPE_NAMES, (name,))


def class_tag_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each class tag two classes carry, the core's included, with them."""

    classes = (
        rel.cls
        for block in resolved.pack.types
        for rel in block.relations.values()
    )

    for tag, names in shared_class_tags(classes).items():
        yield Failure(Check.DISTINCT_CLASS_TAGS, (tag, *names))
