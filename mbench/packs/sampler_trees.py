from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, assert_never

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import (
    Block,
    ByValue,
    Choice,
    PoolMembers,
    Range,
    Step,
)
from mbench.packs.declared import Pack, TypeBlock, Values
from mbench.packs.spec import ByType, Copy, InitAction


@dataclass(frozen=True)
class Read:
    """A relation a sampler reads, and the values it has a branch for."""

    relation: str
    branches: frozenset[ValueClass]


# A block a draw ends at: every block but a `ByValue`, which picks another.
type Leaf = Choice[Any] | Range[Any] | Step[Any]

# The values read on the way to a leaf, by relation.
type ReadOnTheWay = Mapping[str, ValueClass]


@dataclass(frozen=True)
class Given:
    """A start at one of these values."""

    values: frozenset[ValueClass]


@dataclass(frozen=True)
class Open:
    """A start at any point of a range, too many to list."""

    range: Range[Any]


@dataclass(frozen=True)
class Copied:
    """A start copied from another entity, so not followed."""


# What an INIT can start a relation at, along one path through its sampler.
type Start = Given | Open | Copied


def starts(
    pack: Pack,
    block: TypeBlock,
    init: InitAction,
    relation: str,
    *,
    every_branch: bool = False,
) -> Iterator[tuple[ReadOnTheWay, Start]]:
    """What an INIT can start a relation at, per leaf path, and the reads."""

    # What the INIT has read by then: what it fixes, and what its sampler
    # chose a branch by.
    fixes = dict(init.fixes)
    if relation in fixes:
        yield fixes, Given(frozenset({fixes[relation]}))
        return

    derivation = init.derives.get(relation)
    match derivation:
        case ByType(_, values):
            yield fixes, Given(frozenset(values.values()))
            return
        case Copy():
            yield fixes, Copied()
            return
        case None:
            pass
        case _:
            assert_never(derivation)

    # A sampler missing for its relation is the recipes' check to report.
    first = pack.values.init_samplers.get((init.name, relation))
    if first is None:
        return

    # With `every_branch`, each branch of the sampler is a path, whatever the
    # INIT reads, so a path's reads may name a branch the INIT never takes;
    # without it, only the branches its reads can choose.
    class_pools = _pools_of(pack.values, block.relations[relation].cls)
    for read, _, leaf in leaves(
        first, fixes, pack, block, init, every_branch=every_branch
    ):
        match leaf:
            case Choice():
                # A pool not given adds no values.
                options = leaf.options_in(class_pools)
                yield read, Given(frozenset(options or ()))
            case Range():
                yield read, Open(leaf)
            case Step():
                # A `Step` drawing a first value has no current value to
                # move from: `STEP_ONLY_IN_STEP_SAMPLERS` reports it.
                pass
            case _:
                assert_never(leaf)


def leaves(
    sampler: Block[Any],
    read: ReadOnTheWay,
    pack: Pack,
    block: TypeBlock,
    init: InitAction,
    *,
    every_branch: bool = False,
) -> Iterator[tuple[ReadOnTheWay, tuple[ValueClass, ...], Leaf]]:
    """Each leaf a draw can end at after an INIT, and the values read."""

    # The values read are given twice: every one so far, by relation, and
    # the ones this sampler's own `ByValue`s chose by, in order.
    match sampler:
        case Choice() | Range() | Step():
            yield read, (), sampler
            return
        case ByValue():
            pass
        case _:
            assert_never(sampler)

    relation = sampler.relation
    meets = (
        sampler.branches
        if every_branch
        else _meets(sampler, read, pack, block, init)
    )
    for value in meets:
        branch = sampler.branches.get(value)
        # A value with no branch is `BRANCH_FOR_EVERY_VALUE`'s to report.
        if branch is None:
            continue

        branch_read = {**read, relation: value}
        for leaf_read, chosen_by, leaf in leaves(
            branch, branch_read, pack, block, init, every_branch=every_branch
        ):
            yield leaf_read, (value, *chosen_by), leaf


def _meets(
    sampler: ByValue[Any],
    read: ReadOnTheWay,
    pack: Pack,
    block: TypeBlock,
    init: InitAction,
) -> Iterable[ValueClass]:
    """The values a `ByValue` can read after an INIT, on the way so far."""

    # A relation already read gives its value's branch.
    relation = sampler.relation
    if relation in read:
        return (read[relation],)
    # A read of a relation the type lacks is the reads' check to report.
    if relation not in block.relations:
        return ()

    # Any other gives each branch for a value the INIT can start it at, by
    # any branch of its own sampler, so the walk never comes back here.
    met = set[ValueClass]()
    for _, start in starts(pack, block, init, relation, every_branch=True):
        match start:
            case Given(values):
                met |= values
            case Open() | Copied():
                # A range or a copied value may be any the branches name.
                return sampler.branches
            case _:
                assert_never(start)

    # In branch order, so the paths come in the order they are declared; a
    # value with no branch is `BRANCH_FOR_EVERY_VALUE`'s to report.
    return [value for value in sampler.branches if value in met]


def _pools_of(values: Values, cls: type[ValueClass]) -> dict[str, PoolMembers]:
    """The pools declared of exactly this class, by name."""

    # A pool the pools' check refuses is left out, so a sampler naming it
    # produces nothing and the one mistake is reported by that check alone.
    return {
        name: pool for name, pool in values.pools.items() if pool.cls is cls
    }


def reads(sampler: Block[Any]) -> frozenset[Read]:
    """Each `ByValue` read in the tree."""

    match sampler:
        case Choice() | Range() | Step():
            return frozenset()
        case ByValue():
            own = Read(sampler.relation, frozenset(sampler.branches))
            return frozenset({own}).union(
                *(reads(branch) for branch in sampler.branches.values())
            )
        case _:
            assert_never(sampler)


def pools(sampler: Block[Any]) -> frozenset[str]:
    """The pools named, through every branch."""

    match sampler:
        case Choice():
            name, _ = sampler.pool_or_inline()
            return frozenset() if name is None else frozenset({name})
        case Range() | Step():
            return frozenset()
        case ByValue():
            return frozenset().union(
                *(pools(branch) for branch in sampler.branches.values())
            )
        case _:
            assert_never(sampler)


def inline_options(sampler: Block[Any]) -> frozenset[ValueClass]:
    """The values of every inline `Choice` list, through every branch."""

    match sampler:
        case Choice():
            _, inline = sampler.pool_or_inline()
            return frozenset(inline)
        case Range() | Step():
            return frozenset()
        case ByValue():
            return frozenset().union(
                *(
                    inline_options(branch)
                    for branch in sampler.branches.values()
                )
            )
        case _:
            assert_never(sampler)


def range_classes(sampler: Block[Any]) -> frozenset[type[ValueClass]]:
    """The class of every `Range` and `Step`, through every branch."""

    match sampler:
        case Choice():
            return frozenset()
        case Range():
            return frozenset({sampler.cls})
        case Step():
            return frozenset({sampler.within.cls})
        case ByValue():
            return frozenset().union(
                *(range_classes(branch) for branch in sampler.branches.values())
            )
        case _:
            assert_never(sampler)


def needs_current(sampler: Block[Any]) -> bool:
    """Whether some draw moves from the current value: a `Step` anywhere."""

    match sampler:
        case Choice() | Range():
            return False
        case Step():
            return True
        case ByValue():
            return any(
                needs_current(branch) for branch in sampler.branches.values()
            )
        case _:
            assert_never(sampler)


def draws_from_a_range(sampler: Block[Any]) -> bool:
    """Whether some draw picks freely from a `Range`, not by a `Step`."""

    match sampler:
        case Choice() | Step():
            # A step moves among its range's points, not picks one.
            return False
        case Range():
            return True
        case ByValue():
            return any(
                draws_from_a_range(branch)
                for branch in sampler.branches.values()
            )
        case _:
            assert_never(sampler)
