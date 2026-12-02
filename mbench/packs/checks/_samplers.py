from collections.abc import Iterator
from itertools import chain
from typing import Any, assert_never

from mbench.core.values import samplers
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Block
from mbench.packs.checks._recipes import extended_relations, inits
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import (
    Pack,
    TypeBlock,
    Values,
)
from mbench.packs.resolved import ResolvedPack
from mbench.packs.sampler_trees import (
    Copied,
    Given,
    Open,
    draws_from_a_range,
    inline_options,
    leaves,
    needs_current,
    pools,
    reads,
    starts,
)
from mbench.packs.spec import (
    ActionType,
    InitAction,
)


def sampler_read_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each read of a relation not set by the time its sampler draws."""

    return chain(_first_read_failures(resolved), _step_read_failures(resolved))


def _first_read_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each read of a relation its INIT has not set before the draw."""

    pack, inits = resolved.pack, resolved.inits

    drawn = {name: set[str]() for name in inits}

    for (name, relation), sampler in pack.values.init_samplers.items():
        # What the INIT fixes it writes before any draw.
        set_before = inits[name].fixes.keys() | drawn[name]
        drawn[name].add(relation)

        for read in sorted(_reads(sampler) - set_before):
            yield Failure(
                Check.SAMPLER_READS_WHAT_IS_SET, (name, relation, read)
            )


def _step_read_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each read, by a step sampler, of a relation its type lacks."""

    pack, blocks = resolved.pack, resolved.blocks

    # Every INIT sets every relation of its type, so at step time each one
    # is set, the stepped relation itself included.
    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        relations = blocks[entity_type].relations
        for read in sorted(_reads(sampler) - relations.keys()):
            yield Failure(
                Check.SAMPLER_READS_WHAT_IS_SET, (entity_type, relation, read)
            )


def _reads(sampler: Block[Any]) -> set[str]:
    """The relations a sampler reads, through every nested `ByValue`."""

    return {read.relation for read in reads(sampler)}


def pool_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each pool a sampler names that is missing or of another class."""

    pack, blocks, inits = resolved.pack, resolved.blocks, resolved.inits

    # Each sampler with its key's owner and relation, and the owner's type.
    samplers_by_type = chain(
        (
            (init, relation, sampler, blocks[inits[init].referent_type])
            for (init, relation), sampler in pack.values.init_samplers.items()
        ),
        (
            (entity_type, relation, sampler, blocks[entity_type])
            for (entity_type, relation), sampler in (
                pack.values.step_samplers.items()
            )
        ),
    )

    for owner, relation, sampler, block in samplers_by_type:
        cls = block.relations[relation].cls
        for pool in sorted(pools(sampler)):
            if not _pool_holds(pack.values, pool, cls):
                yield Failure(
                    Check.POOL_OF_THE_RELATIONS_CLASS, (owner, relation, pool)
                )


def _pool_holds(values: Values, name: str, cls: type[ValueClass]) -> bool:
    """Whether the named pool exists and is declared of exactly this class."""

    pool = values.pools.get(name)
    return pool is not None and pool.cls is cls


def branch_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each value a `ByValue` can meet with no branch, and each open read."""

    return chain(
        _first_branch_failures(resolved), _step_branch_failures(resolved)
    )


def _first_branch_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each value a first-value `ByValue` can meet with no branch for it."""

    for broken in _first_branch_gaps(resolved).values():
        for names in sorted(broken):
            yield Failure(Check.BRANCH_FOR_EVERY_VALUE, names)


def _first_branch_gaps(
    resolved: ResolvedPack,
) -> dict[tuple[str, str], set[tuple[str, ...]]]:
    """Each first-value sampler's `ByValue` gaps, keyed as `init_samplers`."""

    pack, blocks, inits = resolved.pack, resolved.blocks, resolved.inits

    gaps = dict[tuple[str, str], set[tuple[str, ...]]]()
    drawn = {name: set[str]() for name in inits}

    for (name, relation), sampler in pack.values.init_samplers.items():
        init = inits[name]
        block = blocks[init.referent_type]

        # A `ByValue` met twice in one sampler is reported once.
        broken = set[tuple[str, ...]]()
        for read_by in reads(sampler):
            read = read_by.relation
            # A read of what is not yet set is the reads' check to report.
            if read not in init.fixes and read not in drawn[name]:
                continue

            produced = _starts_at(pack, block, init, read)
            if produced is None:
                broken.add((name, relation, read))
                continue

            broken |= {
                (name, relation, read, str(value))
                for value in produced - read_by.branches
            }

        drawn[name].add(relation)
        if broken:
            gaps[name, relation] = broken

    return gaps


def _starts_at(
    pack: Pack, block: TypeBlock, init: InitAction, relation: str
) -> set[ValueClass] | None:
    """What an INIT can start a relation at; None if it is open-ended."""

    # Every branch of the sampler drawing it, whatever the INIT fixes, so a
    # `ByValue` covers all its read relation's sampler can draw.
    held = set[ValueClass]()
    for _, start in starts(pack, block, init, relation, every_branch=True):
        match start:
            case Given(values):
                held |= values
            case Open():
                # A `Range` can give values no branch list names.
                return None
            case Copied():
                # A copied value comes from another entity, perhaps of this
                # type, so it is not followed and adds nothing.
                pass
            case _:
                assert_never(start)

    return held


def _step_branch_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each value a step `ByValue` can meet with no branch, each open read."""

    for broken in _step_branch_gaps(resolved).values():
        for names in sorted(broken):
            yield Failure(Check.BRANCH_FOR_EVERY_VALUE, names)


def _step_branch_gaps(
    resolved: ResolvedPack,
) -> dict[tuple[str, str], set[tuple[str, ...]]]:
    """Each step sampler's `ByValue` gaps, keyed as `step_samplers`."""

    pack, actions, blocks = resolved.pack, resolved.actions, resolved.blocks

    gaps = dict[tuple[str, str], set[tuple[str, ...]]]()
    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        block = blocks[entity_type]
        extended = extended_relations(actions[entity_type])

        # A `ByValue` met twice in one sampler is reported once.
        broken = set[tuple[str, ...]]()
        for read_by in reads(sampler):
            read = read_by.relation
            # A read of a relation the type lacks is the reads' check to
            # report.
            if read not in block.relations:
                continue

            # A value written since its INIT may not be the one it gave, so
            # a step would meet a branch its first value was never held to.
            held = (
                None
                if read in extended
                else _held_at_step(pack, block, actions[entity_type], read)
            )
            if held is None:
                broken.add((entity_type, relation, read))
                continue

            broken |= {
                (entity_type, relation, read, str(value))
                for value in held - read_by.branches
            }

        if broken:
            gaps[entity_type, relation] = broken

    return gaps


def step_only_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each first-value sampler with a `Step`, each step one with a `Range`."""

    pack = resolved.pack

    for (name, relation), sampler in pack.values.init_samplers.items():
        if needs_current(sampler):
            yield Failure(Check.STEP_ONLY_IN_STEP_SAMPLERS, (name, relation))

    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        if draws_from_a_range(sampler):
            yield Failure(
                Check.STEP_ONLY_IN_STEP_SAMPLERS, (entity_type, relation)
            )


def listed_values(values: Values) -> Iterator[ValueClass]:
    """Every pool member, and every option of an inline `Choice` list."""

    # The pools themselves, not the names samplers give, so a missing pool
    # is the pools' check to report.
    for pool in values.pools.values():
        yield from pool.members
    for sampler in chain(
        values.init_samplers.values(), values.step_samplers.values()
    ):
        yield from inline_options(sampler)


def _held_at_step(
    pack: Pack,
    block: TypeBlock,
    actions: tuple[ActionType, ...],
    relation: str,
) -> set[ValueClass] | None:
    """What a relation holds when a step meets it; None if open-ended."""

    # Never extended, a relation holds at every step what its INIT gave it.
    held = set[ValueClass]()
    for init in inits(actions):
        given = _starts_at(pack, block, init, relation)
        if given is None:
            return None
        held |= given

    return held


def first_value_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each first value of a stepped relation off its `Step`'s points."""

    pack, actions, blocks = resolved.pack, resolved.actions, resolved.blocks

    # A sampler with a `ByValue` gap is `BRANCH_FOR_EVERY_VALUE`'s to
    # report, as one gap there could put a first value against the wrong
    # branch here.
    first_gaps = _first_branch_gaps(resolved)
    step_gaps = _step_branch_gaps(resolved)

    for (entity_type, relation), step in pack.values.step_samplers.items():
        if (entity_type, relation) in step_gaps:
            continue

        block = blocks[entity_type]
        broken = set[tuple[str, ...]]()
        for init in inits(actions[entity_type]):
            # A derived relation is never extended, so no `Step` moves it.
            if relation in init.derives:
                continue
            if (init.name, relation) in first_gaps:
                continue
            broken |= {
                (entity_type, relation, init.name, *names)
                for names in _off_the_points(pack, block, init, relation, step)
            }

        for names in sorted(broken):
            yield Failure(Check.FIRST_VALUE_ON_STEP_RANGE, names)


def _off_the_points(
    pack: Pack,
    block: TypeBlock,
    init: InitAction,
    relation: str,
    step: Block[Any],
) -> Iterator[tuple[str, ...]]:
    """Each first value, or first-value range, its `Step` can't move on."""

    # A value is named by itself; a range, its values too many to name, by
    # the values its `Step` was chosen by.
    cls = block.relations[relation].cls
    for read, start in starts(pack, block, init, relation):
        for _, chosen_by, leaf in leaves(step, read, pack, block, init):
            match leaf:
                case samplers.Step(within=within) if within.cls is cls:
                    pass
                case samplers.Step():
                    # A `Step` of another class than its relation's is
                    # `VALUE_OF_EXACTLY_ITS_CLASS`'s to report.
                    continue
                case samplers.Choice():
                    # A `Choice` moves to another member of its list, never
                    # off it.
                    continue
                case samplers.Range():
                    # A step sampler drawing from a bare `Range` is
                    # `STEP_ONLY_IN_STEP_SAMPLERS`'s to report.
                    continue
                case _:
                    assert_never(leaf)

            # A start of another class than its relation's is
            # `VALUE_OF_EXACTLY_ITS_CLASS`'s to report.
            match start:
                case Given(values):
                    for value in values:
                        if (
                            type(value) is cls
                            and within.index_of(value) is None
                        ):
                            yield (str(value),)
                case Open(first):
                    if first.cls is cls and not within.holds_every_point_of(
                        first
                    ):
                        yield tuple(map(str, chosen_by))
                case Copied():
                    # A derived relation is never extended, so no caller
                    # asks after a copied one.
                    pass
                case _:
                    assert_never(start)
