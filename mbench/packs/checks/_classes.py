from collections.abc import Iterable, Iterator
from typing import Any

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Block
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import Fixed, TypeBlock
from mbench.packs.resolved import ResolvedPack
from mbench.packs.sampler_trees import inline_options, range_classes
from mbench.packs.spec import ByType


def exact_class_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each class a pack writes that is not exactly its relation's or pool's."""

    pack, blocks, inits = resolved.pack, resolved.blocks, resolved.inits

    # By the type and relation the value lands on, then the stray class, so
    # several values of one stray class there are reported once.
    broken = set[tuple[str, ...]]()

    for block in pack.types:
        broken |= _strays(block.name, _written(block))

    for (init, relation), sampler in pack.values.init_samplers.items():
        block = blocks[inits[init].referent_type]
        broken |= _strays(block.name, _drawn(block, relation, sampler))

    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        block = blocks[entity_type]
        broken |= _strays(block.name, _drawn(block, relation, sampler))

    # A pool is held to its own class; a sampler naming a pool of another
    # class is `POOL_OF_THE_RELATIONS_CLASS`'s to report.
    for name, pool in pack.values.pools.items():
        broken |= {
            (name, type(member).__qualname__)
            for member in pool.members
            if type(member) is not pool.cls
        }

    for names in sorted(broken):
        yield Failure(Check.VALUE_OF_EXACTLY_ITS_CLASS, names)


# A relation, the class it declares, and a class written on it.
type _Landing = tuple[str, type[ValueClass], type[Any]]


def _strays(
    entity_type: str, landings: Iterable[_Landing]
) -> set[tuple[str, ...]]:
    """The names of each landing whose class is not its relation's."""

    return {
        (entity_type, relation, written.__qualname__)
        for relation, cls, written in landings
        if written is not cls
    }


def _written(block: TypeBlock) -> Iterator[_Landing]:
    """Each class a type's INITs and status moves write, where it lands."""

    relations = block.relations

    for init in block.inits:
        # A relation the type lacks is the names' check to report.
        for relation, provenance in init.provenance.items():
            rel = relations.get(relation)
            if rel is None:
                continue
            match provenance:
                case Fixed(value):
                    yield relation, rel.cls, type(value)
                case ByType(_, values):
                    for value in values.values():
                        yield relation, rel.cls, type(value)
                case _:
                    pass

    # A status set on a type with none is the recipes' check to report.
    if block.status is None:
        return
    status = relations[block.status].cls

    for init in block.inits:
        if init.entry is not None:
            yield block.status, status, type(init.entry)
    for move in block.status_moves:
        yield block.status, status, type(move.to)


def _drawn(
    block: TypeBlock, relation: str, sampler: Block[Any]
) -> Iterator[_Landing]:
    """Each class a sampler writes literally, with its relation's class."""

    # A pool's members are checked against the pool's class, not here.
    cls = block.relations[relation].cls

    for value in inline_options(sampler):
        yield relation, cls, type(value)
    for drawn in range_classes(sampler):
        yield relation, cls, drawn
