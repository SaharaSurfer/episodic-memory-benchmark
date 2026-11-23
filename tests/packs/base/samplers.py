from dataclasses import replace
from typing import Any

from mbench.core.values.samplers import Sampler
from mbench.packs.declared import Pack
from tests.packs.base.pack import BASE_PACK


def with_init_sampler(
    init: str, relation: str, sampler: Sampler[Any], pack: Pack = BASE_PACK
) -> Pack:
    """The pack, the base one by default, whose INIT draws with this sampler."""

    values = pack.values
    # Replacing a key keeps its place, so the declaration order holds.
    init_samplers = {**values.init_samplers, (init, relation): sampler}

    return replace(pack, values=replace(values, init_samplers=init_samplers))


def with_step_sampler(
    entity_type: str, relation: str, sampler: Sampler[Any]
) -> Pack:
    """The base pack whose type steps the relation with this sampler."""

    values = BASE_PACK.values
    step_samplers = {**values.step_samplers, (entity_type, relation): sampler}

    return replace(
        BASE_PACK, values=replace(values, step_samplers=step_samplers)
    )
