from dataclasses import replace
from decimal import Decimal
from typing import Any

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import Range, Sampler
from mbench.packs.declared import Pack, Rel, Sampled
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA_BLOCK,
    INSTALL_TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.wording import worded

INSTALLED_ON = "installedOn"
INSTALL_DAYS = Range(DayOffset, Decimal(-7), Decimal(-1), Decimal(1))
EVERY_INSTALL_DAY = tuple(map(INSTALL_DAYS.at, range(INSTALL_DAYS.size())))


def with_init_sampler(
    init: str, relation: str, sampler: Sampler[Any], pack: Pack = BASE_PACK
) -> Pack:
    """The pack, the base one by default, whose INIT draws with this sampler."""

    values = pack.values
    # Replacing a key keeps its place, so the declaration order holds.
    init_samplers = {**values.init_samplers, (init, relation): sampler}

    return replace(pack, values=replace(values, init_samplers=init_samplers))


def with_step_sampler(
    entity_type: str,
    relation: str,
    sampler: Sampler[Any],
    pack: Pack = BASE_PACK,
) -> Pack:
    """The pack, the base one by default, whose type steps with this sampler."""

    values = pack.values
    step_samplers = {**values.step_samplers, (entity_type, relation): sampler}

    return replace(pack, values=replace(values, step_samplers=step_samplers))


def drawing_the_install_day(
    sampler: Sampler[DayOffset], extended_by: str | None = None
) -> Pack:
    """The base pack whose telescope draws its install day by this sampler."""

    rel = Rel(DayOffset, extended_by=extended_by)

    return drawing_a_telescope_relation(INSTALLED_ON, rel, sampler)


def drawing_a_telescope_relation(
    relation: str, rel: Rel, sampler: Sampler[Any]
) -> Pack:
    """The base pack whose telescope gains a relation drawn by this sampler."""

    (install,) = TELESCOPE_BLOCK.inits
    telescope = replace(
        TELESCOPE_BLOCK,
        relations={**TELESCOPE_BLOCK.relations, relation: rel},
        inits=(
            replace(
                install,
                provenance={**install.provenance, relation: Sampled()},
            ),
        ),
    )
    # Drawn first, so the magnification may read it.
    init_samplers = {
        (INSTALL_TELESCOPE, relation): sampler,
        **BASE_PACK.values.init_samplers,
    }

    return worded(
        replace(
            BASE_PACK,
            types=(telescope, CAMERA_BLOCK),
            values=replace(BASE_PACK.values, init_samplers=init_samplers),
        )
    )
