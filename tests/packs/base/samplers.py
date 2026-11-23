from dataclasses import replace
from decimal import Decimal
from typing import Any

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import ByValue, Choice, Range, Sampler, Step
from mbench.packs.declared import Pack, Rel, Sampled
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA_BLOCK,
    INSTALL_TELESCOPE,
    MAGNIFICATIONS,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.values import FocalLength
from tests.packs.base.wording import worded

INSTALLED_ON = "installedOn"
INSTALL_DAYS = Range(DayOffset, Decimal(-7), Decimal(-1), Decimal(1))
EVERY_INSTALL_DAY = tuple(map(INSTALL_DAYS.at, range(INSTALL_DAYS.size())))
FOCAL_LENGTH = "focalLength"
REFIT_TELESCOPE = "REFIT_TELESCOPE"
FOCAL_LENGTHS = Range(FocalLength, Decimal(600), Decimal(900), Decimal(100))
EVERY_FOCAL_LENGTH = tuple(map(FOCAL_LENGTHS.at, range(FOCAL_LENGTHS.size())))
REFOCUS = Step(FOCAL_LENGTHS, Decimal(100), Decimal(100))
# A branch for every focal length, so only how it is drawn can break a read.
MAGNIFICATIONS_BY_FOCAL_LENGTH = ByValue(
    FOCAL_LENGTH, dict.fromkeys(EVERY_FOCAL_LENGTH, MAGNIFICATIONS)
)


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


def refocused_by(sampler: Sampler[FocalLength]) -> Pack:
    """The base pack whose telescope's focal length steps by this sampler."""

    # The first focal length is a plain `Choice`, so only the step can break.
    first = drawing_a_telescope_relation(
        FOCAL_LENGTH,
        Rel(FocalLength, extended_by=REFIT_TELESCOPE),
        Choice((FOCAL_LENGTHS.at(0),)),
    )

    return with_step_sampler(TELESCOPE, FOCAL_LENGTH, sampler, pack=first)
