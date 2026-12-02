from dataclasses import dataclass, replace
from decimal import Decimal
from typing import ClassVar

import pytest

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import Range
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Move, Pack, Provenance, Rel, TypeBlock
from mbench.packs.loader import load
from mbench.packs.spec import ByType
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    CONDITION,
    MOUNT_CODE,
    MOUNTED_ON,
    OPTICS,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.samplers import (
    INSTALL_DAYS,
    INSTALLED_ON,
    drawing_a_telescope_relation,
    drawing_the_install_day,
)
from tests.packs.base.values import REFLECTOR, REFRACTOR, LensKind, MountCode
from tests.packs.base.wording import worded

RECODE_TELESCOPE = "RECODE_TELESCOPE"
REFIT_CAMERA = "REFIT_CAMERA"
RESCHEDULE_TELESCOPE = "RESCHEDULE_TELESCOPE"
(ATTACH,) = CAMERA_BLOCK.inits


@dataclass(frozen=True)
class WorkingDay(DayOffset):
    """A pack's own date class, built on the core's."""

    # Its own tag, as a pack's class may not take the core's.
    tag: ClassVar[str] = "working_day"


def _with_blocks(telescope: TypeBlock, camera: TypeBlock) -> Pack:
    """The base pack with these two type blocks."""

    return worded(replace(BASE_PACK, types=(telescope, camera)))


def _with_mount_code_extended() -> Pack:
    """The base pack whose telescope anchor, its mount code, has a MUTATE."""

    relations = {
        **TELESCOPE_BLOCK.relations,
        MOUNT_CODE: Rel(MountCode, extended_by=RECODE_TELESCOPE),
    }

    return _with_blocks(
        replace(TELESCOPE_BLOCK, relations=relations), CAMERA_BLOCK
    )


def _with_status_anchored() -> Pack:
    """The base pack whose telescope's status, which moves, is in its anchor."""

    telescope = replace(TELESCOPE_BLOCK, anchor=(MOUNT_CODE, CONDITION))

    return _with_blocks(telescope, CAMERA_BLOCK)


def _with_working_day_extended() -> Pack:
    """The base pack whose install day, a `WorkingDay`, has a MUTATE."""

    rel = Rel(WorkingDay, extended_by=RESCHEDULE_TELESCOPE)
    days = Range(WorkingDay, Decimal(-7), Decimal(-1), Decimal(1))

    return drawing_a_telescope_relation(INSTALLED_ON, rel, days)


def _with_optics_extended(provenance: Provenance) -> Pack:
    """The base pack whose camera optics, derived so, has a MUTATE."""

    relations = {
        **CAMERA_BLOCK.relations,
        OPTICS: Rel(LensKind, askable=True, extended_by=REFIT_CAMERA),
    }
    init = replace(ATTACH, provenance={**ATTACH.provenance, OPTICS: provenance})
    camera = replace(CAMERA_BLOCK, relations=relations, inits=(init,))

    return _with_blocks(TELESCOPE_BLOCK, camera)


# Per mistake, a pack holding it, the check it fails, and the names failing.
BROKEN_PACKS = [
    pytest.param(
        _with_mount_code_extended(),
        Check.NO_WRITER_ON_ANCHOR,
        (TELESCOPE, MOUNT_CODE),
        id="mutate-on-an-anchor-part",
    ),
    pytest.param(
        _with_status_anchored(),
        Check.NO_WRITER_ON_ANCHOR,
        (TELESCOPE, CONDITION),
        id="moves-on-a-status-in-the-anchor",
    ),
    pytest.param(
        _with_optics_extended(ATTACH.provenance[OPTICS]),
        Check.NO_WRITER_ON_DERIVED,
        (CAMERA, OPTICS),
        id="mutate-on-a-copied-relation",
    ),
    pytest.param(
        _with_optics_extended(ByType(MOUNTED_ON, {TELESCOPE: REFRACTOR})),
        Check.NO_WRITER_ON_DERIVED,
        (CAMERA, OPTICS),
        id="mutate-on-a-relation-chosen-by-type",
    ),
    pytest.param(
        drawing_the_install_day(INSTALL_DAYS, extended_by=RESCHEDULE_TELESCOPE),
        Check.NO_WRITER_ON_DAY_OFFSET,
        (TELESCOPE, INSTALLED_ON),
        id="mutate-on-a-day-offset-relation",
    ),
    pytest.param(
        _with_working_day_extended(),
        Check.NO_WRITER_ON_DAY_OFFSET,
        (TELESCOPE, INSTALLED_ON),
        id="mutate-on-a-day-offset-subclass-relation",
    ),
]


@pytest.mark.parametrize(("pack", "check", "names"), BROKEN_PACKS)
def test_a_wrongly_extended_relation_fails_only_its_check(
    pack: Pack, check: Check, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {check}
    assert failure.names == names


def test_a_status_in_the_anchor_with_no_moves_loads() -> None:
    telescope = replace(
        TELESCOPE_BLOCK,
        anchor=(MOUNT_CODE, CONDITION),
        # A nameable type needs zones on every anchor part, which the
        # condition lacks.
        nameable=False,
        status_moves=(),
    )

    load(_with_blocks(telescope, CAMERA_BLOCK))


def test_a_derived_status_with_moves_fails_only_the_recipe_check() -> None:
    # The camera's optics becomes a status a move extends, while its INIT
    # still copies it: the recipe check owns that, so it is reported once.
    refit = Move(REFIT_CAMERA, from_=(REFRACTOR,), to=REFLECTOR)
    camera = replace(
        CAMERA_BLOCK,
        status=OPTICS,
        status_moves=(refit,),
        inits=(replace(ATTACH, entry=REFRACTOR),),
    )

    error = load_error(_with_blocks(TELESCOPE_BLOCK, camera))

    (failure,) = error.failures
    assert error.checks == {Check.ONE_RECIPE_PER_RELATION}
    assert failure.names == (ATTACH_CAMERA, OPTICS)
