from dataclasses import replace

import pytest

from mbench.core.values.samplers import Block, ByValue, Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA_BLOCK,
    CONDITION,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MAGNIFICATIONS,
    MIRROR_SIZE,
    MODEL,
    MOUNT_CODE,
    MOUNT_CODES,
    OPTICS,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.samplers import with_init_sampler, with_step_sampler
from tests.packs.base.values import (
    EXTREME,
    GIANT,
    HIGH,
    LARGE,
    LOW,
    OBSERVING,
    PINHOLE,
    REFLECTOR,
    REFLEX,
    REFRACTOR,
    SMALL,
    MountCode,
)
from tests.packs.base.wording import worded

REINSTALL_TELESCOPE = "REINSTALL_TELESCOPE"
(INSTALL,) = TELESCOPE_BLOCK.inits

MAGNIFICATIONS_BY_MAGNIFICATION = ByValue(
    MAGNIFICATION,
    {LOW: MAGNIFICATIONS, HIGH: MAGNIFICATIONS, EXTREME: MAGNIFICATIONS},
)
MAGNIFICATIONS_BY_MIRROR = ByValue(
    MIRROR_SIZE,
    {SMALL: MAGNIFICATIONS, LARGE: MAGNIFICATIONS, GIANT: MAGNIFICATIONS},
)
# Annotated, as a branch beside a plain `Choice` needs a common type.
MOUNT_CODES_BY_MIRROR: Block[MountCode] = ByValue(
    MIRROR_SIZE, {SMALL: MOUNT_CODES, LARGE: MOUNT_CODES, GIANT: MOUNT_CODES}
)


def _with_second_telescope_init() -> Pack:
    """The base pack with a second telescope INIT, drawing its mirror last."""

    telescope = replace(
        TELESCOPE_BLOCK,
        inits=(INSTALL, replace(INSTALL, name=REINSTALL_TELESCOPE)),
    )
    init_samplers = {
        **BASE_PACK.values.init_samplers,
        (REINSTALL_TELESCOPE, MOUNT_CODE): MOUNT_CODES,
        (REINSTALL_TELESCOPE, MAGNIFICATION): MAGNIFICATIONS_BY_MIRROR,
        (REINSTALL_TELESCOPE, MIRROR_SIZE): Choice((SMALL, LARGE, GIANT)),
    }

    return worded(
        replace(
            BASE_PACK,
            types=(telescope, CAMERA_BLOCK),
            values=replace(BASE_PACK.values, init_samplers=init_samplers),
        )
    )


# The mirror reads the magnification, which is drawn after it.
READS_A_LATER_RELATION = with_init_sampler(
    INSTALL_TELESCOPE,
    MIRROR_SIZE,
    ByValue(
        MAGNIFICATION,
        {
            LOW: Choice((SMALL,)),
            HIGH: Choice((LARGE,)),
            EXTREME: Choice((GIANT,)),
        },
    ),
)

# A relation is not set until its own sampler has drawn it.
READS_ITS_OWN_RELATION = with_init_sampler(
    INSTALL_TELESCOPE, MAGNIFICATION, MAGNIFICATIONS_BY_MAGNIFICATION
)

# The camera's optics are copied from its telescope, never drawn.
READS_A_DERIVED_RELATION = with_init_sampler(
    ATTACH_CAMERA,
    MODEL,
    ByValue(
        OPTICS, {REFRACTOR: Choice((PINHOLE,)), REFLECTOR: Choice((REFLEX,))}
    ),
)

# The outer read is fixed, so only the branch's read of the mirror, drawn
# later, is wrong.
READS_A_LATER_RELATION_IN_A_BRANCH = with_init_sampler(
    INSTALL_TELESCOPE,
    MOUNT_CODE,
    ByValue(
        LENS_KIND,
        {REFRACTOR: MOUNT_CODES_BY_MIRROR, REFLECTOR: MOUNT_CODES},
    ),
)

# The first INIT draws its mirror before this one reads a mirror, but each
# INIT reads only what it drew itself.
READS_WHAT_ONLY_ANOTHER_INIT_DREW = _with_second_telescope_init()

# A next magnification reading the camera's model, which no telescope has.
STEPS_READING_A_RELATION_THE_TYPE_LACKS = with_step_sampler(
    TELESCOPE,
    MAGNIFICATION,
    ByValue(MODEL, {PINHOLE: MAGNIFICATIONS, REFLEX: MAGNIFICATIONS}),
)

# Per mistake, a pack holding it and the sampler's key (its INIT or, for a
# step sampler, its type, then its relation) and the read it breaks.
BROKEN_PACKS = [
    pytest.param(
        READS_A_LATER_RELATION,
        (INSTALL_TELESCOPE, MIRROR_SIZE, MAGNIFICATION),
        id="reads-a-relation-sampled-later",
    ),
    pytest.param(
        READS_ITS_OWN_RELATION,
        (INSTALL_TELESCOPE, MAGNIFICATION, MAGNIFICATION),
        id="reads-its-own-relation",
    ),
    pytest.param(
        READS_A_DERIVED_RELATION,
        (ATTACH_CAMERA, MODEL, OPTICS),
        id="reads-a-derived-relation",
    ),
    pytest.param(
        READS_A_LATER_RELATION_IN_A_BRANCH,
        (INSTALL_TELESCOPE, MOUNT_CODE, MIRROR_SIZE),
        id="reads-a-later-relation-in-a-nested-by-value",
    ),
    pytest.param(
        READS_WHAT_ONLY_ANOTHER_INIT_DREW,
        (REINSTALL_TELESCOPE, MAGNIFICATION, MIRROR_SIZE),
        id="reads-what-only-another-init-drew",
    ),
    pytest.param(
        STEPS_READING_A_RELATION_THE_TYPE_LACKS,
        (TELESCOPE, MAGNIFICATION, MODEL),
        id="steps-reading-a-relation-its-type-lacks",
    ),
]

# The finder lens is fixed, and fixed values are written before any draw.
READS_A_FIXED_RELATION = with_init_sampler(
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    ByValue(
        FINDER_LENS, {REFLECTOR: MAGNIFICATIONS, REFRACTOR: MAGNIFICATIONS}
    ),
)

# The mirror is drawn first, and the magnification drawn after it reads it.
READS_AN_EARLIER_RELATION = with_init_sampler(
    INSTALL_TELESCOPE, MAGNIFICATION, MAGNIFICATIONS_BY_MIRROR
)

# The entry status is written with the fixed values, before any draw.
READS_THE_ENTRY_STATUS = with_init_sampler(
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    ByValue(CONDITION, {OBSERVING: MAGNIFICATIONS}),
)

# Per read set by the time of the draw, a pack whose sampler reads it. At
# step time every relation of the type is set.
PASSING_PACKS = [
    pytest.param(READS_A_FIXED_RELATION, id="reads-a-fixed-relation"),
    pytest.param(READS_AN_EARLIER_RELATION, id="reads-an-earlier-relation"),
    pytest.param(READS_THE_ENTRY_STATUS, id="reads-the-entry-status"),
    pytest.param(
        with_step_sampler(TELESCOPE, MAGNIFICATION, MAGNIFICATIONS_BY_MIRROR),
        id="steps-reading-another-relation-of-its-type",
    ),
]


@pytest.mark.parametrize(("pack", "names"), BROKEN_PACKS)
def test_a_sampler_reading_what_is_not_yet_set_fails_only_its_check(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.SAMPLER_READS_WHAT_IS_SET}
    assert failure.names == names


@pytest.mark.parametrize("pack", PASSING_PACKS)
def test_a_sampler_reading_what_is_set_by_its_draw_loads(pack: Pack) -> None:
    load(pack)
