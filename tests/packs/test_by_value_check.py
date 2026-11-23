from dataclasses import replace
from decimal import Decimal

import pytest

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import ByValue, Choice, Range, Sampler
from mbench.packs.checks import Check
from mbench.packs.declared import Pack, Rel, Sampled
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA_BLOCK,
    CONDITION,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MAGNIFICATIONS,
    MIRROR_SIZE,
    MIRROR_SIZES,
    MOUNT_CODE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.samplers import with_init_sampler
from tests.packs.base.values import (
    EAST,
    GIANT,
    LARGE,
    LOW,
    NORTH,
    OBSERVING,
    REFLECTOR,
    REFRACTOR,
    REPAIRING,
    SMALL,
    SOUTH,
    Magnification,
)

INSTALLED_ON = "installedOn"
NO_SUCH_POOL = "no_such_pool"
INSTALL_DAYS = Range(DayOffset, Decimal(-7), Decimal(-1), Decimal(1))


def _magnification_by(read: str, *values: ValueClass) -> Pack:
    """The base pack whose magnification reads a relation, by these values."""

    return with_init_sampler(
        INSTALL_TELESCOPE,
        MAGNIFICATION,
        ByValue(read, dict.fromkeys(values, MAGNIFICATIONS)),
    )


def _drawing_the_install_day(sampler: Sampler[DayOffset]) -> Pack:
    """The base pack whose telescope draws its install day by this sampler."""

    (install,) = TELESCOPE_BLOCK.inits
    telescope = replace(
        TELESCOPE_BLOCK,
        relations={**TELESCOPE_BLOCK.relations, INSTALLED_ON: Rel(DayOffset)},
        inits=(
            replace(
                install,
                provenance={**install.provenance, INSTALLED_ON: Sampled()},
            ),
        ),
    )
    # Drawn first, so the magnification may read it.
    init_samplers = {
        (INSTALL_TELESCOPE, INSTALLED_ON): sampler,
        **BASE_PACK.values.init_samplers,
    }

    return replace(
        BASE_PACK,
        types=(telescope, CAMERA_BLOCK),
        values=replace(BASE_PACK.values, init_samplers=init_samplers),
    )


# Annotated, as a branch beside a plain `Choice` needs a common type. The
# mirror is drawn from a pool, and the giant one has no branch.
MAGNIFICATIONS_BY_SMALL_MIRRORS: Sampler[Magnification] = ByValue(
    MIRROR_SIZE, {SMALL: MAGNIFICATIONS, LARGE: MAGNIFICATIONS}
)


def _magnification_by_install_day(day_sampler: Sampler[DayOffset]) -> Pack:
    """The base pack whose magnification reads an install day drawn so."""

    # Even with a branch for every day, a `Range` read is refused.
    return with_init_sampler(
        INSTALL_TELESCOPE,
        MAGNIFICATION,
        ByValue(
            INSTALLED_ON,
            {
                INSTALL_DAYS.at(index): MAGNIFICATIONS
                for index in range(INSTALL_DAYS.size())
            },
        ),
        pack=_drawing_the_install_day(day_sampler),
    )


# The mirror size of each finder lens, so only small and large are drawn.
MIRRORS_BY_FINDER = ByValue(
    FINDER_LENS, {REFLECTOR: Choice((SMALL,)), REFRACTOR: Choice((LARGE,))}
)
DRAWS_MIRRORS_BY_FINDER = with_init_sampler(
    INSTALL_TELESCOPE, MIRROR_SIZE, MIRRORS_BY_FINDER
)

# Per mistake, a pack holding it and the names it breaks: the sampler's key
# and the relation its `ByValue` reads, then the value with no branch, if
# the mistake is a missing branch and not a read of a `Range`.
BROKEN_PACKS = [
    pytest.param(
        _magnification_by(MOUNT_CODE, NORTH, SOUTH),
        (INSTALL_TELESCOPE, MAGNIFICATION, MOUNT_CODE, str(EAST)),
        id="no-branch-for-a-choice-option",
    ),
    pytest.param(
        _magnification_by(MIRROR_SIZE, SMALL, LARGE),
        (INSTALL_TELESCOPE, MAGNIFICATION, MIRROR_SIZE, str(GIANT)),
        id="no-branch-for-a-pool-member",
    ),
    pytest.param(
        _magnification_by(FINDER_LENS, REFRACTOR),
        (INSTALL_TELESCOPE, MAGNIFICATION, FINDER_LENS, str(REFLECTOR)),
        id="no-branch-for-a-fixed-value",
    ),
    pytest.param(
        _magnification_by(CONDITION, REPAIRING),
        (INSTALL_TELESCOPE, MAGNIFICATION, CONDITION, str(OBSERVING)),
        id="no-branch-for-the-entry-status",
    ),
    pytest.param(
        # The nested `ByValue` sits in both branches, and is reported once.
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            ByValue(
                FINDER_LENS,
                {
                    REFLECTOR: MAGNIFICATIONS_BY_SMALL_MIRRORS,
                    REFRACTOR: MAGNIFICATIONS_BY_SMALL_MIRRORS,
                },
            ),
        ),
        (INSTALL_TELESCOPE, MAGNIFICATION, MIRROR_SIZE, str(GIANT)),
        id="no-branch-under-a-nested-by-value",
    ),
    pytest.param(
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            ByValue(MIRROR_SIZE, {SMALL: MAGNIFICATIONS}),
            pack=DRAWS_MIRRORS_BY_FINDER,
        ),
        (INSTALL_TELESCOPE, MAGNIFICATION, MIRROR_SIZE, str(LARGE)),
        id="no-branch-for-a-value-a-nested-by-value-draws",
    ),
    pytest.param(
        _magnification_by_install_day(INSTALL_DAYS),
        (INSTALL_TELESCOPE, MAGNIFICATION, INSTALLED_ON),
        id="reads-a-relation-drawn-by-a-range",
    ),
    pytest.param(
        _magnification_by_install_day(
            ByValue(FINDER_LENS, {REFLECTOR: INSTALL_DAYS})
        ),
        (INSTALL_TELESCOPE, MAGNIFICATION, INSTALLED_ON),
        id="reads-a-relation-drawn-by-a-range-in-a-branch",
    ),
]

# The mirror is drawn only small or large, so no giant branch is needed.
COVERS_WHAT_A_NESTED_BY_VALUE_DRAWS = with_init_sampler(
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    ByValue(MIRROR_SIZE, {SMALL: MAGNIFICATIONS, LARGE: Choice((LOW,))}),
    pack=DRAWS_MIRRORS_BY_FINDER,
)

PASSING_PACKS = [
    pytest.param(
        _magnification_by(MOUNT_CODE, NORTH, SOUTH, EAST),
        id="covers-every-choice-option",
    ),
    pytest.param(
        COVERS_WHAT_A_NESTED_BY_VALUE_DRAWS,
        id="covers-what-a-nested-by-value-draws",
    ),
]

# A mirror drawn from a bad pool, which a `ByValue` reads. The pool's
# check refuses it, and a `ByValue` takes nothing from it.
BAD_POOLS = [
    pytest.param(
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            ByValue(MIRROR_SIZE, {SMALL: MAGNIFICATIONS}),
            pack=with_init_sampler(
                INSTALL_TELESCOPE, MIRROR_SIZE, Choice(NO_SUCH_POOL)
            ),
        ),
        id="reads-a-relation-drawn-from-a-missing-pool",
    ),
    pytest.param(
        # The mount codes drawn from the mirror sizes, read as mount codes.
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            ByValue(
                MOUNT_CODE,
                {NORTH: MAGNIFICATIONS, SOUTH: MAGNIFICATIONS},
            ),
            pack=with_init_sampler(
                INSTALL_TELESCOPE, MOUNT_CODE, Choice(MIRROR_SIZES)
            ),
        ),
        id="reads-a-relation-drawn-from-a-pool-of-another-class",
    ),
]


@pytest.mark.parametrize(("pack", "names"), BROKEN_PACKS)
def test_a_by_value_missing_a_value_or_reading_a_range_fails_only_its_check(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.BRANCH_FOR_EVERY_VALUE}
    assert failure.names == names


def test_each_value_with_no_branch_is_its_own_failure() -> None:
    error = load_error(_magnification_by(MOUNT_CODE, NORTH))

    assert [failure.names for failure in error.failures] == [
        (INSTALL_TELESCOPE, MAGNIFICATION, MOUNT_CODE, str(EAST)),
        (INSTALL_TELESCOPE, MAGNIFICATION, MOUNT_CODE, str(SOUTH)),
    ]


@pytest.mark.parametrize("pack", PASSING_PACKS)
def test_a_by_value_covering_every_value_it_can_meet_loads(pack: Pack) -> None:
    load(pack)


@pytest.mark.parametrize("pack", BAD_POOLS)
def test_a_by_value_reading_a_bad_pool_fails_only_the_pool_check(
    pack: Pack,
) -> None:
    error = load_error(pack)

    assert error.checks == {Check.POOL_OF_THE_RELATIONS_CLASS}
