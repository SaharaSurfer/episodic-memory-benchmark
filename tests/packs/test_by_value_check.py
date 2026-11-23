from dataclasses import replace
from decimal import Decimal

import pytest

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import ByValue, Choice, Range, Sampler, Step
from mbench.packs.checks import Check
from mbench.packs.declared import Pack, Rel, Sampled
from mbench.packs.loader import load
from mbench.packs.spec import ByType
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    CAMERA_MODELS,
    CONDITION,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MAGNIFICATIONS,
    MIRROR_SIZE,
    MIRROR_SIZES,
    MODEL,
    MOUNT_CODE,
    MOUNTED_ON,
    OPTICS,
    RETIRE_TELESCOPE,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.samplers import (
    EVERY_INSTALL_DAY,
    INSTALL_DAYS,
    INSTALLED_ON,
    drawing_a_telescope_relation,
    drawing_the_install_day,
    with_init_sampler,
    with_step_sampler,
)
from tests.packs.base.values import (
    EAST,
    EXTREME,
    GIANT,
    HIGH,
    LARGE,
    LOW,
    NORTH,
    OBSERVING,
    REFLECTOR,
    REFRACTOR,
    REPAIRING,
    RETIRED,
    SMALL,
    SOUTH,
    FocalLength,
    Magnification,
)
from tests.packs.base.wording import worded

NO_SUCH_POOL = "no_such_pool"
FOCAL_LENGTH = "focalLength"
REFIT_TELESCOPE = "REFIT_TELESCOPE"
FOCAL_LENGTHS = Range(FocalLength, Decimal(600), Decimal(900), Decimal(100))
EVERY_FOCAL_LENGTH = tuple(map(FOCAL_LENGTHS.at, range(FOCAL_LENGTHS.size())))
ZOOM = "zoom"
REZOOM_CAMERA = "REZOOM_CAMERA"
ATTACH_SPARE_CAMERA = "ATTACH_SPARE_CAMERA"


def _magnification_by(read: str, *values: ValueClass) -> Pack:
    """The base pack whose magnification reads a relation, by these values."""

    return with_init_sampler(
        INSTALL_TELESCOPE,
        MAGNIFICATION,
        ByValue(read, dict.fromkeys(values, MAGNIFICATIONS)),
    )


def _step_by(read: str, *values: ValueClass, pack: Pack = BASE_PACK) -> Pack:
    """The pack whose next magnification reads a relation, by these values."""

    return with_step_sampler(
        TELESCOPE,
        MAGNIFICATION,
        ByValue(read, dict.fromkeys(values, MAGNIFICATIONS)),
        pack=pack,
    )


def _retiring_only() -> Pack:
    """The base pack whose telescope's one move retires it."""

    moves = tuple(
        move
        for move in TELESCOPE_BLOCK.status_moves
        if move.name == RETIRE_TELESCOPE
    )
    telescope = replace(TELESCOPE_BLOCK, status_moves=moves)

    return worded(replace(BASE_PACK, types=(telescope, CAMERA_BLOCK)))


def _rezoomed_by_optics(*optics: ValueClass) -> Pack:
    """The base pack with a spare camera, its zoom stepped by its optics.

    The base camera copies its optics, and the spare one takes a reflector's
    by `ByType`.
    """

    (attach,) = CAMERA_BLOCK.inits
    attach = replace(attach, provenance={**attach.provenance, ZOOM: Sampled()})
    spare = replace(
        attach,
        name=ATTACH_SPARE_CAMERA,
        provenance={
            **attach.provenance,
            OPTICS: ByType(MOUNTED_ON, {TELESCOPE: REFLECTOR}),
        },
    )
    camera = replace(
        CAMERA_BLOCK,
        relations={
            **CAMERA_BLOCK.relations,
            ZOOM: Rel(Magnification, extended_by=REZOOM_CAMERA),
        },
        inits=(attach, spare),
    )
    values = BASE_PACK.values
    init_samplers = {
        **values.init_samplers,
        (attach.name, ZOOM): MAGNIFICATIONS,
        (spare.name, MODEL): CAMERA_MODELS,
        (spare.name, ZOOM): MAGNIFICATIONS,
    }
    pack = worded(
        replace(
            BASE_PACK,
            types=(TELESCOPE_BLOCK, camera),
            values=replace(values, init_samplers=init_samplers),
        )
    )

    return with_step_sampler(
        CAMERA,
        ZOOM,
        ByValue(OPTICS, dict.fromkeys(optics, MAGNIFICATIONS)),
        pack=pack,
    )


# Annotated, as a branch beside a plain `Choice` needs a common type. The
# mirror is drawn from a pool, and the giant one has no branch.
MAGNIFICATIONS_BY_SMALL_MIRRORS: Sampler[Magnification] = ByValue(
    MIRROR_SIZE, {SMALL: MAGNIFICATIONS, LARGE: MAGNIFICATIONS}
)

# Even with a branch for every day, a read of a `Range` is refused.
MAGNIFICATIONS_BY_INSTALL_DAY = ByValue(
    INSTALLED_ON, dict.fromkeys(EVERY_INSTALL_DAY, MAGNIFICATIONS)
)

# Every focal length has a branch, but a `Step` draws or changes it.
MAGNIFICATIONS_BY_FOCAL_LENGTH = ByValue(
    FOCAL_LENGTH,
    dict.fromkeys(EVERY_FOCAL_LENGTH, MAGNIFICATIONS),
)

# The mirror size of each finder lens, so only small and large are drawn.
MIRRORS_BY_FINDER = ByValue(
    FINDER_LENS, {REFLECTOR: Choice((SMALL,)), REFRACTOR: Choice((LARGE,))}
)
DRAWS_MIRRORS_BY_FINDER = with_init_sampler(
    INSTALL_TELESCOPE, MIRROR_SIZE, MIRRORS_BY_FINDER
)

# The INIT draws only a low magnification, and the step from it a high one.
STEPS_ONLY_TO_HIGH = with_step_sampler(
    TELESCOPE,
    MAGNIFICATION,
    ByValue(MAGNIFICATION, {LOW: Choice((LOW, HIGH))}),
    pack=with_init_sampler(INSTALL_TELESCOPE, MAGNIFICATION, Choice((LOW,))),
)

# The focal length is drawn by a plain `Choice` but changed by a `Step`.
REFOCUSED_BY_A_STEP = with_step_sampler(
    TELESCOPE,
    FOCAL_LENGTH,
    Step(FOCAL_LENGTHS, Decimal(100), Decimal(100)),
    pack=drawing_a_telescope_relation(
        FOCAL_LENGTH,
        Rel(FocalLength, extended_by=REFIT_TELESCOPE),
        Choice((FOCAL_LENGTHS.at(0),)),
    ),
)

# Per mistake, a pack holding it and the names it breaks: the sampler's key
# (its INIT or, for a step sampler, its type, then its relation) and the
# relation its `ByValue` reads, then the value with no branch, if the
# mistake is a missing branch and not a read of a `Range` or `Step`.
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
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            MAGNIFICATIONS_BY_INSTALL_DAY,
            pack=drawing_the_install_day(INSTALL_DAYS),
        ),
        (INSTALL_TELESCOPE, MAGNIFICATION, INSTALLED_ON),
        id="reads-a-relation-drawn-by-a-range",
    ),
    pytest.param(
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            MAGNIFICATIONS_BY_INSTALL_DAY,
            pack=drawing_the_install_day(
                ByValue(FINDER_LENS, {REFLECTOR: INSTALL_DAYS})
            ),
        ),
        (INSTALL_TELESCOPE, MAGNIFICATION, INSTALLED_ON),
        id="reads-a-relation-drawn-by-a-range-in-a-branch",
    ),
    pytest.param(
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            MAGNIFICATIONS_BY_FOCAL_LENGTH,
            pack=drawing_a_telescope_relation(
                FOCAL_LENGTH,
                Rel(FocalLength),
                Step(FOCAL_LENGTHS, Decimal(100), Decimal(100)),
            ),
        ),
        (INSTALL_TELESCOPE, MAGNIFICATION, FOCAL_LENGTH),
        id="reads-a-relation-drawn-by-a-step",
    ),
    pytest.param(
        _step_by(MOUNT_CODE, NORTH, SOUTH),
        (TELESCOPE, MAGNIFICATION, MOUNT_CODE, str(EAST)),
        id="step-no-branch-for-a-value-an-init-draws",
    ),
    pytest.param(
        _step_by(LENS_KIND, REFLECTOR),
        (TELESCOPE, MAGNIFICATION, LENS_KIND, str(REFRACTOR)),
        id="step-no-branch-for-a-fixed-value",
    ),
    pytest.param(
        # No move reaches an observing telescope, only the INIT's entry.
        _step_by(CONDITION, RETIRED, pack=_retiring_only()),
        (TELESCOPE, MAGNIFICATION, CONDITION, str(OBSERVING)),
        id="step-no-branch-for-the-entry-status",
    ),
    pytest.param(
        _step_by(CONDITION, OBSERVING, REPAIRING),
        (TELESCOPE, MAGNIFICATION, CONDITION, str(RETIRED)),
        id="step-no-branch-for-a-status-a-move-reaches",
    ),
    pytest.param(
        # The copied optics add nothing, the spare camera's `ByType` still
        # sets a reflector.
        _rezoomed_by_optics(REFRACTOR),
        (CAMERA, ZOOM, OPTICS, str(REFLECTOR)),
        id="step-no-branch-for-a-by-type-value",
    ),
    pytest.param(
        STEPS_ONLY_TO_HIGH,
        (TELESCOPE, MAGNIFICATION, MAGNIFICATION, str(HIGH)),
        id="step-no-branch-for-a-value-only-its-own-step-reaches",
    ),
    pytest.param(
        with_step_sampler(
            TELESCOPE,
            MAGNIFICATION,
            MAGNIFICATIONS_BY_INSTALL_DAY,
            pack=drawing_the_install_day(INSTALL_DAYS),
        ),
        (TELESCOPE, MAGNIFICATION, INSTALLED_ON),
        id="step-reads-a-relation-an-init-draws-by-a-range",
    ),
    pytest.param(
        with_step_sampler(
            TELESCOPE,
            MAGNIFICATION,
            MAGNIFICATIONS_BY_FOCAL_LENGTH,
            pack=REFOCUSED_BY_A_STEP,
        ),
        (TELESCOPE, MAGNIFICATION, FOCAL_LENGTH),
        id="step-reads-a-relation-stepped-by-a-step",
    ),
]

# The mirror is drawn only small or large, so no giant branch is needed.
COVERS_WHAT_A_NESTED_BY_VALUE_DRAWS = with_init_sampler(
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    ByValue(MIRROR_SIZE, {SMALL: MAGNIFICATIONS, LARGE: Choice((LOW,))}),
    pack=DRAWS_MIRRORS_BY_FINDER,
)

# The INIT draws only small mirrors. A step sampler may reach a large one,
# but no MUTATE extends the mirror, so it never runs.
IGNORES_A_STEP_NO_MUTATE_RUNS = _step_by(
    MIRROR_SIZE,
    SMALL,
    pack=with_step_sampler(
        TELESCOPE,
        MIRROR_SIZE,
        Choice((LARGE,)),
        pack=with_init_sampler(
            INSTALL_TELESCOPE, MIRROR_SIZE, Choice((SMALL,))
        ),
    ),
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
    pytest.param(
        # No INIT or move reaches a stored telescope.
        _step_by(CONDITION, OBSERVING, REPAIRING, RETIRED),
        id="step-covers-every-status-an-init-or-move-reaches",
    ),
    pytest.param(
        _step_by(MAGNIFICATION, LOW, HIGH, EXTREME),
        id="step-reads-its-own-relation-covering-every-value",
    ),
    pytest.param(
        # Followed, the copy would reach the telescope's refractor.
        _rezoomed_by_optics(REFLECTOR),
        id="step-does-not-follow-a-copy",
    ),
    pytest.param(
        IGNORES_A_STEP_NO_MUTATE_RUNS, id="step-ignores-a-step-no-mutate-runs"
    ),
]

# A mirror or mount code drawn from a bad pool, which a `ByValue`, first or
# step, reads. The pool's check refuses it, and a `ByValue` takes nothing
# from it.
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
    pytest.param(
        _step_by(
            MIRROR_SIZE,
            SMALL,
            pack=with_init_sampler(
                INSTALL_TELESCOPE, MIRROR_SIZE, Choice(NO_SUCH_POOL)
            ),
        ),
        id="step-reads-a-relation-drawn-from-a-missing-pool",
    ),
    pytest.param(
        _step_by(
            MOUNT_CODE,
            NORTH,
            SOUTH,
            pack=with_init_sampler(
                INSTALL_TELESCOPE, MOUNT_CODE, Choice(MIRROR_SIZES)
            ),
        ),
        id="step-reads-a-relation-drawn-from-a-pool-of-another-class",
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
