from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from mbench.core.values.samplers import Block, ByValue, Choice, Range, Step
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Fixed, Pack, Provenance, Rel, Sampled
from mbench.packs.loader import load
from mbench.packs.spec import Copy
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MIRROR_SIZE,
    MOUNTED_ON,
    OPTICS,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.samplers import (
    FOCAL_LENGTH,
    FOCAL_LENGTHS,
    REFIT_TELESCOPE,
    REFOCUS,
    with_init_sampler,
    with_step_sampler,
)
from tests.packs.base.values import (
    EXTREME,
    GIANT,
    HIGH,
    LARGE,
    LOW,
    REFLECTOR,
    REFRACTOR,
    SMALL,
    FocalLength,
)
from tests.packs.base.wording import worded


class _Aperture(FocalLength):
    """How wide a telescope opens, in millimetres: decimal, not a length."""

    tag = "aperture"


def _mm(length: int) -> FocalLength:
    """A focal length of so many millimetres."""

    return FocalLength(Decimal(length))


def _lengths(low: int, high: int, step: int) -> Range[FocalLength]:
    """The focal lengths from low to high, so many millimetres apart."""

    return Range(FocalLength, Decimal(low), Decimal(high), Decimal(step))


def _refocus(within: Range[FocalLength]) -> Step[FocalLength]:
    """A move of one point of the range."""

    return Step(within, within.step, within.step)


def _stepped(provenance: Provenance, step: Block[Any]) -> Pack:
    """The base pack whose telescope starts a focal length so, steps it so.

    A sampled focal length is drawn last, so its sampler may read any
    relation the INIT draws; `_first` gives it its sampler.
    """

    (install,) = TELESCOPE_BLOCK.inits
    telescope = replace(
        TELESCOPE_BLOCK,
        relations={
            **TELESCOPE_BLOCK.relations,
            FOCAL_LENGTH: Rel(FocalLength, extended_by=REFIT_TELESCOPE),
        },
        inits=(
            replace(
                install,
                provenance={**install.provenance, FOCAL_LENGTH: provenance},
            ),
        ),
    )
    pack = worded(replace(BASE_PACK, types=(telescope, CAMERA_BLOCK)))

    return with_step_sampler(TELESCOPE, FOCAL_LENGTH, step, pack=pack)


def _first(sampler: Block[Any], step: Block[Any]) -> Pack:
    """The pack whose focal length is drawn first by this sampler."""

    pack = _stepped(Sampled(), step)

    return with_init_sampler(
        INSTALL_TELESCOPE, FOCAL_LENGTH, sampler, pack=pack
    )


def _camera_stepped(
    provenance: Provenance, first: Block[Any], step: Block[Any]
) -> Pack:
    """The pack whose camera starts a focal length so, then steps it so."""

    camera = replace(
        CAMERA_BLOCK,
        relations={
            **CAMERA_BLOCK.relations,
            FOCAL_LENGTH: Rel(FocalLength, extended_by=REFIT_CAMERA),
        },
        inits=tuple(
            replace(
                init, provenance={**init.provenance, FOCAL_LENGTH: provenance}
            )
            for init in CAMERA_BLOCK.inits
        ),
    )
    # The telescope's focal length starts and steps on its own points.
    telescope = _stepped(Fixed(_mm(700)), REFOCUS)
    pack = worded(replace(telescope, types=(telescope.types[0], camera)))
    pack = with_step_sampler(CAMERA, FOCAL_LENGTH, step, pack=pack)

    return with_init_sampler(ATTACH_CAMERA, FOCAL_LENGTH, first, pack=pack)


REFIT_CAMERA = "REFIT_CAMERA"


SMALL_LENGTHS = _lengths(600, 900, 100)
LARGE_LENGTHS = _lengths(1000, 1500, 100)
GIANT_LENGTHS = _lengths(2000, 3000, 500)

# The mirror is drawn from the pool, so each of its sizes can be met.
REFOCUS_BY_MIRROR: ByValue[FocalLength] = ByValue(
    MIRROR_SIZE,
    {
        SMALL: _refocus(SMALL_LENGTHS),
        LARGE: _refocus(LARGE_LENGTHS),
        GIANT: _refocus(GIANT_LENGTHS),
    },
)
FIRST_BY_MIRROR: dict[Any, Block[FocalLength]] = {
    SMALL: SMALL_LENGTHS,
    LARGE: Choice((_mm(1000), _mm(1200))),
    GIANT: GIANT_LENGTHS,
}

# Per mistake, a pack holding it and the names it breaks.
BROKEN_PACKS = [
    pytest.param(
        # A first value of 37 steps off the points 0, 5, ... 50, and one
        # of 80 can't move at all.
        _first(_lengths(0, 100, 1), _refocus(_lengths(0, 50, 5))),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE),
        id="range-off-the-points-and-past-the-end",
    ),
    pytest.param(
        _stepped(Fixed(_mm(650)), REFOCUS),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE, str(_mm(650))),
        id="fixed-value-off-the-points",
    ),
    pytest.param(
        _first(Choice((_mm(600), _mm(950))), REFOCUS),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE, str(_mm(950))),
        id="choice-option-off-the-points",
    ),
    pytest.param(
        _first(_lengths(650, 850, 100), REFOCUS),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE),
        id="range-low-not-a-point",
    ),
    pytest.param(
        _first(_lengths(600, 900, 50), REFOCUS),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE),
        id="range-step-not-a-multiple",
    ),
    pytest.param(
        _first(_lengths(600, 1000, 100), REFOCUS),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE),
        id="range-past-the-end",
    ),
    pytest.param(
        _first(
            Range(_Aperture, Decimal(600), Decimal(900), Decimal(100)),
            REFOCUS,
        ),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE),
        id="range-of-another-class",
    ),
    pytest.param(
        # A small mirror's first lengths are met by a large mirror's step.
        _first(
            ByValue(
                MIRROR_SIZE,
                {**FIRST_BY_MIRROR, LARGE: SMALL_LENGTHS},
            ),
            REFOCUS_BY_MIRROR,
        ),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE, str(LARGE)),
        id="by-value-range-under-the-wrong-branch",
    ),
    pytest.param(
        # Whatever the mirror, the length starts at 600, which only a small
        # mirror's step has.
        _first(Choice((_mm(600),)), REFOCUS_BY_MIRROR),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE, str(_mm(600))),
        id="choice-meets-every-branch-of-a-step-by-value",
    ),
    pytest.param(
        # The first lengths go by magnification, the step by mirror, so
        # every first length meets every mirror's step; a giant's is off.
        _first(
            ByValue(
                MAGNIFICATION,
                dict.fromkeys((LOW, HIGH, EXTREME), SMALL_LENGTHS),
            ),
            ByValue(
                MIRROR_SIZE,
                {
                    SMALL: _refocus(SMALL_LENGTHS),
                    LARGE: _refocus(SMALL_LENGTHS),
                    GIANT: _refocus(LARGE_LENGTHS),
                },
            ),
        ),
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE, str(GIANT)),
        id="by-value-on-another-relation-meets-every-step-branch",
    ),
    pytest.param(
        # The copied optics may be either lens kind, so 600 meets the
        # refractor's step too, whose points start at 1000.
        _camera_stepped(
            Sampled(),
            Choice((_mm(600),)),
            ByValue(
                OPTICS,
                {
                    REFLECTOR: _refocus(SMALL_LENGTHS),
                    REFRACTOR: _refocus(LARGE_LENGTHS),
                },
            ),
        ),
        (CAMERA, FOCAL_LENGTH, ATTACH_CAMERA, str(_mm(600))),
        id="choice-meets-every-branch-a-copied-read-names",
    ),
]

PASSING_PACKS = [
    pytest.param(_stepped(Fixed(_mm(700)), REFOCUS), id="fixed-on-a-point"),
    pytest.param(
        _first(Choice((_mm(600), _mm(900))), REFOCUS),
        id="choice-on-points",
    ),
    pytest.param(
        _first(_lengths(600, 800, 200), REFOCUS),
        id="range-inside-with-a-coarser-aligned-step",
    ),
    pytest.param(
        _first(ByValue(MIRROR_SIZE, FIRST_BY_MIRROR), REFOCUS_BY_MIRROR),
        id="by-value-pairs-each-branch-with-its-own",
    ),
    pytest.param(
        # The finder lens is fixed a reflector, so the refractor branch,
        # off every step range, is never drawn.
        _first(
            ByValue(
                FINDER_LENS,
                {
                    REFLECTOR: Choice((_mm(1000), _mm(2000))),
                    REFRACTOR: Choice((_mm(5),)),
                },
            ),
            ByValue(
                MIRROR_SIZE,
                dict.fromkeys(
                    (SMALL, LARGE, GIANT), _refocus(_lengths(1000, 2000, 100))
                ),
            ),
        ),
        id="by-value-on-a-fixed-relation-takes-its-branch",
    ),
    pytest.param(
        _first(FOCAL_LENGTHS, Choice((_mm(650),))),
        id="a-choice-step-sampler-is-not-checked",
    ),
]


@pytest.mark.parametrize(("pack", "names"), BROKEN_PACKS)
def test_a_first_value_off_its_step_range_fails(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.FIRST_VALUE_ON_STEP_RANGE}
    assert failure.names == names


@pytest.mark.parametrize("pack", PASSING_PACKS)
def test_a_first_value_on_its_step_range_loads(pack: Pack) -> None:
    load(pack)


def test_a_step_by_value_reading_an_extended_relation_fails_once() -> None:
    # The magnification is extended, and the first length 650 is off every
    # branch's points.
    pack = _first(
        Choice((_mm(650),)),
        ByValue(MAGNIFICATION, dict.fromkeys((LOW, HIGH, EXTREME), REFOCUS)),
    )

    (failure,) = load_error(pack).failures
    assert failure.check is Check.BRANCH_FOR_EVERY_VALUE
    assert failure.names == (TELESCOPE, FOCAL_LENGTH, MAGNIFICATION)


def test_a_step_by_value_with_a_missing_branch_is_not_reported_again() -> None:
    pack = _first(
        Choice((_mm(650),)),
        ByValue(MIRROR_SIZE, {SMALL: REFOCUS, LARGE: REFOCUS}),
    )

    (failure,) = load_error(pack).failures
    assert failure.check is Check.BRANCH_FOR_EVERY_VALUE
    assert failure.names == (TELESCOPE, FOCAL_LENGTH, MIRROR_SIZE, str(GIANT))


def test_each_value_off_the_points_is_its_own_failure() -> None:
    error = load_error(_first(Choice((_mm(650), _mm(600), _mm(750))), REFOCUS))

    assert sorted(failure.names for failure in error.failures) == sorted(
        (TELESCOPE, FOCAL_LENGTH, INSTALL_TELESCOPE, str(_mm(length)))
        for length in (650, 750)
    )


def test_a_first_by_value_missing_a_branch_is_not_reported_again() -> None:
    # The small mirror's 650 is off the points, but the giant mirror has no
    # branch.
    pack = _first(
        ByValue(
            MIRROR_SIZE,
            {SMALL: Choice((_mm(650),)), LARGE: Choice((_mm(700),))},
        ),
        REFOCUS,
    )

    (failure,) = load_error(pack).failures
    assert failure.check is Check.BRANCH_FOR_EVERY_VALUE


def test_a_derived_first_value_is_not_checked() -> None:
    # The copied focal length also keeps a sampler, off the points; the
    # recipes' and the derived relations' checks own both mistakes.
    pack = _camera_stepped(
        Copy(MOUNTED_ON, FOCAL_LENGTH), Choice((_mm(650),)), REFOCUS
    )

    assert Check.FIRST_VALUE_ON_STEP_RANGE not in load_error(pack).checks
