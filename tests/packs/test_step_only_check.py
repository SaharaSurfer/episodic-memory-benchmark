import pytest

from mbench.core.values.samplers import Block, ByValue, Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack, Rel
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    FINDER_LENS,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    FOCAL_LENGTH,
    FOCAL_LENGTHS,
    MAGNIFICATIONS_BY_FOCAL_LENGTH,
    REFOCUS,
    drawing_a_telescope_relation,
    refocused_by,
    with_init_sampler,
)
from tests.packs.base.values import REFLECTOR, REFRACTOR, FocalLength

SHORTEST = Choice((FOCAL_LENGTHS.at(0),))


def _first_focal_length_by(sampler: Block[FocalLength]) -> Pack:
    """The base pack whose telescope draws its first focal length so."""

    return drawing_a_telescope_relation(FOCAL_LENGTH, Rel(FocalLength), sampler)


def _by_lens(
    reflector: Block[FocalLength], refractor: Block[FocalLength]
) -> Block[FocalLength]:
    """A focal length by the finder lens, both lens kinds branched."""

    return ByValue(FINDER_LENS, {REFLECTOR: reflector, REFRACTOR: refractor})


# Per mistake, a pack holding it and the sampler's key: its INIT or, for a
# step sampler, its type, then its relation.
BROKEN_PACKS = [
    pytest.param(
        _first_focal_length_by(REFOCUS),
        (INSTALL_TELESCOPE, FOCAL_LENGTH),
        id="first-value-sampler-is-a-step",
    ),
    pytest.param(
        _first_focal_length_by(_by_lens(REFOCUS, SHORTEST)),
        (INSTALL_TELESCOPE, FOCAL_LENGTH),
        id="first-value-by-value-with-a-step-branch",
    ),
    pytest.param(
        refocused_by(FOCAL_LENGTHS),
        (TELESCOPE, FOCAL_LENGTH),
        id="step-sampler-is-a-range",
    ),
    pytest.param(
        refocused_by(_by_lens(REFOCUS, FOCAL_LENGTHS)),
        (TELESCOPE, FOCAL_LENGTH),
        id="step-by-value-with-a-range-branch",
    ),
    pytest.param(
        refocused_by(_by_lens(REFOCUS, _by_lens(REFOCUS, FOCAL_LENGTHS))),
        (TELESCOPE, FOCAL_LENGTH),
        id="step-nested-by-value-with-a-range-branch",
    ),
    pytest.param(
        # `BRANCH_FOR_EVERY_VALUE` skips the magnification's read: the
        # mistake is the `Step` drawing a first value.
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            MAGNIFICATIONS_BY_FOCAL_LENGTH,
            pack=_first_focal_length_by(REFOCUS),
        ),
        (INSTALL_TELESCOPE, FOCAL_LENGTH),
        id="reads-a-relation-drawn-by-a-step",
    ),
]

PASSING_PACKS = [
    pytest.param(refocused_by(REFOCUS), id="step-sampler-is-a-step"),
    pytest.param(
        refocused_by(_by_lens(REFOCUS, REFOCUS)),
        id="step-by-value-of-steps",
    ),
    pytest.param(
        _first_focal_length_by(FOCAL_LENGTHS),
        id="first-value-sampler-is-a-range",
    ),
]


@pytest.mark.parametrize(("pack", "names"), BROKEN_PACKS)
def test_a_step_outside_a_step_sampler_or_a_bare_range_in_one_fails(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.STEP_ONLY_IN_STEP_SAMPLERS}
    assert failure.names == names


def test_a_sampler_breaking_the_rule_in_several_leaves_fails_once() -> None:
    pack = _first_focal_length_by(_by_lens(REFOCUS, _by_lens(REFOCUS, REFOCUS)))

    (failure,) = load_error(pack).failures
    assert failure.names == (INSTALL_TELESCOPE, FOCAL_LENGTH)


def test_a_read_of_a_range_and_a_step_fails_both_checks() -> None:
    pack = with_init_sampler(
        INSTALL_TELESCOPE,
        MAGNIFICATION,
        MAGNIFICATIONS_BY_FOCAL_LENGTH,
        pack=_first_focal_length_by(_by_lens(FOCAL_LENGTHS, REFOCUS)),
    )

    error = load_error(pack)

    assert {(f.check, f.names) for f in error.failures} == {
        (
            Check.BRANCH_FOR_EVERY_VALUE,
            (INSTALL_TELESCOPE, MAGNIFICATION, FOCAL_LENGTH),
        ),
        (Check.STEP_ONLY_IN_STEP_SAMPLERS, (INSTALL_TELESCOPE, FOCAL_LENGTH)),
    }


@pytest.mark.parametrize("pack", PASSING_PACKS)
def test_a_step_only_in_step_samplers_loads(pack: Pack) -> None:
    load(pack)
