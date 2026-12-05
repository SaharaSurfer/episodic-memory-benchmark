from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, ClassVar

import pytest

from mbench.core.values.samplers import Block, ByValue, Choice, Range, Step
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Fixed, Init, Pack, Rel, TypeBlock
from mbench.packs.spec import ByType, Pool
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    CONDITION,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MAGNIFICATIONS,
    MIRROR_SIZES,
    MODEL,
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
    drawing_a_telescope_relation,
    refocused_by,
    with_init_sampler,
    with_step_sampler,
)
from tests.packs.base.values import (
    GIANT,
    PINHOLE,
    REFLECTOR,
    REFRACTOR,
    REPAIRING,
    SMALL,
    CameraModel,
    Condition,
    ContestedTagged,
    DayOffsetTagged,
    FocalLength,
    LensKind,
    LensKindTagged,
    Magnification,
    MirrorSize,
)
from tests.packs.base.wording import worded


@dataclass(frozen=True)
class _SpareLensKind(LensKind):
    """A lens kind of a class of its own."""

    tag: ClassVar[str] = "spare_lens_kind"


@dataclass(frozen=True)
class _SpareMirrorSize(MirrorSize):
    """A mirror size of a class of its own."""

    tag: ClassVar[str] = "spare_mirror_size"


@dataclass(frozen=True)
class _SpareMagnification(Magnification):
    """A magnification of a class of its own."""

    tag: ClassVar[str] = "spare_magnification"


@dataclass(frozen=True)
class _SpareCondition(Condition):
    """A condition of a class of its own."""

    tag: ClassVar[str] = "spare_condition"


@dataclass(frozen=True)
class _SpareFocalLength(FocalLength):
    """A focal length of a class of its own."""

    tag: ClassVar[str] = "spare_focal_length"


@dataclass(frozen=True)
class _SpareCameraModel(CameraModel):
    """A camera model of a class of its own."""

    tag: ClassVar[str] = "spare_camera_model"


(INSTALL,) = TELESCOPE_BLOCK.inits


def _with_telescope(telescope: TypeBlock) -> Pack:
    """The base pack with this telescope block."""

    return replace(BASE_PACK, types=(telescope, CAMERA_BLOCK))


def _installing(init: Init) -> Pack:
    """The base pack whose telescope is installed by this INIT."""

    return _with_telescope(replace(TELESCOPE_BLOCK, inits=(init,)))


def _camera_models_with(cls: type[CameraModel]) -> Pack:
    """The base pack whose camera models are drawn with one of this class."""

    return with_init_sampler(
        ATTACH_CAMERA, MODEL, Choice((PINHOLE, cls("reflex")))
    )


def _optics_by_type() -> Pack:
    """The base pack whose camera's optics follow the telescope's type."""

    (init,) = CAMERA_BLOCK.inits
    provenance = {
        **init.provenance,
        OPTICS: ByType(MOUNTED_ON, {TELESCOPE: _SpareLensKind("refractor")}),
    }
    camera = replace(
        CAMERA_BLOCK, inits=(replace(init, provenance=provenance),)
    )

    return replace(BASE_PACK, types=(TELESCOPE_BLOCK, camera))


def _returned_to(to: Condition) -> Pack:
    """The base pack whose telescope comes back from repair to this status."""

    moves = tuple(
        replace(move, to=to) if move.from_ == (REPAIRING,) else move
        for move in TELESCOPE_BLOCK.status_moves
    )

    # The status it reaches is worded, so only the class rule breaks.
    return worded(_with_telescope(replace(TELESCOPE_BLOCK, status_moves=moves)))


def _mirror_pool_with(member: MirrorSize) -> Pack:
    """The base pack whose mirror size pool holds this member."""

    pools = {MIRROR_SIZES: Pool(MirrorSize, (SMALL, member, GIANT))}

    return replace(BASE_PACK, values=replace(BASE_PACK.values, pools=pools))


SPARE_FOCAL_LENGTHS = Range(
    _SpareFocalLength, Decimal(600), Decimal(900), Decimal(100)
)


def _first_focal_lengths(sampler: Block[Any]) -> Pack:
    """The base pack whose focal length starts by this sampler and steps."""

    first = drawing_a_telescope_relation(
        FOCAL_LENGTH, Rel(FocalLength, extended_by=REFIT_TELESCOPE), sampler
    )

    return with_step_sampler(TELESCOPE, FOCAL_LENGTH, REFOCUS, pack=first)


# Per place a pack writes a value literally, a pack writing one of a
# subclass there, and the names its one failure gives.
BROKEN_PACKS = [
    pytest.param(
        _camera_models_with(_SpareCameraModel),
        (CAMERA, MODEL, "_SpareCameraModel"),
        id="choice-list",
    ),
    pytest.param(
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            ByValue(
                FINDER_LENS,
                {
                    REFLECTOR: MAGNIFICATIONS,
                    REFRACTOR: Choice((_SpareMagnification("low"),)),
                },
            ),
        ),
        (TELESCOPE, MAGNIFICATION, "_SpareMagnification"),
        id="by-value-branch",
    ),
    pytest.param(
        _mirror_pool_with(_SpareMirrorSize("large")),
        (MIRROR_SIZES, "_SpareMirrorSize"),
        id="pool-member",
    ),
    pytest.param(
        _installing(
            replace(
                INSTALL,
                provenance={
                    **INSTALL.provenance,
                    LENS_KIND: Fixed(_SpareLensKind("refractor")),
                },
            )
        ),
        (TELESCOPE, LENS_KIND, "_SpareLensKind"),
        id="fixed-value",
    ),
    pytest.param(
        _installing(replace(INSTALL, entry=_SpareCondition("observing"))),
        (TELESCOPE, CONDITION, "_SpareCondition"),
        id="entry-status",
    ),
    pytest.param(
        _optics_by_type(),
        (CAMERA, OPTICS, "_SpareLensKind"),
        id="by-type-value",
    ),
    pytest.param(
        _returned_to(_SpareCondition("observing")),
        (TELESCOPE, CONDITION, "_SpareCondition"),
        id="status-move-to",
    ),
    pytest.param(
        drawing_a_telescope_relation(
            FOCAL_LENGTH, Rel(FocalLength), SPARE_FOCAL_LENGTHS
        ),
        (TELESCOPE, FOCAL_LENGTH, "_SpareFocalLength"),
        id="range-class",
    ),
    pytest.param(
        drawing_a_telescope_relation(
            FOCAL_LENGTH,
            Rel(FocalLength),
            ByValue(
                FINDER_LENS,
                {REFLECTOR: FOCAL_LENGTHS, REFRACTOR: SPARE_FOCAL_LENGTHS},
            ),
        ),
        (TELESCOPE, FOCAL_LENGTH, "_SpareFocalLength"),
        id="by-value-range-class",
    ),
    pytest.param(
        refocused_by(Step(SPARE_FOCAL_LENGTHS, Decimal(100), Decimal(100))),
        (TELESCOPE, FOCAL_LENGTH, "_SpareFocalLength"),
        id="step-class",
    ),
    # A stray first value is never a point of its `Step`'s range, which
    # the first-value check leaves to this one.
    pytest.param(
        _first_focal_lengths(Choice((_SpareFocalLength(Decimal(600)),))),
        (TELESCOPE, FOCAL_LENGTH, "_SpareFocalLength"),
        id="first-value-under-a-step",
    ),
    pytest.param(
        _first_focal_lengths(SPARE_FOCAL_LENGTHS),
        (TELESCOPE, FOCAL_LENGTH, "_SpareFocalLength"),
        id="first-range-under-a-step",
    ),
    # A subclass carrying another class's tag or the core's: a saved one
    # would be read back as a lens kind or a day offset, or not at all.
    pytest.param(
        _camera_models_with(LensKindTagged),
        (CAMERA, MODEL, "LensKindTagged"),
        id="lens-kind-tag",
    ),
    pytest.param(
        _camera_models_with(DayOffsetTagged),
        (CAMERA, MODEL, "DayOffsetTagged"),
        id="day-offset-tag",
    ),
    pytest.param(
        _camera_models_with(ContestedTagged),
        (CAMERA, MODEL, "ContestedTagged"),
        id="contested-tag",
    ),
]


@pytest.mark.parametrize(("pack", "names"), BROKEN_PACKS)
def test_a_value_of_a_subclass_of_its_relations_fails_only_its_check(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.VALUE_OF_EXACTLY_ITS_CLASS}
    assert failure.names == names
