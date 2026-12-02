from dataclasses import dataclass, replace
from typing import ClassVar

import pytest

from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack, Rel
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA_BLOCK,
    MODEL,
    TELESCOPE_BLOCK,
)
from tests.packs.base.values import (
    CameraModel,
    Condition,
    LensKind,
    Magnification,
    MirrorSize,
    MountCode,
)
from tests.testpack.pack import DEPOSIT_ACCOUNT, LOADED_PACK
from tests.testpack.values import InterestRate, MonetaryAmount


@dataclass(frozen=True)
class LensKindTagged(CameraModel):
    """A camera model carrying the lens kind's tag."""

    tag: ClassVar[str] = LensKind.tag


@dataclass(frozen=True)
class DayOffsetTagged(CameraModel):
    """A camera model carrying the tag of the core's day offset."""

    tag: ClassVar[str] = DayOffset.tag


@dataclass(frozen=True)
class ContestedTagged(CameraModel):
    """A camera model carrying the tag of the core's conflict."""

    tag: ClassVar[str] = Contested.tag


def _with_camera_model_of(cls: type[CameraModel]) -> Pack:
    """The base pack whose camera model, with its sampler, is of the class."""

    relations = {**CAMERA_BLOCK.relations, MODEL: Rel(cls)}
    camera = replace(CAMERA_BLOCK, relations=relations)
    init_samplers = {
        **BASE_PACK.values.init_samplers,
        (ATTACH_CAMERA, MODEL): Choice((cls("pinhole"), cls("reflex"))),
    }

    return replace(
        BASE_PACK,
        types=(TELESCOPE_BLOCK, camera),
        values=replace(BASE_PACK.values, init_samplers=init_samplers),
    )


# Per mistake, the class taking a tag, the tag, and the class it is taken
# from, which the failure names first.
CLASHES: list[tuple[type[CameraModel], str, type]] = [
    (LensKindTagged, "lens_kind", LensKind),
    (DayOffsetTagged, "day_offset", DayOffset),
    (ContestedTagged, "contested", Contested),
]


@pytest.mark.parametrize(
    ("cls", "tag", "holder"), CLASHES, ids=[tag for _, tag, _ in CLASHES]
)
def test_a_tag_two_classes_carry_fails_only_its_check_naming_it_and_both(
    cls: type[CameraModel], tag: str, holder: type
) -> None:
    error = load_error(_with_camera_model_of(cls))

    (failure,) = error.failures
    assert error.checks == {Check.DISTINCT_CLASS_TAGS}
    assert failure.names == (tag, holder.__qualname__, cls.__qualname__)


def test_the_loaded_pack_gives_its_value_classes_and_day_offset_by_tag() -> (
    None
):
    # The lens kind is the class of three relations, and one entry.
    expected: list[type[ValueClass]] = [
        MountCode,
        LensKind,
        MirrorSize,
        Magnification,
        Condition,
        CameraModel,
        DayOffset,
    ]

    assert load(BASE_PACK).value_classes == {cls.tag: cls for cls in expected}


def test_a_pack_built_by_hand_with_two_classes_on_one_tag_is_refused() -> None:
    @dataclass(frozen=True)
    class RateTagged(MonetaryAmount):
        tag: ClassVar[str] = InterestRate.tag

    account = replace(
        DEPOSIT_ACCOUNT,
        relations={**DEPOSIT_ACCOUNT.relations, "hasMonthlyFee": RateTagged},
    )
    entity_types = {**LOADED_PACK.entity_types, account.name: account}

    with pytest.raises(ValueError, match="interest_rate.*RateTagged"):
        replace(LOADED_PACK, entity_types=entity_types)
