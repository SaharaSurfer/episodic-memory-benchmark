from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from typing import ClassVar, Self

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import (
    PackValueClass,
    UniquenessScope,
    Zone,
    ZonedValueClass,
)


@dataclass(frozen=True)
class _Word(PackValueClass):
    """A value that is one of its class's listed words."""

    MEMBERS: ClassVar[frozenset[str]]
    payload: str

    def is_valid(self) -> bool:
        """One of the listed words."""

        return self.payload in self.MEMBERS

    def render(self) -> str:
        """The word itself."""

        return self.payload


def _one_character_apart(mine: str, theirs: str) -> Zone:
    """Same for one code, near one character away, far otherwise."""

    if mine == theirs:
        return Zone.SAME

    differing = sum(a != b for a, b in zip(mine, theirs, strict=True))

    return Zone.NEAR if differing == 1 else Zone.FAR


@dataclass(frozen=True)
class MountCode(_Word, ZonedValueClass):
    """The code painted on a telescope's mount."""

    tag: ClassVar[str] = "mount_code"
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"north", "south", "east"})

    def zone(self, other: Self) -> Zone:
        """Same for one code, far for any other: no two codes look alike."""

        return Zone.SAME if self == other else Zone.FAR

    def near(self) -> Iterator[Self]:
        """No code has a lookalike."""

        return iter(())


@dataclass(frozen=True)
class NearMountCode(MountCode):
    """A mount code whose lookalikes are the codes one character away."""

    tag: ClassVar[str] = "near_mount_code"
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"A1", "A2", "B1", "C9"})

    def zone(self, other: Self) -> Zone:
        """Same for one code, near one character away, far otherwise."""

        return _one_character_apart(self.payload, other.payload)

    def near(self) -> Iterator[Self]:
        """Every code one character away."""

        for member in sorted(self.MEMBERS):
            code = type(self)(member)
            if self.zone(code) is Zone.NEAR:
                yield code


@dataclass(frozen=True)
class WideMountCode(NearMountCode):
    """A near mount code from a set wide enough to crowd an anchor's edits."""

    tag: ClassVar[str] = "wide_mount_code"
    # A1 looks like A2, B1 and C1; A2 like B2; B1 like B2 and C1; D8 and D9
    # only like each other.
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        {"A1", "A2", "B1", "B2", "C1", "D8", "D9"}
    )


@dataclass(frozen=True)
class ScopedWideMountCode(WideMountCode):
    """A wide mount code that no two telescopes of a scenario share."""

    tag: ClassVar[str] = "scoped_wide_mount_code"
    scope: ClassVar[UniquenessScope] = UniquenessScope.SCENARIO


@dataclass(frozen=True)
class FarMountCode(NearMountCode):
    """A mount code from nine, zoned as near codes are, none near another."""

    tag: ClassVar[str] = "far_mount_code"
    # Each two differ in both characters.
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        {"A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8", "I9"}
    )


@dataclass(frozen=True)
class LensKind(_Word):
    """How a telescope gathers light."""

    tag: ClassVar[str] = "lens_kind"
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"refractor", "reflector"})


@dataclass(frozen=True)
class MirrorSize(_Word):
    """How wide a telescope's main mirror is."""

    tag: ClassVar[str] = "mirror_size"
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"small", "large", "giant"})


@dataclass(frozen=True)
class Magnification(_Word):
    """How strongly a telescope is set to magnify."""

    tag: ClassVar[str] = "magnification"
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"low", "high", "extreme"})


@dataclass(frozen=True)
class FocalLength(PackValueClass):
    """How long a telescope's focus is, in whole millimetres."""

    tag: ClassVar[str] = "focal_length"
    payload: Decimal

    def is_valid(self) -> bool:
        """A positive whole number."""

        return (
            isinstance(self.payload, Decimal)
            and self.payload.is_finite()
            and self.payload == self.payload.to_integral_value()
            and self.payload > 0
        )

    def render(self) -> str:
        """The length, as "900 mm"."""

        return f"{self.payload} mm"


@dataclass(frozen=True)
class Condition(_Word):
    """Whether a telescope is in use, away for repair, or gone for good."""

    tag: ClassVar[str] = "condition"
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        {"observing", "repairing", "retired", "stored"}
    )


@dataclass(frozen=True)
class CameraModel(_Word):
    """The model of a camera, written on its body."""

    tag: ClassVar[str] = "camera_model"
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"pinhole", "reflex"})

    def render(self) -> str:
        """The model as its body spells it, capitalised: "Pinhole"."""

        return self.payload.capitalize()


@dataclass(frozen=True)
class NamedCameraModel(CameraModel, ZonedValueClass):
    """A camera model a question may name a camera by: none looks alike."""

    tag: ClassVar[str] = "named_camera_model"

    def zone(self, other: Self) -> Zone:
        """Same for one model, far for any other."""

        return Zone.SAME if self == other else Zone.FAR

    def near(self) -> Iterator[Self]:
        """No model has a lookalike."""

        return iter(())


@dataclass(frozen=True)
class NearCameraModel(CameraModel, ZonedValueClass):
    """A camera model a question may name, its lookalikes one character off."""

    tag: ClassVar[str] = "near_camera_model"
    # P1 looks like P2 and R1, and Z9 like none of them.
    MEMBERS: ClassVar[frozenset[str]] = frozenset({"P1", "P2", "R1", "Z9"})

    def zone(self, other: Self) -> Zone:
        """Same for one model, near one character away, far otherwise."""

        return _one_character_apart(self.payload, other.payload)

    def near(self) -> Iterator[Self]:
        """Every model one character away."""

        for member in sorted(self.MEMBERS):
            model = type(self)(member)
            if self.zone(model) is Zone.NEAR:
                yield model


@dataclass(frozen=True)
class ThirdCameraModel(CameraModel):
    """A camera model from a set of three, so three cameras may differ."""

    tag: ClassVar[str] = "third_camera_model"
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        {"pinhole", "reflex", "rangefinder"}
    )


# Camera models carrying another class's tag, or the core's, which a pack
# must never write: a saved one would be read back as another class.


@dataclass(frozen=True)
class LensKindTagged(CameraModel):
    """A camera model carrying the lens kind's tag."""

    tag: ClassVar[str] = LensKind.tag


@dataclass(frozen=True)
class DayOffsetTagged(CameraModel):
    """A camera model carrying the tag of the core's day offset."""

    tag: ClassVar[str] = DayOffset.tag


@dataclass(frozen=True)
class CalendarDateTagged(CameraModel):
    """A camera model carrying the tag of the core's calendar date."""

    tag: ClassVar[str] = CalendarDate.tag


@dataclass(frozen=True)
class ContestedTagged(CameraModel):
    """A camera model carrying the tag of the core's conflict."""

    tag: ClassVar[str] = Contested.tag


@dataclass(frozen=True)
class Serial(_Word):
    """The serial number engraved on a telescope, none shared in a scenario."""

    tag: ClassVar[str] = "serial"
    scope: ClassVar[UniquenessScope] = UniquenessScope.SCENARIO
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        {"S1", "S2", "S3", "S4", "S5"}
    )


NAMED_PINHOLE = NamedCameraModel("pinhole")
NAMED_REFLEX = NamedCameraModel("reflex")
NORTH = MountCode("north")
SOUTH = MountCode("south")
EAST = MountCode("east")
# A1 looks like A2 and B1, and C9 like none of them.
A1 = NearMountCode("A1")
A2 = NearMountCode("A2")
B1 = NearMountCode("B1")
C9 = NearMountCode("C9")
# Which of these look alike: see WideMountCode.
WIDE_A1 = WideMountCode("A1")
WIDE_A2 = WideMountCode("A2")
WIDE_B1 = WideMountCode("B1")
WIDE_B2 = WideMountCode("B2")
WIDE_C1 = WideMountCode("C1")
WIDE_D8 = WideMountCode("D8")
WIDE_D9 = WideMountCode("D9")
SCOPED_A1 = ScopedWideMountCode("A1")
SCOPED_A2 = ScopedWideMountCode("A2")
SCOPED_B1 = ScopedWideMountCode("B1")
SCOPED_C1 = ScopedWideMountCode("C1")
REFRACTOR = LensKind("refractor")
REFLECTOR = LensKind("reflector")
SMALL = MirrorSize("small")
LARGE = MirrorSize("large")
GIANT = MirrorSize("giant")
LOW = Magnification("low")
HIGH = Magnification("high")
EXTREME = Magnification("extreme")
OBSERVING = Condition("observing")
REPAIRING = Condition("repairing")
RETIRED = Condition("retired")
STORED = Condition("stored")
# Which of these look alike: see NearCameraModel.
P1 = NearCameraModel("P1")
P2 = NearCameraModel("P2")
R1 = NearCameraModel("R1")
Z9 = NearCameraModel("Z9")
PINHOLE = CameraModel("pinhole")
REFLEX = CameraModel("reflex")
# Of the three models: see ThirdCameraModel.
THIRD_PINHOLE = ThirdCameraModel("pinhole")
THIRD_REFLEX = ThirdCameraModel("reflex")
THIRD_RANGEFINDER = ThirdCameraModel("rangefinder")
SERIALS = tuple(Serial(member) for member in sorted(Serial.MEMBERS))
