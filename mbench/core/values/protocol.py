from collections.abc import Iterator
from decimal import Decimal
from enum import Enum, auto
from functools import cache
from typing import ClassVar, Protocol, Self, get_type_hints, runtime_checkable


class UniquenessScope(Enum):
    """Where no two values of an identifier class may be equal."""

    NONE = auto()
    SCENARIO = auto()
    TYPE = auto()


class Zone(Enum):
    """How alike two values are: indistinguishable, lookalikes, or neither."""

    SAME = auto()
    NEAR = auto()
    FAR = auto()


class ValueClass(Protocol):
    """
    What every value class provides, the core's and a pack's.

    Equality is canonical: two values are equal iff they are the same
    value of the same class, so `==` and `hash` serve scoring and
    uniqueness as they are. A value may be built from any payload, it
    may store an equal payload in canonical form, but never turns an
    invalid payload valid, so an invalid value can be written and refused.
    """

    # Tells classes apart in the log and in a saved task, which reads a
    # value back through the class of its tag: distinct across a pack's
    # classes and the core's own, which the pack's load checks.
    tag: ClassVar[str]
    scope: ClassVar[UniquenessScope] = UniquenessScope.NONE

    def is_valid(self) -> bool:
        """Whether the payload meets the class invariant."""
        ...


# Each protocol below spells out its methods, so a class, not only a value,
# can be asked whether it follows the protocol. Not `issubclass`: a protocol
# with data members, as the class tag, cannot be checked against a class.
def provides(cls: type[ValueClass], methods: tuple[str, ...]) -> bool:
    """Whether the class gives every one of the named methods."""

    return all(callable(getattr(cls, name, None)) for name in methods)


# Kept per class: every value read back or answered asks it.
@cache
def payload_type(cls: type[ValueClass]) -> object:
    """The type the class's constructor takes its payload as."""

    return get_type_hints(cls.__init__).get("payload", str)


@runtime_checkable
class PackValueClass(ValueClass, Protocol):
    """A pack's value class, which says itself through its render hint."""

    def render(self) -> str:
        """The exact string the dialogue says for this value."""
        ...


PACK_VALUE_CLASS_METHODS = ("render",)


@runtime_checkable
class ZonedValueClass(ValueClass, Protocol):
    """A value class with same / near / far zones and a near generator."""

    def zone(self, other: Self) -> Zone:
        """The zone `other` falls in, seen from this value."""
        ...

    def near(self) -> Iterator[Self]:
        """Every valid value in this value's near zone, never itself."""
        ...


ZONED_VALUE_CLASS_METHODS = ("zone", "near")


# Kept per class: legality asks it of every anchor part it compares.
@cache
def has_zones(cls: type[ValueClass]) -> bool:
    """Whether the class gives zones and a near generator."""

    return provides(cls, ZONED_VALUE_CLASS_METHODS)


@runtime_checkable
class DecimalValueClass(ValueClass, Protocol):
    """A value class built from a decimal payload."""

    def __init__(self, payload: Decimal) -> None:
        """Build the value, which stores the payload in canonical form."""
        ...

    @property
    def payload(self) -> Decimal:
        """The decimal the value holds, as the constructor would take it."""
        ...
