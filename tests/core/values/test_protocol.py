from dataclasses import dataclass
from typing import ClassVar, Self

import pytest

from mbench.core.values.protocol import ValueClass, Zone, has_zones
from tests.testpack.values import CardType


@dataclass(frozen=True)
class Bare(ValueClass):
    """A digit with neither a render hint nor zones."""

    tag: ClassVar[str] = "bare"
    payload: int

    def is_valid(self) -> bool:
        """A digit is 0 to 9."""

        return 0 <= self.payload <= 9


class ZoneWithoutNear(Bare):
    """A class that gives zones but no near generator."""

    def zone(self, other: Self) -> Zone:
        """Every other digit is far."""

        return Zone.SAME if other == self else Zone.FAR


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(CardType, True, id="zone-and-near"),
        pytest.param(Bare, False, id="neither"),
        pytest.param(ZoneWithoutNear, False, id="zone-without-near"),
    ],
)
def test_a_class_has_zones_when_it_gives_zone_and_near(
    cls: type[ValueClass], expected: bool
) -> None:
    assert has_zones(cls) is expected
