from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.challenge._merge import SlotKind


class Transition(StrEnum):
    """What a recipe step writes, whose ActionType the pack is asked for."""

    # A MUTATE moving the bound pair on from its current value.
    EXTEND = auto()
    # A MUTATE giving the bound pair two values at once, neither true.
    CONTEST = auto()


@dataclass(frozen=True)
class Fresh:
    """The value differs from every earlier version on its pair."""


@dataclass(frozen=True)
class RecipeStep:
    """One injected command of a recipe: what it writes, and its slot."""

    transition: Transition
    value: Fresh
    slot: SlotKind


@dataclass(frozen=True)
class Recipe:
    """A shape of injection the grid needs, with no pack's names in it."""

    name: str
    steps: tuple[RecipeStep, ...]


# One more version on the asked pair.
TOP_UP = Recipe(
    "TOP_UP", (RecipeStep(Transition.EXTEND, Fresh(), SlotKind.UPDATE),)
)

# The asked pair given two values by two sources of equal authority, after
# its last touch, which seals it.
CONFLICT = Recipe(
    "CONFLICT",
    (RecipeStep(Transition.CONTEST, Fresh(), SlotKind.DOUBLE_DISCLOSURE),),
)
