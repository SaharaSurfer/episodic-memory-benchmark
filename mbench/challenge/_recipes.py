from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.challenge._merge import SlotKind


class Transition(StrEnum):
    """What a recipe step writes, whose ActionType the pack is asked for."""

    # A MUTATE moving the bound pair on from its current value.
    EXTEND = auto()
    # A MUTATE giving the bound pair two values at once, neither true.
    CONTEST = auto()
    # An INIT making an entity of the named entity's type.
    CREATE = auto()


@dataclass(frozen=True)
class Fresh:
    """The value differs from every earlier version on its pair."""


@dataclass(frozen=True)
class Off:
    """The value differs from every value on the target's held pair."""


@dataclass(frozen=True)
class Near:
    """The anchor made is a near edit of the target's named entity's."""


@dataclass(frozen=True)
class RecipeStep:
    """One injected command of a recipe: what it writes, and its slot."""

    transition: Transition
    value: Fresh | Off
    slot: SlotKind
    # None for a step that makes no entity.
    anchor: Near | None = None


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

# A lookalike of the named entity at hops 0, holding none of the held
# pair's values on the asked relation.
LURE = Recipe(
    "LURE",
    (RecipeStep(Transition.CREATE, Off(), SlotKind.INIT, anchor=Near()),),
)

# One more version on an injected lure's end pair, drawn apart from the cell,
# so that the named entity is not the only lookalike with a chain.
LURE_UPDATE = Recipe(
    "LURE_UPDATE",
    (RecipeStep(Transition.EXTEND, Fresh(), SlotKind.UPDATE),),
)
