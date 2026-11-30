from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.challenge._merge import SlotKind
from mbench.core.recipes import MULTI_STEP, RecipeName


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

    name: RecipeName
    steps: tuple[RecipeStep, ...]

    def __post_init__(self) -> None:
        """Refuse steps that disagree with `MULTI_STEP`."""

        # The pack's load checks can't read these recipes, so they read the
        # core's list of multi-step ones, which must agree.
        if (len(self.steps) > 1) != (self.name in MULTI_STEP):
            raise ValueError(f"{self.name} disagrees with MULTI_STEP")


# One more version on the asked pair.
TOP_UP = Recipe(
    RecipeName.TOP_UP,
    (RecipeStep(Transition.EXTEND, Fresh(), SlotKind.UPDATE),),
)

# The asked pair given two values by two sources of equal authority, after
# its last touch, which seals it.
CONFLICT = Recipe(
    RecipeName.CONFLICT,
    (RecipeStep(Transition.CONTEST, Fresh(), SlotKind.DOUBLE_DISCLOSURE),),
)

# A far pair moved on to a fresh value, which two sources both state: what
# fills a double-disclosure decoy slot that draws no conflict. Only a value
# relation's MUTATE names the value it writes, so it is never a status.
AGREEING_DECOY = Recipe(
    RecipeName.AGREEING_DECOY,
    (RecipeStep(Transition.EXTEND, Fresh(), SlotKind.DOUBLE_DISCLOSURE),),
)

# A lookalike of the named entity at hops 0, holding none of the held
# pair's values on the asked relation.
LURE = Recipe(
    RecipeName.LURE,
    (RecipeStep(Transition.CREATE, Off(), SlotKind.INIT, anchor=Near()),),
)

# A lookalike of the named entity at hops 1 linked to a holder the backbone
# made, far from the named entity, its holder and every lure, so that the
# lookalike's path ends at that holder, which holds none of the held pair's
# values on the asked relation. Only where the hop's link leaves the
# lookalike: an existing holder's own links are already written.
LURE_FAR_HOLDER = Recipe(
    RecipeName.LURE_FAR_HOLDER,
    (RecipeStep(Transition.CREATE, Off(), SlotKind.INIT, anchor=Near()),),
)

# A new holder, then a lookalike of the named entity at hops 1 on it, so
# that the lookalike's path ends at the holder, which holds none of the held
# pair's values on the asked relation. Where the hop's link leaves the
# holder, the lookalike is made first, and the holder on it.
LURE_FRESH_HOLDER = Recipe(
    RecipeName.LURE_FRESH_HOLDER,
    (
        RecipeStep(Transition.CREATE, Off(), SlotKind.INIT),
        RecipeStep(Transition.CREATE, Off(), SlotKind.INIT, anchor=Near()),
    ),
)

# One more version on an injected lure's end pair, drawn apart from the cell,
# so that the named entity is not the only lookalike with a chain.
LURE_UPDATE = Recipe(
    RecipeName.LURE_UPDATE,
    (RecipeStep(Transition.EXTEND, Fresh(), SlotKind.UPDATE),),
)
