from collections.abc import Iterator, Mapping

from mbench.core.recipes import RecipeName
from mbench.packs.shapes import JUDGED, tail_groups
from mbench.packs.spec import (
    DecoyEntry,
    LoadedInitStep,
    LoadedIntent,
    LoadedPack,
    SingleInit,
)

# The recipes whose decoy forms fill update and INIT slots. A conflict's
# decoy fills a double-disclosure slot, drawn by the conflict weight instead.
_MIXED = (
    RecipeName.TOP_UP,
    RecipeName.LURE,
    RecipeName.LURE_FAR_HOLDER,
    RecipeName.LURE_FRESH_HOLDER,
    RecipeName.LURE_UPDATE,
)


def entries(pack: LoadedPack) -> tuple[DecoyEntry, ...]:
    """Every entry of the pack's decoy mix: recipes, then single INITs."""

    enabled = {recipe for recipe, _ in pack.enabled_recipes}
    # A recipe the shape check doesn't judge is enabled wherever it is
    # filled; a judged one, wherever some binding type enables it.
    recipes = tuple(
        recipe for recipe in _MIXED if recipe not in JUDGED or recipe in enabled
    )

    return recipes + tuple(SingleInit(name) for name in _single_inits(pack))


def weight_name(entry: DecoyEntry) -> str:
    """The name a pack's decoy weights give the entry's weight under."""

    return entry if isinstance(entry, RecipeName) else entry.action_type


def mix(
    pack: LoadedPack, weights: Mapping[str, float]
) -> dict[DecoyEntry, float]:
    """Per entry of the pack's decoy mix, its weight, 0 for one left out."""

    return {
        entry: weights.get(weight_name(entry), 0) for entry in entries(pack)
    }


def alone(pack: LoadedPack, action_type: str) -> tuple[LoadedIntent, ...]:
    """The intents that run the INIT alone, in intent order."""

    return tuple(
        intent
        for intent in pack.intents.values()
        if (step := _alone(intent)) is not None
        and step.action_type == action_type
    )


def _single_inits(pack: LoadedPack) -> Iterator[str]:
    """Each INIT some intent runs alone, once, in intent order."""

    found = dict.fromkeys(
        step.action_type
        for intent in pack.intents.values()
        if (step := _alone(intent)) is not None
    )

    yield from found


def _alone(intent: LoadedIntent) -> LoadedInitStep | None:
    """The intent's first step if it is an INIT it may run alone; else None."""

    # Alone: first in its arc, with nothing in its step group and no step
    # forced after it; a dropped step may never come. An INIT whose every
    # intent forces a next step would, injected alone, be a shape the
    # backbone never makes.
    first = intent.steps[0]
    if (
        isinstance(first, LoadedInitStep)
        and intent.step_groups[0] == (0,)
        and not tail_groups(intent)
    ):
        return first

    return None
