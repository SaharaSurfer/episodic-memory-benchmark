from collections.abc import Iterator, Mapping
from math import isfinite

from mbench.core.recipes import MULTI_STEP
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.decoys import entries, weight_name
from mbench.packs.shapes import disabled
from mbench.packs.spec import LoadedPack

# Where a pack writes its decoy weights, which a failure names first.
_DECOY_WEIGHTS = "decoy_weights"
# Where a pack writes its conflict weight, beside them.
_CONFLICT_WEIGHT = "conflict_weight"


def missing_shape_failures(pack: LoadedPack) -> Iterator[Failure]:
    """Each (recipe, binding type) and MUTATE whose shape no intent makes."""

    for recipe, binding in disabled(pack):
        yield Failure(Check.INJECTION_SHAPE_OCCURS, (recipe, *binding.names))
    for action in pack.disabled_mutates:
        yield Failure(Check.INJECTION_SHAPE_OCCURS, (action,))


def decoy_weight_failures(
    pack: LoadedPack, weights: Mapping[str, float]
) -> Iterator[Failure]:
    """Each decoy weight naming no entry of the mix, or no weight at all."""

    # A recipe the shape check disabled everywhere is no entry, so its
    # weight dangles like a misspelt one.
    names = {weight_name(entry) for entry in entries(pack)}

    for name, weight in weights.items():
        if name not in names:
            yield Failure(Check.UNDECLARED_NAME, (_DECOY_WEIGHTS, name))
        elif not (isfinite(weight) and weight >= 0):
            yield Failure(
                Check.DECOY_WEIGHT_WELL_FORMED, (_DECOY_WEIGHTS, name)
            )


def unweighted_multi_step_failures(
    pack: LoadedPack, weights: Mapping[str, float]
) -> Iterator[Failure]:
    """Each multi-step recipe in the mix weighing 0, or left out."""

    # Drawn only for lures, its shape would mark the target. A negative
    # weight is the well-formedness check's.
    mixed = entries(pack)

    for recipe in sorted(MULTI_STEP):
        if recipe in mixed and weights.get(recipe, 0) == 0:
            yield Failure(Check.MULTI_STEP_RECIPE_WEIGHTED, (recipe,))


def conflict_weight_failures(weight: float | None) -> Iterator[Failure]:
    """The conflict weight, if it is no share between 0 and 1."""

    # None weighs 0, an agreeing double disclosure in every decoy slot.
    if weight is not None and not (isfinite(weight) and 0 <= weight <= 1):
        yield Failure(Check.CONFLICT_WEIGHT_WELL_FORMED, (_CONFLICT_WEIGHT,))
