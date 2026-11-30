from collections.abc import Iterator

from mbench.packs.checks.rules import Check, Failure
from mbench.packs.shapes import disabled
from mbench.packs.spec import LoadedPack


def missing_shape_failures(pack: LoadedPack) -> Iterator[Failure]:
    """Each (recipe, binding type) checked whose shape no intent makes."""

    for recipe, binding in disabled(pack):
        yield Failure(Check.INJECTION_SHAPE_OCCURS, (recipe, *binding.names))
