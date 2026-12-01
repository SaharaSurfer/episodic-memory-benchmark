import warnings
from collections import Counter
from collections.abc import Iterable

from mbench.core.recipes import RecipeName
from mbench.packs.checks.rules import Check, Failure, PackLoadWarning
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from mbench.packs.spec import (
    BindingType,
    Direction,
    HopType,
    LoadedPack,
    RecipeBinding,
)
from tests.packs.base.pack import CAMERA, MOUNTED_ON, TELESCOPE

# A telescope's lure, its path ending on the lure itself.
TELESCOPE_LURE: RecipeBinding = (RecipeName.LURE, BindingType(TELESCOPE))
# A telescope's lure with a new camera mounted on it.
TELESCOPE_WITH_FRESH_CAMERA: RecipeBinding = (
    RecipeName.LURE_FRESH_HOLDER,
    BindingType(TELESCOPE, HopType(MOUNTED_ON, Direction.BACKWARD, CAMERA)),
)
_CAMERA_ON_TELESCOPE = BindingType(
    CAMERA, HopType(MOUNTED_ON, Direction.FORWARD, TELESCOPE)
)
# A camera's lure mounted on a telescope the backbone made.
CAMERA_ON_FAR_TELESCOPE: RecipeBinding = (
    RecipeName.LURE_FAR_HOLDER,
    _CAMERA_ON_TELESCOPE,
)
# A camera's lure mounted on a new telescope.
CAMERA_ON_FRESH_TELESCOPE: RecipeBinding = (
    RecipeName.LURE_FRESH_HOLDER,
    _CAMERA_ON_TELESCOPE,
)
# A camera's lure, its path ending on the lure itself.
CAMERA_LURE: RecipeBinding = (RecipeName.LURE, BindingType(CAMERA))
# Where a camera may be mounted on a camera: a camera's lure mounted on a
# camera the backbone made, or on a new one, and a camera's lure with a new
# camera mounted on it.
_CAMERA_ON_CAMERA = BindingType(
    CAMERA, HopType(MOUNTED_ON, Direction.FORWARD, CAMERA)
)
CAMERA_ON_FAR_CAMERA: RecipeBinding = (
    RecipeName.LURE_FAR_HOLDER,
    _CAMERA_ON_CAMERA,
)
CAMERA_ON_FRESH_CAMERA: RecipeBinding = (
    RecipeName.LURE_FRESH_HOLDER,
    _CAMERA_ON_CAMERA,
)
CAMERA_WITH_FRESH_CAMERA: RecipeBinding = (
    RecipeName.LURE_FRESH_HOLDER,
    BindingType(CAMERA, HopType(MOUNTED_ON, Direction.BACKWARD, CAMERA)),
)


def shape_failure(pair: RecipeBinding) -> Failure:
    """The failure the load check gives for a disabled pair."""

    recipe, binding = pair

    return Failure(Check.INJECTION_SHAPE_OCCURS, (recipe, *binding.names))


def mutate_failure(action: str) -> Failure:
    """The failure the load check gives for a MUTATE never injected."""

    return Failure(Check.INJECTION_SHAPE_OCCURS, (action,))


def load_disabling(
    pack: Pack, *pairs: RecipeBinding, mutates: Iterable[str] = ()
) -> LoadedPack:
    """The pack loaded, once it warns of disabling exactly these."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load(pack)

    # Any other warning is kept as itself, so it fails the comparison.
    given = Counter(
        warning.message.failure
        if isinstance(warning.message, PackLoadWarning)
        else str(warning.message)
        for warning in caught
    )
    assert given == Counter(
        [
            *(shape_failure(pair) for pair in pairs),
            *(mutate_failure(action) for action in mutates),
        ]
    )

    return loaded
