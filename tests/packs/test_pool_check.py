from dataclasses import replace

import pytest

from mbench.core.values.samplers import Block, ByValue, Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from mbench.packs.spec import Pool
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MAGNIFICATIONS,
    MIRROR_SIZE,
    MIRROR_SIZES,
    TELESCOPE,
)
from tests.packs.base.samplers import with_init_sampler, with_step_sampler
from tests.packs.base.values import (
    EXTREME,
    HIGH,
    LOW,
    REFLECTOR,
    REFRACTOR,
    SMALL,
    Magnification,
    MirrorSize,
)

NO_SUCH_POOL = "no_such_pool"
MAGNIFICATION_POOL = "magnifications"

# The mirror is drawn from a pool the pack never declares.
NAMES_A_MISSING_POOL = with_init_sampler(
    INSTALL_TELESCOPE, MIRROR_SIZE, Choice(NO_SUCH_POOL)
)

# A magnification drawn from the mirror sizes would hold a mirror size.
NAMES_A_POOL_OF_ANOTHER_CLASS = with_init_sampler(
    INSTALL_TELESCOPE, MAGNIFICATION, Choice(MIRROR_SIZES)
)

# Annotated, as a branch beside a plain `Choice` needs a common type. Both
# branches name the mirror sizes for a magnification.
MIRROR_SIZES_BY_LENS: Block[Magnification] = ByValue(
    LENS_KIND,
    {REFRACTOR: Choice(MIRROR_SIZES), REFLECTOR: Choice(MIRROR_SIZES)},
)

# The wrong pool sits two `ByValue`s down, named twice, and is reported once.
NAMES_A_POOL_OF_ANOTHER_CLASS_IN_A_BRANCH = with_init_sampler(
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    ByValue(
        FINDER_LENS,
        {REFLECTOR: MIRROR_SIZES_BY_LENS, REFRACTOR: MAGNIFICATIONS},
    ),
)

# A next magnification is checked as a first one is.
STEPS_FROM_A_POOL_OF_ANOTHER_CLASS = with_step_sampler(
    TELESCOPE, MAGNIFICATION, Choice(MIRROR_SIZES)
)

# Per mistake, a pack holding it and the sampler's key and pool it breaks.
BROKEN_PACKS = [
    pytest.param(
        NAMES_A_MISSING_POOL,
        (INSTALL_TELESCOPE, MIRROR_SIZE, NO_SUCH_POOL),
        id="names-a-missing-pool",
    ),
    pytest.param(
        NAMES_A_POOL_OF_ANOTHER_CLASS,
        (INSTALL_TELESCOPE, MAGNIFICATION, MIRROR_SIZES),
        id="names-a-pool-of-another-class",
    ),
    pytest.param(
        NAMES_A_POOL_OF_ANOTHER_CLASS_IN_A_BRANCH,
        (INSTALL_TELESCOPE, MAGNIFICATION, MIRROR_SIZES),
        id="names-a-pool-of-another-class-in-a-nested-by-value",
    ),
    pytest.param(
        STEPS_FROM_A_POOL_OF_ANOTHER_CLASS,
        (TELESCOPE, MAGNIFICATION, MIRROR_SIZES),
        id="steps-from-a-pool-of-another-class",
    ),
]

# A branch's pool holds the class of the relation drawn, a mirror size,
# not that of the lens kind the `ByValue` reads.
NAMES_ITS_OWN_POOL_IN_A_BRANCH = with_init_sampler(
    INSTALL_TELESCOPE,
    MIRROR_SIZE,
    ByValue(
        FINDER_LENS,
        {
            REFLECTOR: Choice[MirrorSize](MIRROR_SIZES),
            REFRACTOR: Choice((SMALL,)),
        },
    ),
)


def _stepping_from_a_magnification_pool() -> Pack:
    """The base pack whose next magnifications come from a pool of them."""

    stepped = with_step_sampler(
        TELESCOPE, MAGNIFICATION, Choice(MAGNIFICATION_POOL)
    )
    pools = {
        **stepped.values.pools,
        MAGNIFICATION_POOL: Pool(Magnification, (LOW, HIGH, EXTREME)),
    }

    return replace(stepped, values=replace(stepped.values, pools=pools))


# A next magnification drawn from a pool of magnifications.
STEPS_FROM_ITS_OWN_POOL = _stepping_from_a_magnification_pool()

# Per place a sampler names a pool, a pack naming one of the right class.
PASSING_PACKS = [
    pytest.param(
        NAMES_ITS_OWN_POOL_IN_A_BRANCH,
        id="names-its-own-pool-in-a-nested-by-value",
    ),
    pytest.param(STEPS_FROM_ITS_OWN_POOL, id="steps-from-its-own-pool"),
]


@pytest.mark.parametrize(("pack", "names"), BROKEN_PACKS)
def test_a_sampler_naming_a_missing_or_mismatched_pool_fails_only_its_check(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.POOL_OF_THE_RELATIONS_CLASS}
    assert failure.names == names


@pytest.mark.parametrize("pack", PASSING_PACKS)
def test_a_sampler_naming_a_pool_of_its_relations_class_loads(
    pack: Pack,
) -> None:
    load(pack)
