from collections.abc import Mapping
from dataclasses import replace
from math import inf, nan

import pytest

from mbench.core.recipes import RecipeName
from mbench.packs.checks.rules import Check, Failure, PackLoadWarning
from mbench.packs.declared import DROP, FORCE, Pack
from mbench.packs.decoys import entries
from mbench.packs.finance.world import (
    ISSUE_CARD,
    OPEN_DEPOSIT_ACCOUNT,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
)
from mbench.packs.loader import load
from mbench.packs.spec import SingleInit, Then
from tests.packs.base.behaviour import (
    BEHAVIOUR,
    CONFLICT_WEIGHT,
    DECOY_WEIGHTS,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    SYNTHETIC_PACK,
    with_conflict_weight,
    with_decoy_weights,
    without_intent,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    INSTALL_TELESCOPE,
    REFOCUS_TELESCOPE,
)
from tests.packs.base.shapes import TELESCOPE_WITH_FRESH_CAMERA, load_disabling
from tests.packs.finance.shapes import load_finance

# The synthetic pack with no arc making a telescope and then a camera on
# it, so the shape check disables the fresh-holder recipe. It keeps the
# synthetic weights, which weigh that recipe.
NO_FRESH_CAMERA = without_intent(INSTALL_AND_ATTACH.name)


def _without(name: str) -> dict[str, float]:
    """The synthetic weights with the named entry's left out."""

    return {key: weight for key, weight in DECOY_WEIGHTS.items() if key != name}


def test_the_synthetic_pack_derives_its_mix_and_takes_its_weights() -> None:
    loaded = load(SYNTHETIC_PACK)

    # Every recipe whose shape the pack enables, the two INITs an intent
    # runs alone, and the two double-disclosure decoys, which share their
    # slots by the conflict weight. No far holder: the camera isn't
    # nameable, so no lure of it is ever checked.
    assert loaded.decoy_mix == {
        RecipeName.TOP_UP: 1,
        RecipeName.LURE: 2,
        RecipeName.LURE_FRESH_HOLDER: 3,
        RecipeName.LURE_UPDATE: 4,
        SingleInit(INSTALL_TELESCOPE): 5,
        SingleInit(ATTACH_CAMERA): 6,
        RecipeName.CONFLICT: CONFLICT_WEIGHT,
        RecipeName.AGREEING_DECOY: 1 - CONFLICT_WEIGHT,
    }


@pytest.mark.parametrize(
    ("weight", "conflict", "agreeing"),
    [
        # No weight is a weight of 0: every double-disclosure decoy agrees.
        pytest.param(None, 0, 1, id="none"),
        pytest.param(0, 0, 1, id="0"),
        pytest.param(0.25, 0.25, 0.75, id="a quarter"),
        pytest.param(1, 1, 0, id="1"),
    ],
)
def test_the_conflict_weight_splits_the_double_disclosure_draws(
    weight: float | None, conflict: float, agreeing: float
) -> None:
    mix = load(with_conflict_weight(weight)).decoy_mix

    assert mix[RecipeName.CONFLICT] == conflict
    assert mix[RecipeName.AGREEING_DECOY] == agreeing


@pytest.mark.parametrize("weight", [-0.5, 1.5, inf, nan])
def test_a_conflict_weight_that_is_no_share_is_refused(weight: float) -> None:
    error = load_error(with_conflict_weight(weight))

    assert error.failures == (
        Failure(Check.CONFLICT_WEIGHT_WELL_FORMED, ("conflict_weight",)),
    )


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param({**DECOY_WEIGHTS, RecipeName.LURE: 0}, id="zero"),
        pytest.param(_without(RecipeName.LURE), id="missing"),
    ],
)
def test_an_unweighted_one_step_recipe_loads_weighing_0(
    weights: Mapping[str, float],
) -> None:
    loaded = load(with_decoy_weights(weights))

    assert loaded.decoy_mix[RecipeName.LURE] == 0


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param(
            {**DECOY_WEIGHTS, RecipeName.LURE_FRESH_HOLDER: 0}, id="zero"
        ),
        pytest.param(_without(RecipeName.LURE_FRESH_HOLDER), id="missing"),
    ],
)
def test_an_unweighted_multi_step_recipe_is_refused_naming_it(
    weights: Mapping[str, float],
) -> None:
    error = load_error(with_decoy_weights(weights))

    assert error.failures == (
        Failure(
            Check.MULTI_STEP_RECIPE_WEIGHTED, (RecipeName.LURE_FRESH_HOLDER,)
        ),
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("POLISH_MIRROR", id="no such ActionType"),
        # A MUTATE is never a single INIT.
        pytest.param(REFOCUS_TELESCOPE, id="a MUTATE"),
        # Double-disclosure slots draw by the conflict weight, not by a
        # weight of their own.
        pytest.param(RecipeName.CONFLICT, id="the conflict"),
        pytest.param(RecipeName.AGREEING_DECOY, id="the agreeing decoy"),
    ],
)
def test_a_weight_naming_no_entry_is_refused_naming_it(name: str) -> None:
    error = load_error(with_decoy_weights({**DECOY_WEIGHTS, name: 1}))

    assert error.failures == (
        Failure(Check.UNDECLARED_NAME, ("decoy_weights", name)),
    )


@pytest.mark.parametrize("weight", [-1, inf, nan])
def test_an_ill_formed_weight_is_refused_naming_its_entry(
    weight: float,
) -> None:
    error = load_error(
        with_decoy_weights({**DECOY_WEIGHTS, ATTACH_CAMERA: weight})
    )

    assert error.failures == (
        Failure(
            Check.DECOY_WEIGHT_WELL_FORMED, ("decoy_weights", ATTACH_CAMERA)
        ),
    )


def test_a_recipe_the_shape_check_disables_is_left_out_with_no_weight() -> None:
    loaded = load_disabling(
        with_decoy_weights(
            _without(RecipeName.LURE_FRESH_HOLDER), base=NO_FRESH_CAMERA
        ),
        TELESCOPE_WITH_FRESH_CAMERA,
    )

    assert RecipeName.LURE_FRESH_HOLDER not in loaded.decoy_mix


def test_a_weight_on_a_recipe_the_shape_check_disables_is_refused() -> None:
    with pytest.warns(PackLoadWarning):
        error = load_error(NO_FRESH_CAMERA)

    assert error.failures == (
        Failure(
            Check.UNDECLARED_NAME,
            ("decoy_weights", RecipeName.LURE_FRESH_HOLDER),
        ),
    )


@pytest.mark.parametrize(
    ("then", "single"),
    [
        pytest.param(DROP, True, id="refocus dropped"),
        pytest.param(FORCE, False, id="refocus forced"),
    ],
)
def test_an_init_is_a_single_decoy_only_if_some_intent_may_end_on_it(
    then: Then, single: bool
) -> None:
    # No intent installs a telescope alone, so an install may end its arc
    # only if the refocus after it may be dropped. The camera's intent
    # forces the camera after its install.
    install, refocus = INSTALL_AND_REFOCUS.steps
    refocused = replace(
        INSTALL_AND_REFOCUS, steps=(install, replace(refocus, then=then))
    )
    intents = tuple(
        refocused if intent is INSTALL_AND_REFOCUS else intent
        for intent in BEHAVIOUR.intents
        if intent is not INSTALL
    )
    pack = replace(
        SYNTHETIC_PACK,
        behaviour=replace(
            BEHAVIOUR,
            intents=intents,
            decoy_weights=_without(INSTALL_TELESCOPE),
        ),
    )

    assert (SingleInit(INSTALL_TELESCOPE) in load(pack).decoy_mix) is single


def test_the_finance_pack_derives_its_single_inits() -> None:
    # The pack has no weights yet, so its mix is empty: read its entries.
    assert {
        entry
        for entry in entries(load_finance())
        if isinstance(entry, SingleInit)
    } == {
        SingleInit(OPEN_DEPOSIT_ACCOUNT),
        SingleInit(POST_CARD_TRANSACTION),
        SingleInit(POST_TRANSACTION),
        # A debit card on request, its activation left to the client.
        SingleInit(ISSUE_CARD),
    }


@pytest.mark.parametrize(
    "pack",
    [
        pytest.param(with_decoy_weights(None), id="no weights"),
        pytest.param(BASE_PACK, id="no behaviour block"),
    ],
)
def test_a_pack_with_no_weights_loads_with_an_empty_mix(pack: Pack) -> None:
    assert load(pack).decoy_mix == {}


def test_a_conflict_weight_alone_gives_no_mix() -> None:
    # With no decoy weights, the pack weights no decoys at all: its
    # double-disclosure slots are left empty like the others.
    pack = with_conflict_weight(CONFLICT_WEIGHT, base=with_decoy_weights(None))

    assert load(pack).decoy_mix == {}
