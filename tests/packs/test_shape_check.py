import warnings

import pytest

from mbench.packs.checks.rules import PackLoadWarning
from mbench.packs.declared import Pack
from mbench.packs.finance.world import (
    CARD_ACCOUNT,
    DEPOSIT_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    IS_ABOUT,
    PAYMENT_CARD,
    SERVICE_CASE,
    TRANSACTION,
)
from mbench.packs.loader import load
from mbench.packs.shapes import JUDGED, checked
from mbench.packs.spec import LoadedPack
from tests.challenge.writer import (
    COPIED_MODEL_NAMED_CAMERAS,
    NEAR_NAMED_CAMERAS,
)
from tests.packs.base.behaviour import (
    INSTALL_AND_ATTACH,
    SYNTHETIC_PACK,
    unweighted,
    without_intent,
)
from tests.packs.base.pack import BASE_PACK
from tests.packs.base.shapes import (
    CAMERA_ON_FAR_TELESCOPE,
    CAMERA_ON_FRESH_TELESCOPE,
    TELESCOPE_LURE,
    TELESCOPE_WITH_FRESH_CAMERA,
    load_disabling,
    shape_failure,
)
from tests.packs.finance.shapes import (
    DISABLED,
    FAR_HOLDER,
    FORWARD,
    FRESH_HOLDER,
    hop,
    load_finance,
)


def _loaded(pack: Pack) -> tuple[LoadedPack, list[PackLoadWarning]]:
    """The pack loaded, and every load warning it gave, in order."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load(pack)

    return loaded, [
        warning.message
        for warning in caught
        if isinstance(warning.message, PackLoadWarning)
    ]


def test_the_synthetic_pack_enables_every_checked_recipe_with_no_warning() -> (
    None
):
    loaded, caught = _loaded(SYNTHETIC_PACK)

    assert caught == []
    # Only lures are checked: no top-up, lure update or double disclosure.
    # A far holder is checked only where the hop's link leaves the lure, and
    # a telescope's mount link is the camera's.
    assert set(checked(loaded)) == {TELESCOPE_LURE, TELESCOPE_WITH_FRESH_CAMERA}
    assert loaded.enabled_recipes == set(checked(loaded))


def test_an_intent_set_lacking_a_shape_warns_and_disables_the_recipe() -> None:
    # The one arc making a telescope and then a camera on it: the shape of a
    # telescope lure with a fresh camera.
    pack = unweighted(without_intent(INSTALL_AND_ATTACH.name))

    with pytest.warns(PackLoadWarning) as caught:
        loaded = load(pack)

    (warning,) = caught
    message = warning.message
    assert isinstance(message, PackLoadWarning)
    assert message.failure == shape_failure(TELESCOPE_WITH_FRESH_CAMERA)
    # The warning points at the line loading the pack, not into the loader.
    assert warning.filename == __file__
    assert loaded.enabled_recipes == {TELESCOPE_LURE}


def test_a_pack_with_no_behaviour_block_is_not_judged() -> None:
    loaded, caught = _loaded(BASE_PACK)

    assert caught == []
    assert loaded.enabled_recipes == frozenset()


def test_a_lure_copying_an_anchor_part_from_its_holder_is_disabled() -> None:
    # Both camera recipes are enabled while a camera draws its own model.
    load_disabling(NEAR_NAMED_CAMERAS)

    # Copied from its telescope, a lure's model is no edit of the named
    # camera's, on a far telescope or a fresh one.
    load_disabling(
        COPIED_MODEL_NAMED_CAMERAS,
        CAMERA_ON_FAR_TELESCOPE,
        CAMERA_ON_FRESH_TELESCOPE,
    )


def test_the_finance_pack_disables_the_pairs_its_intents_lack() -> None:
    loaded = load_finance()

    assert set(checked(loaded)) - loaded.enabled_recipes == DISABLED


def test_finance_cards_and_cases_keep_the_holders_their_intents_make() -> None:
    enabled = load_finance().enabled_recipes

    # A debit card is issued onto an existing deposit account, and a case
    # opened about an existing account or transaction.
    assert {
        (
            FAR_HOLDER,
            hop(
                PAYMENT_CARD,
                HAS_CORRESPONDING_ACCOUNT,
                FORWARD,
                DEPOSIT_ACCOUNT,
            ),
        ),
        (FAR_HOLDER, hop(SERVICE_CASE, IS_ABOUT, FORWARD, DEPOSIT_ACCOUNT)),
        (FAR_HOLDER, hop(SERVICE_CASE, IS_ABOUT, FORWARD, TRANSACTION)),
    } <= enabled
    # A credit card account opens with its card, the card's fresh holder.
    assert (
        FRESH_HOLDER,
        hop(PAYMENT_CARD, HAS_CORRESPONDING_ACCOUNT, FORWARD, CARD_ACCOUNT),
    ) in enabled


def test_the_recipes_judged_are_the_ones_the_check_lists() -> None:
    # The decoy mix keeps an unjudged recipe whatever the check enables.
    assert {recipe for recipe, _ in checked(load_finance())} == JUDGED
