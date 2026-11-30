import warnings

import pytest

from mbench.packs.checks.rules import PackLoadWarning
from mbench.packs.declared import (
    DROP,
    Alt,
    Each,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    Pack,
    live,
    no_live_linked,
    one_of,
)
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
from mbench.packs.shapes import JUDGED, checked, mutate_steps
from mbench.packs.spec import LoadedPack
from tests.challenge.writer import (
    COPIED_MODEL_NAMED_CAMERAS,
    NEAR_NAMED_CAMERAS,
)
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    INSTALL_AND_ATTACH,
    REPAIR_OR_RETIRE,
    SCOPE,
    SYNTHETIC_PACK,
    refocused_after_attaching,
    unweighted,
    with_intents,
    without_intent,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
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
    DISABLED_MUTATES,
    FAR_HOLDER,
    FORWARD,
    FRESH_HOLDER,
    hop,
    load_finance,
)

# A role every telescope fills.
SCOPES = "scopes"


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
    # Lures are checked per binding type. A far holder is checked only where
    # the hop's link leaves the lure, and a telescope's mount link is the
    # camera's.
    assert set(checked(loaded)) == {TELESCOPE_LURE, TELESCOPE_WITH_FRESH_CAMERA}
    assert loaded.enabled_recipes == set(checked(loaded))
    # The refocus follows the same telescope's install, which it shows.
    assert loaded.disabled_mutates == ()


def _mutate_steps(pack: Pack, *, shaped: bool) -> set[tuple[str, int, str]]:
    """The pack's MUTATE steps, each by intent, number and ActionType."""

    return {
        (intent.name, number, step.action_type)
        for intent, number, step in mutate_steps(load(pack), shaped=shaped)
    }


def _attach(initiator: str) -> Alt:
    """An alternative mounting a new camera on the scope."""

    return Alt(
        (
            InitStep(
                ATTACH_CAMERA,
                creates=CAMERA_ROLE,
                links={MOUNTED_ON: SCOPE},
                initiator=initiator,
            ),
        )
    )


def _decided_then_refocused(name: str, *alternatives: Alt) -> Intent:
    """An arc refocusing a camera-less telescope after one of these."""

    return Intent(
        name,
        roles={
            SCOPE: Existing(
                TELESCOPE, where=live & no_live_linked(CAMERA, MOUNTED_ON)
            )
        },
        steps=(
            one_of(alternatives),
            MutateStep(
                REFOCUS_TELESCOPE,
                referent=SCOPE,
                initiator=ASTRONOMER.name,
                after=(1, 2),
                then=DROP,
                eta=(2, None),
            ),
        ),
    )


def test_a_mutate_may_be_mirrored_only_where_its_arc_acts_on_its_entity() -> (
    None
):
    shaped = _mutate_steps(SYNTHETIC_PACK, shaped=True)
    every = _mutate_steps(SYNTHETIC_PACK, shaped=False)

    # The return that lands with a new camera is left out; the retirement,
    # its decision's other alternative, follows only its telescope's repair.
    assert every - shaped == {(REPAIR_OR_RETIRE.name, 1, RETURN_TELESCOPE)}


def test_a_mutate_after_a_one_of_needs_one_alternative_on_its_entity() -> None:
    repair = Alt(
        (
            MutateStep(
                REPAIR_TELESCOPE, referent=SCOPE, initiator=OBSERVATORY.name
            ),
        )
    )
    either = _decided_then_refocused(
        "attach_or_repair", _attach(ASTRONOMER.name), repair
    )
    neither = _decided_then_refocused(
        "attach_either_way", _attach(ASTRONOMER.name), _attach(OBSERVATORY.name)
    )

    shaped = _mutate_steps(with_intents(either, neither), shaped=True)

    # Each alternative is a path the backbone takes: after a repair, the
    # refocus comes with nothing left out.
    assert (either.name, 1, REFOCUS_TELESCOPE) in shaped
    assert (neither.name, 1, REFOCUS_TELESCOPE) not in shaped


def test_a_mutate_grouped_with_a_step_on_an_each_role_is_never_alone() -> None:
    repair_all_and_refocus = Intent(
        "repair_all_and_refocus",
        roles={SCOPE: Existing(TELESCOPE), SCOPES: Each(TELESCOPE)},
        # One session: every telescope goes for repair as one is refocused.
        steps=(
            MutateStep(
                REPAIR_TELESCOPE, referent=SCOPES, initiator=ASTRONOMER.name
            ),
            MutateStep(
                REFOCUS_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
            ),
        ),
    )

    pack = with_intents(repair_all_and_refocus)
    left_out = _mutate_steps(pack, shaped=False) - _mutate_steps(
        pack, shaped=True
    )

    # Each needs the other, landing with it on another telescope: needed
    # though the role may bind none, as the check judges shapes, not states.
    name = repair_all_and_refocus.name
    assert {(name, 0, REPAIR_TELESCOPE), (name, 1, REFOCUS_TELESCOPE)} == {
        step for step in left_out if step[0] == name
    }


def test_a_mutate_only_ever_after_a_step_on_another_entity_warns() -> None:
    # The one refocus comes after a camera is mounted on the telescope.
    loaded = load_disabling(
        refocused_after_attaching(), mutates=(REFOCUS_TELESCOPE,)
    )

    assert loaded.disabled_mutates == (REFOCUS_TELESCOPE,)
    # The lures keep their shapes.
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


def test_the_finance_pack_disables_the_shapes_its_intents_lack() -> None:
    loaded = load_finance()

    assert set(checked(loaded)) - loaded.enabled_recipes == DISABLED
    assert loaded.disabled_mutates == DISABLED_MUTATES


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
