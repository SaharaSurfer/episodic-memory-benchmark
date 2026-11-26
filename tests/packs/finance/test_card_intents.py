from mbench.packs.finance.behaviour import (
    ACCOUNT,
    CARD,
    REPLACEMENT,
)
from mbench.packs.finance.values import ACTIVE, CHECKING, INACTIVE, LOCKED
from mbench.packs.finance.world import (
    ACTIVATE_CARD,
    CLOSE_CARD,
    DEPOSIT_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    HAS_STATUS,
    ISSUE_CARD,
    ISSUE_REPLACEMENT_CARD,
    KIND,
    LOCK_CARD,
    PAYMENT_CARD,
    REPLACES,
    UNLOCK_CARD,
)
from mbench.packs.spec import (
    Eta,
    Linker,
    LoadedInitStep,
    LoadedIntent,
    LoadedMutateStep,
    LoadedPack,
    LoadedRole,
    RoleFilter,
    Then,
    Window,
)
from tests.packs.finance.helpers import (
    BANK,
    CLIENT,
    OPERATOR,
    filter_name,
)


def _card_role(intent: str) -> LoadedRole:
    """The intent's card role, filtered under its own name."""

    return LoadedRole(PAYMENT_CARD, filter=filter_name(intent, CARD))


def test_a_locked_card_may_be_unlocked_by_the_client_or_stay_locked(
    loaded: LoadedPack,
) -> None:
    name = "lock_card"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={CARD: _card_role(name)},
        steps=(
            LoadedMutateStep(LOCK_CARD, initiator=CLIENT, referent=CARD),
            LoadedMutateStep(
                UNLOCK_CARD,
                initiator=CLIENT,
                referent=CARD,
                window=Window(1, 3, Then.DROP),
                eta=Eta(1, None),
            ),
        ),
    )
    assert loaded.role_filters[filter_name(name, CARD)] == RoleFilter(
        filter_name(name, CARD),
        PAYMENT_CARD,
        values={HAS_STATUS: frozenset({ACTIVE})},
    )


def test_replacing_a_card_closes_it_and_issues_its_replacement_at_once(
    loaded: LoadedPack,
) -> None:
    name = "replace_card"
    intent = loaded.intents[name]

    assert intent == LoadedIntent(
        name,
        roles={CARD: _card_role(name)},
        steps=(
            LoadedMutateStep(CLOSE_CARD, initiator=CLIENT, referent=CARD),
            # The group has just closed the card, so `replaces` names no
            # filter; the account link is copied from the old card.
            LoadedInitStep(
                ISSUE_REPLACEMENT_CARD,
                initiator=BANK,
                creates=REPLACEMENT,
                links={REPLACES: CARD},
            ),
            LoadedMutateStep(
                ACTIVATE_CARD,
                initiator=CLIENT,
                referent=REPLACEMENT,
                window=Window(1, 2, Then.DROP),
                eta=Eta(5, None),
            ),
        ),
    )
    # The close and the INIT share a session but write two roles, so no
    # pair is written twice: loading the pack runs that check.
    assert intent.step_groups == ((0, 1), (2,))
    assert loaded.role_filters[filter_name(name, CARD)] == RoleFilter(
        filter_name(name, CARD),
        PAYMENT_CARD,
        values={HAS_STATUS: frozenset({INACTIVE, ACTIVE, LOCKED})},
    )


def test_a_debit_card_is_issued_on_a_live_checking_account_with_no_card(
    loaded: LoadedPack,
) -> None:
    name = "issue_debit_card"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={
            ACCOUNT: LoadedRole(
                DEPOSIT_ACCOUNT, filter=filter_name(name, ACCOUNT)
            )
        },
        steps=(
            # The client asks and the bank issues, so the operator states it.
            LoadedInitStep(
                ISSUE_CARD,
                initiator=CLIENT,
                creates=CARD,
                links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
                filters={HAS_CORRESPONDING_ACCOUNT: filter_name(name, ACCOUNT)},
                source=OPERATOR,
            ),
            LoadedMutateStep(
                ACTIVATE_CARD,
                initiator=CLIENT,
                referent=CARD,
                window=Window(1, 2, Then.DROP),
                eta=Eta(5, None),
            ),
        ),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == RoleFilter(
        filter_name(name, ACCOUNT),
        DEPOSIT_ACCOUNT,
        values={KIND: frozenset({CHECKING})},
        live=True,
        no_live_linkers=(Linker(PAYMENT_CARD, HAS_CORRESPONDING_ACCOUNT),),
    )
