import pytest

from mbench.packs.finance.behaviour import ACCOUNT, CARD, CARDS
from mbench.packs.finance.values import ACTIVE, FROZEN
from mbench.packs.finance.world import (
    ACTIVATE_CARD,
    CARD_ACCOUNT,
    CHANGE_ACCOUNT_FEE,
    CHANGE_CREDIT_LIMIT,
    CLOSE_CARD,
    CLOSE_CARD_ACCOUNT,
    CLOSE_DEPOSIT_ACCOUNT,
    DEPOSIT_ACCOUNT,
    FREEZE_CARD_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    ISSUE_CARD,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    REPRICE_CARD_ACCOUNT,
    REPRICE_DEPOSIT_ACCOUNT,
    UNFREEZE_CARD_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
)
from mbench.packs.spec import (
    Eta,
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
    LETTER,
    OPERATOR,
    account_filter,
    account_role,
    filter_name,
)


def test_opening_a_deposit_account_creates_it_in_one_client_step(
    loaded: LoadedPack,
) -> None:
    name = "open_deposit_account"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={},
        steps=(
            LoadedInitStep(
                OPEN_DEPOSIT_ACCOUNT, initiator=CLIENT, creates=ACCOUNT
            ),
        ),
    )


def test_opening_a_card_account_forces_a_card_on_it_while_it_is_live(
    loaded: LoadedPack,
) -> None:
    name = "open_card_account"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={},
        steps=(
            LoadedInitStep(
                OPEN_CARD_ACCOUNT, initiator=CLIENT, creates=ACCOUNT
            ),
            LoadedInitStep(
                ISSUE_CARD,
                initiator=BANK,
                creates=CARD,
                links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
                filters={HAS_CORRESPONDING_ACCOUNT: filter_name(name, ACCOUNT)},
                window=Window(1, 2, Then.FORCE),
                eta=Eta(1, 10),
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
    # The filter the card's link names, so the forced card is dropped if
    # the account closed meanwhile.
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, CARD_ACCOUNT, live=True)
    )


@pytest.mark.parametrize(
    ("name", "account_type", "action_type"),
    [
        pytest.param(
            "deposit_rate_change",
            DEPOSIT_ACCOUNT,
            REPRICE_DEPOSIT_ACCOUNT,
            id="deposit-rate",
        ),
        pytest.param(
            "account_fee_change",
            DEPOSIT_ACCOUNT,
            CHANGE_ACCOUNT_FEE,
            id="deposit-fee",
        ),
        pytest.param(
            "card_rate_change",
            CARD_ACCOUNT,
            REPRICE_CARD_ACCOUNT,
            id="card-rate",
        ),
    ],
)
def test_the_bank_changes_a_live_accounts_terms_by_letter(
    loaded: LoadedPack, name: str, account_type: str, action_type: str
) -> None:
    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: account_role(name, account_type)},
        steps=(
            LoadedMutateStep(
                action_type,
                initiator=BANK,
                referent=ACCOUNT,
                source=LETTER,
            ),
        ),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, account_type, live=True)
    )


def test_the_client_asks_and_the_operator_states_a_new_credit_limit(
    loaded: LoadedPack,
) -> None:
    name = "credit_limit_change"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: account_role(name, CARD_ACCOUNT)},
        steps=(
            LoadedMutateStep(
                CHANGE_CREDIT_LIMIT,
                initiator=CLIENT,
                referent=ACCOUNT,
                source=OPERATOR,
            ),
        ),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, CARD_ACCOUNT, live=True)
    )


@pytest.mark.parametrize(
    ("name", "account_type", "freeze", "unfreeze"),
    [
        pytest.param(
            "deposit_account_freeze",
            DEPOSIT_ACCOUNT,
            FREEZE_DEPOSIT_ACCOUNT,
            UNFREEZE_DEPOSIT_ACCOUNT,
            id="deposit",
        ),
        pytest.param(
            "card_account_freeze",
            CARD_ACCOUNT,
            FREEZE_CARD_ACCOUNT,
            UNFREEZE_CARD_ACCOUNT,
            id="card",
        ),
    ],
)
def test_a_freeze_on_an_active_account_forces_its_unfreeze(
    loaded: LoadedPack,
    name: str,
    account_type: str,
    freeze: str,
    unfreeze: str,
) -> None:
    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: account_role(name, account_type)},
        steps=(
            LoadedMutateStep(freeze, initiator=BANK, referent=ACCOUNT),
            LoadedMutateStep(
                unfreeze,
                initiator=BANK,
                referent=ACCOUNT,
                window=Window(1, 3, Then.FORCE),
                eta=Eta(3, 30),
            ),
        ),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, account_type, statuses=frozenset({ACTIVE}))
    )


@pytest.mark.parametrize(
    ("name", "account_type", "close"),
    [
        pytest.param(
            "close_deposit_account",
            DEPOSIT_ACCOUNT,
            CLOSE_DEPOSIT_ACCOUNT,
            id="deposit",
        ),
        pytest.param(
            "close_card_account",
            CARD_ACCOUNT,
            CLOSE_CARD_ACCOUNT,
            id="card",
        ),
    ],
)
def test_closing_an_account_closes_each_live_card_on_it_first(
    loaded: LoadedPack, name: str, account_type: str, close: str
) -> None:
    intent = loaded.intents[name]

    assert intent == LoadedIntent(
        name,
        roles={
            ACCOUNT: account_role(name, account_type),
            CARDS: LoadedRole(
                PAYMENT_CARD, each=True, filter=filter_name(name, CARDS)
            ),
        },
        steps=(
            LoadedMutateStep(CLOSE_CARD, initiator=CLIENT, referent=CARDS),
            LoadedMutateStep(close, initiator=CLIENT, referent=ACCOUNT),
        ),
    )
    assert intent.step_groups == ((0, 1),)
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, account_type, statuses=frozenset({ACTIVE, FROZEN}))
    )
    assert loaded.role_filters[filter_name(name, CARDS)] == RoleFilter(
        filter_name(name, CARDS), PAYMENT_CARD, live=True, of=ACCOUNT
    )
