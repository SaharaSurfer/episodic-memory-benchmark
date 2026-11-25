import pytest

from mbench.core.values.protocol import ValueClass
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
    HAS_STATUS,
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
    LoadedEventStep,
    LoadedIntent,
    LoadedPack,
    LoadedRole,
    RoleFilter,
    Then,
    Window,
)
from tests.packs.finance.partial import filter_name

# Spelled out, not imported, so a renamed actor or source fails here.
CLIENT = "CLIENT"
BANK = "BANK"
LETTER = "letter"
OPERATOR = "operator"


def _account_role(intent: str, account_type: str) -> LoadedRole:
    """The intent's account role, filtered under its own name."""

    return LoadedRole(account_type, filter=filter_name(intent, ACCOUNT))


def _account_filter(
    intent: str,
    account_type: str,
    *,
    live: bool = False,
    statuses: frozenset[ValueClass] = frozenset(),
) -> RoleFilter:
    """The filter on the intent's account role: live, or in these statuses."""

    return RoleFilter(
        filter_name(intent, ACCOUNT),
        account_type,
        values={HAS_STATUS: statuses} if statuses else {},
        live=live,
    )


def test_opening_a_deposit_account_creates_it_in_one_client_step(
    partial: LoadedPack,
) -> None:
    name = "open_deposit_account"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={},
        steps=(
            LoadedEventStep(
                OPEN_DEPOSIT_ACCOUNT, initiator=CLIENT, creates=ACCOUNT
            ),
        ),
    )


def test_opening_a_card_account_forces_a_card_on_it_while_it_is_live(
    partial: LoadedPack,
) -> None:
    name = "open_card_account"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={},
        steps=(
            LoadedEventStep(
                OPEN_CARD_ACCOUNT, initiator=CLIENT, creates=ACCOUNT
            ),
            LoadedEventStep(
                ISSUE_CARD,
                initiator=BANK,
                creates=CARD,
                links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
                filters={HAS_CORRESPONDING_ACCOUNT: filter_name(name, ACCOUNT)},
                window=Window(1, 2, Then.FORCE),
                eta=Eta(1, 10),
            ),
            LoadedEventStep(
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
    assert partial.role_filters[filter_name(name, ACCOUNT)] == (
        _account_filter(name, CARD_ACCOUNT, live=True)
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
    partial: LoadedPack, name: str, account_type: str, action_type: str
) -> None:
    assert partial.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: _account_role(name, account_type)},
        steps=(
            LoadedEventStep(
                action_type,
                initiator=BANK,
                referent=ACCOUNT,
                source=LETTER,
            ),
        ),
    )
    assert partial.role_filters[filter_name(name, ACCOUNT)] == (
        _account_filter(name, account_type, live=True)
    )


def test_the_client_asks_and_the_operator_states_a_new_credit_limit(
    partial: LoadedPack,
) -> None:
    name = "credit_limit_change"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: _account_role(name, CARD_ACCOUNT)},
        steps=(
            LoadedEventStep(
                CHANGE_CREDIT_LIMIT,
                initiator=CLIENT,
                referent=ACCOUNT,
                source=OPERATOR,
            ),
        ),
    )
    assert partial.role_filters[filter_name(name, ACCOUNT)] == (
        _account_filter(name, CARD_ACCOUNT, live=True)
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
    partial: LoadedPack,
    name: str,
    account_type: str,
    freeze: str,
    unfreeze: str,
) -> None:
    assert partial.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: _account_role(name, account_type)},
        steps=(
            LoadedEventStep(freeze, initiator=BANK, referent=ACCOUNT),
            LoadedEventStep(
                unfreeze,
                initiator=BANK,
                referent=ACCOUNT,
                window=Window(1, 3, Then.FORCE),
                eta=Eta(3, 30),
            ),
        ),
    )
    assert partial.role_filters[filter_name(name, ACCOUNT)] == (
        _account_filter(name, account_type, statuses=frozenset({ACTIVE}))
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
    partial: LoadedPack, name: str, account_type: str, close: str
) -> None:
    intent = partial.intents[name]

    assert intent == LoadedIntent(
        name,
        roles={
            ACCOUNT: _account_role(name, account_type),
            CARDS: LoadedRole(
                PAYMENT_CARD, each=True, filter=filter_name(name, CARDS)
            ),
        },
        steps=(
            LoadedEventStep(CLOSE_CARD, initiator=CLIENT, referent=CARDS),
            LoadedEventStep(close, initiator=CLIENT, referent=ACCOUNT),
        ),
    )
    assert intent.step_groups == ((0, 1),)
    assert partial.role_filters[filter_name(name, ACCOUNT)] == (
        _account_filter(
            name, account_type, statuses=frozenset({ACTIVE, FROZEN})
        )
    )
    assert partial.role_filters[filter_name(name, CARDS)] == RoleFilter(
        filter_name(name, CARDS), PAYMENT_CARD, live=True, of=ACCOUNT
    )
