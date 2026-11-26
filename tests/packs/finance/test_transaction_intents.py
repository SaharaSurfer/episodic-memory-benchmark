import pytest

from mbench.packs.finance.behaviour import ACCOUNT, TXN
from mbench.packs.finance.values import SCHEDULED
from mbench.packs.finance.world import (
    APPLIES_TO_ACCOUNT,
    CANCEL_SCHEDULED_PAYMENT,
    CARD_ACCOUNT,
    DEPOSIT_ACCOUNT,
    EFFECTIVE_DATE,
    HAS_STATUS,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
    PROCESS_SCHEDULED_PAYMENT,
    SCHEDULE_PAYMENT,
    SEND_PAYMENT,
    SETTLE_TRANSACTION,
    TRANSACTION,
)
from mbench.packs.spec import (
    Eta,
    FromValue,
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
    account_filter,
    account_role,
    filter_name,
)


def _posting(intent: str, action_type: str, initiator: str) -> LoadedInitStep:
    """The intent's INIT step, posting a transaction to its account."""

    return LoadedInitStep(
        action_type,
        initiator=initiator,
        creates=TXN,
        links={APPLIES_TO_ACCOUNT: ACCOUNT},
        filters={APPLIES_TO_ACCOUNT: filter_name(intent, ACCOUNT)},
    )


def _settling() -> LoadedMutateStep:
    """The bank settling the transaction in the next session, within days."""

    return LoadedMutateStep(
        SETTLE_TRANSACTION,
        initiator=BANK,
        referent=TXN,
        window=Window(1, 1, Then.FORCE),
        eta=Eta(1, 3),
    )


@pytest.mark.parametrize(
    ("name", "account_type", "action_type"),
    [
        ("card_purchase", CARD_ACCOUNT, POST_CARD_TRANSACTION),
        ("deposit_account_transaction", DEPOSIT_ACCOUNT, POST_TRANSACTION),
    ],
)
def test_the_bank_posts_a_transaction_to_a_live_account(
    loaded: LoadedPack, name: str, account_type: str, action_type: str
) -> None:
    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: account_role(name, account_type)},
        steps=(_posting(name, action_type, BANK),),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, account_type, live=True)
    )


def test_a_sent_payment_is_settled_by_the_bank_in_the_next_session(
    loaded: LoadedPack,
) -> None:
    name = "send_payment"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: account_role(name, DEPOSIT_ACCOUNT)},
        steps=(_posting(name, SEND_PAYMENT, CLIENT), _settling()),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, DEPOSIT_ACCOUNT, live=True)
    )


def test_a_scheduled_payment_is_processed_no_earlier_than_its_date(
    loaded: LoadedPack,
) -> None:
    name = "schedule_payment"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: account_role(name, DEPOSIT_ACCOUNT)},
        steps=(
            _posting(name, SCHEDULE_PAYMENT, CLIENT),
            # The ETA's lower bound is the payment's own effective date.
            LoadedMutateStep(
                PROCESS_SCHEDULED_PAYMENT,
                initiator=BANK,
                referent=TXN,
                window=Window(1, 3, Then.FORCE),
                eta=Eta(FromValue(EFFECTIVE_DATE), None),
            ),
            _settling(),
        ),
    )
    assert loaded.role_filters[filter_name(name, ACCOUNT)] == (
        account_filter(name, DEPOSIT_ACCOUNT, live=True)
    )


def test_a_scheduled_payment_is_cancelled_by_an_intent_of_its_own(
    loaded: LoadedPack,
) -> None:
    name = "cancel_scheduled_payment"

    assert loaded.intents[name] == LoadedIntent(
        name,
        roles={TXN: LoadedRole(TRANSACTION, filter=filter_name(name, TXN))},
        steps=(
            LoadedMutateStep(
                CANCEL_SCHEDULED_PAYMENT, initiator=CLIENT, referent=TXN
            ),
        ),
    )
    assert loaded.role_filters[filter_name(name, TXN)] == RoleFilter(
        filter_name(name, TXN),
        TRANSACTION,
        values={HAS_STATUS: frozenset({SCHEDULED})},
    )
