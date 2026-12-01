from mbench.core.recipes import RecipeName
from mbench.packs.finance.world import (
    CARD_ACCOUNT,
    DEPOSIT_ACCOUNT,
    ISSUE_CARD,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
    SERVICE_CASE,
)
from mbench.packs.spec import (
    Framing,
    IdleRange,
    LiveCapRange,
    LoadedPack,
    SingleInit,
)
from tests.packs.finance.helpers import BANK, CLIENT, CUSTOMER, LETTER, OPERATOR

# The twenty-two errands, and `ask_about`.
INTENTS = {
    "open_deposit_account",
    "deposit_rate_change",
    "account_fee_change",
    "deposit_account_freeze",
    "close_deposit_account",
    "open_card_account",
    "card_rate_change",
    "credit_limit_change",
    "card_account_freeze",
    "close_card_account",
    "lock_card",
    "replace_card",
    "card_purchase",
    "deposit_account_transaction",
    "send_payment",
    "schedule_payment",
    "cancel_scheduled_payment",
    "dispute_a_charge",
    "report_card_fraud",
    "appeal_denied_case",
    "ask_about",
    "request_debit_card",
    "issue_debit_card",
}

# Every role bound under a condition, as `<intent>.<role>`. A role an INIT
# creates has a filter only where the intent gives it one, as a new card
# account's.
ROLE_FILTERS = {
    "deposit_rate_change.acct",
    "account_fee_change.acct",
    "deposit_account_freeze.acct",
    "close_deposit_account.acct",
    "close_deposit_account.cards",
    "open_card_account.acct",
    "card_rate_change.acct",
    "credit_limit_change.acct",
    "card_account_freeze.acct",
    "close_card_account.acct",
    "close_card_account.cards",
    "lock_card.card",
    "replace_card.card",
    "card_purchase.acct",
    "deposit_account_transaction.acct",
    "send_payment.acct",
    "schedule_payment.acct",
    "cancel_scheduled_payment.txn",
    "dispute_a_charge.txn",
    "report_card_fraud.card",
    "appeal_denied_case.case",
    "ask_about.x",
    "request_debit_card.acct",
    "issue_debit_card.acct",
}

_CLIENT_SAYS = Framing(CLIENT, CUSTOMER)
_CLIENT_ASKS = Framing(CLIENT, OPERATOR)
_BANK_SAYS = Framing(BANK, OPERATOR)
_BANK_WRITES = Framing(BANK, LETTER)

# Per ActionType, the initiators and sources the intents' steps give it.
FRAMINGS = {
    "OPEN_DEPOSIT_ACCOUNT": {_CLIENT_SAYS},
    "REPRICE_DEPOSIT_ACCOUNT": {_BANK_WRITES},
    "CHANGE_ACCOUNT_FEE": {_BANK_WRITES},
    "FREEZE_DEPOSIT_ACCOUNT": {_BANK_SAYS},
    "UNFREEZE_DEPOSIT_ACCOUNT": {_BANK_SAYS},
    "CLOSE_DEPOSIT_ACCOUNT": {_CLIENT_SAYS},
    "OPEN_CARD_ACCOUNT": {_CLIENT_SAYS},
    "REPRICE_CARD_ACCOUNT": {_BANK_WRITES},
    "CHANGE_CREDIT_LIMIT": {_CLIENT_ASKS},
    "FREEZE_CARD_ACCOUNT": {_BANK_SAYS},
    "UNFREEZE_CARD_ACCOUNT": {_BANK_SAYS},
    "CLOSE_CARD_ACCOUNT": {_CLIENT_SAYS},
    # By the bank after a new card account or an approved request; asked
    # for by the client on the plain route.
    "ISSUE_CARD": {_BANK_SAYS, _CLIENT_ASKS},
    "ACTIVATE_CARD": {_CLIENT_SAYS},
    # By the client; by the bank as a fraud report opens its case.
    "LOCK_CARD": {_CLIENT_SAYS, _BANK_SAYS},
    "UNLOCK_CARD": {_CLIENT_SAYS},
    "CLOSE_CARD": {_CLIENT_SAYS},
    "ISSUE_REPLACEMENT_CARD": {_BANK_SAYS},
    "POST_CARD_TRANSACTION": {_BANK_SAYS},
    "POST_TRANSACTION": {_BANK_SAYS},
    "SEND_PAYMENT": {_CLIENT_SAYS},
    "SETTLE_TRANSACTION": {_BANK_SAYS},
    "SCHEDULE_PAYMENT": {_CLIENT_SAYS},
    "PROCESS_SCHEDULED_PAYMENT": {_BANK_SAYS},
    "CANCEL_SCHEDULED_PAYMENT": {_CLIENT_SAYS},
    "REVERSE_TRANSACTION": {_BANK_SAYS},
    "FILE_DISPUTE": {_CLIENT_ASKS},
    "REPORT_FRAUD": {_CLIENT_ASKS},
    "REQUEST_CARD": {_CLIENT_ASKS},
    # By the bank in a case arc; by the client appealing a denial.
    "REVIEW_CASE": {_BANK_SAYS, _CLIENT_SAYS},
    "APPROVE_CASE": {_BANK_SAYS},
    "DENY_CASE": {_BANK_SAYS},
    "CLOSE_CASE": {_BANK_SAYS},
}


def test_the_pack_has_its_23_intents(loaded: LoadedPack) -> None:
    assert len(INTENTS) == 23
    assert set(loaded.intents) == INTENTS


def test_the_framings_are_those_the_intents_give(loaded: LoadedPack) -> None:
    # The loader keys every ActionType, so this also says none goes unframed.
    assert {
        name: set(framings) for name, framings in loaded.framings.items()
    } == FRAMINGS


def test_every_role_with_a_condition_has_its_filter(
    loaded: LoadedPack,
) -> None:
    assert set(loaded.role_filters) == ROLE_FILTERS


def test_the_live_caps_are_the_declared_ranges(loaded: LoadedPack) -> None:
    assert loaded.live_caps == {
        DEPOSIT_ACCOUNT: LiveCapRange(2, 4),
        CARD_ACCOUNT: LiveCapRange(1, 3),
        PAYMENT_CARD: LiveCapRange(2, 5),
        SERVICE_CASE: LiveCapRange(1, 3),
    }


def test_sessions_are_preferred_one_to_fourteen_days_apart(
    loaded: LoadedPack,
) -> None:
    assert loaded.idle_range == IdleRange(1, 14)


def test_every_decoy_entry_weighs_one_and_half_the_doubles_conflict(
    loaded: LoadedPack,
) -> None:
    # Every recipe the shape check leaves enabled somewhere weighs 1, as
    # does each INIT an intent runs alone; half the double-disclosure decoy
    # slots draw a conflict, the rest agree.
    assert loaded.decoy_mix == {
        RecipeName.TOP_UP: 1,
        RecipeName.LURE: 1,
        RecipeName.LURE_FAR_HOLDER: 1,
        RecipeName.LURE_FRESH_HOLDER: 1,
        RecipeName.LURE_UPDATE: 1,
        SingleInit(OPEN_DEPOSIT_ACCOUNT): 1,
        SingleInit(POST_CARD_TRANSACTION): 1,
        SingleInit(POST_TRANSACTION): 1,
        # A debit card on request, its activation left to the client.
        SingleInit(ISSUE_CARD): 1,
        RecipeName.CONFLICT: 0.5,
        RecipeName.AGREEING_DECOY: 0.5,
    }
