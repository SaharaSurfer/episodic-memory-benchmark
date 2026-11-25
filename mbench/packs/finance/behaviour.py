from mbench.packs.declared import (
    FORCE,
    Each,
    EventStep,
    Existing,
    Intent,
    live,
    of,
    value,
)
from mbench.packs.finance.dialogue import BANK, CLIENT, LETTER
from mbench.packs.finance.values import ACTIVE, FROZEN
from mbench.packs.finance.world import (
    CHANGE_ACCOUNT_FEE,
    CLOSE_CARD,
    CLOSE_DEPOSIT_ACCOUNT,
    DEPOSIT_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    HAS_STATUS,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    REPRICE_DEPOSIT_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
)

ACCOUNT = "acct"
CARDS = "cards"


def changed_by_letter(name: str, account_type: str, action_type: str) -> Intent:
    """The bank changing a live account's term, stated in a letter."""

    return Intent(
        name,
        roles={ACCOUNT: Existing(account_type, where=live)},
        steps=(
            EventStep(
                action_type,
                referent=ACCOUNT,
                initiator=BANK.name,
                source=LETTER,
            ),
        ),
    )


def freeze_arc(
    name: str, account_type: str, freeze: str, unfreeze: str
) -> Intent:
    """The bank freezing an active account, then bound to unfreeze it."""

    return Intent(
        name,
        roles={
            ACCOUNT: Existing(account_type, where=value(HAS_STATUS, ACTIVE))
        },
        steps=(
            EventStep(freeze, referent=ACCOUNT, initiator=BANK.name),
            EventStep(
                unfreeze,
                referent=ACCOUNT,
                initiator=BANK.name,
                after=(1, 3),
                then=FORCE,
                eta=(3, 30),
            ),
        ),
    )


def closing(name: str, account_type: str, close: str) -> Intent:
    """The client closing an account, each live card on it first."""

    return Intent(
        name,
        roles={
            ACCOUNT: Existing(
                account_type, where=value(HAS_STATUS, ACTIVE, FROZEN)
            ),
            CARDS: Each(PAYMENT_CARD, where=live & of(ACCOUNT)),
        },
        # One session: a card closes with the account it draws on.
        steps=(
            EventStep(CLOSE_CARD, referent=CARDS, initiator=CLIENT.name),
            EventStep(close, referent=ACCOUNT, initiator=CLIENT.name),
        ),
    )


OPEN_DEPOSIT_ACCOUNT_INTENT = Intent(
    "open_deposit_account",
    roles={},
    steps=(
        EventStep(OPEN_DEPOSIT_ACCOUNT, creates=ACCOUNT, initiator=CLIENT.name),
    ),
)

DEPOSIT_RATE_CHANGE = changed_by_letter(
    "deposit_rate_change", DEPOSIT_ACCOUNT, REPRICE_DEPOSIT_ACCOUNT
)

# A fee waiver is the sampler drawing a fee of zero, not an intent of its own.
ACCOUNT_FEE_CHANGE = changed_by_letter(
    "account_fee_change", DEPOSIT_ACCOUNT, CHANGE_ACCOUNT_FEE
)

DEPOSIT_ACCOUNT_FREEZE = freeze_arc(
    "deposit_account_freeze",
    DEPOSIT_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
)

CLOSE_DEPOSIT_ACCOUNT_INTENT = closing(
    "close_deposit_account", DEPOSIT_ACCOUNT, CLOSE_DEPOSIT_ACCOUNT
)

DEPOSIT_ACCOUNT_INTENTS = (
    OPEN_DEPOSIT_ACCOUNT_INTENT,
    DEPOSIT_RATE_CHANGE,
    ACCOUNT_FEE_CHANGE,
    DEPOSIT_ACCOUNT_FREEZE,
    CLOSE_DEPOSIT_ACCOUNT_INTENT,
)
