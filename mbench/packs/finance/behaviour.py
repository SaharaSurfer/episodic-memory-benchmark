from mbench.packs.declared import (
    DROP,
    FORCE,
    Created,
    Each,
    EventStep,
    Existing,
    Intent,
    live,
    no_live_linked,
    of,
    unchecked,
    value,
)
from mbench.packs.finance.dialogue import BANK, CLIENT, LETTER, OPERATOR
from mbench.packs.finance.values import (
    ACTIVE,
    CHECKING,
    FROZEN,
    INACTIVE,
    LOCKED,
)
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
    ISSUE_REPLACEMENT_CARD,
    KIND,
    LOCK_CARD,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    REPLACES,
    REPRICE_CARD_ACCOUNT,
    REPRICE_DEPOSIT_ACCOUNT,
    UNFREEZE_CARD_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
    UNLOCK_CARD,
)

ACCOUNT = "acct"
CARD = "card"
CARDS = "cards"
REPLACEMENT = "replacement"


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


def activating(card: str) -> EventStep:
    """The client activating a new card, or never doing so."""

    return EventStep(
        ACTIVATE_CARD,
        referent=card,
        initiator=CLIENT.name,
        after=(1, 2),
        then=DROP,
        eta=(5, None),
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

OPEN_CARD_ACCOUNT_INTENT = Intent(
    "open_card_account",
    # The card's INIT step names this filter on its account link, so the
    # forced card is dropped if the account was closed since it opened.
    roles={ACCOUNT: Created(where=live)},
    steps=(
        EventStep(OPEN_CARD_ACCOUNT, creates=ACCOUNT, initiator=CLIENT.name),
        EventStep(
            ISSUE_CARD,
            creates=CARD,
            links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
            initiator=BANK.name,
            after=(1, 2),
            then=FORCE,
            eta=(1, 10),
        ),
        activating(CARD),
    ),
)

CARD_RATE_CHANGE = changed_by_letter(
    "card_rate_change", CARD_ACCOUNT, REPRICE_CARD_ACCOUNT
)

# The client asks and the bank decides, so the operator states the change;
# the step sampler draws the new limit.
CREDIT_LIMIT_CHANGE = Intent(
    "credit_limit_change",
    roles={ACCOUNT: Existing(CARD_ACCOUNT, where=live)},
    steps=(
        EventStep(
            CHANGE_CREDIT_LIMIT,
            referent=ACCOUNT,
            initiator=CLIENT.name,
            source=OPERATOR.id,
        ),
    ),
)

CARD_ACCOUNT_FREEZE = freeze_arc(
    "card_account_freeze",
    CARD_ACCOUNT,
    FREEZE_CARD_ACCOUNT,
    UNFREEZE_CARD_ACCOUNT,
)

CLOSE_CARD_ACCOUNT_INTENT = closing(
    "close_card_account", CARD_ACCOUNT, CLOSE_CARD_ACCOUNT
)

CARD_ACCOUNT_INTENTS = (
    OPEN_CARD_ACCOUNT_INTENT,
    CARD_RATE_CHANGE,
    CREDIT_LIMIT_CHANGE,
    CARD_ACCOUNT_FREEZE,
    CLOSE_CARD_ACCOUNT_INTENT,
)

LOCK_CARD_INTENT = Intent(
    "lock_card",
    roles={CARD: Existing(PAYMENT_CARD, where=value(HAS_STATUS, ACTIVE))},
    # A dropped unlock leaves the card locked, for `replace_card` to follow.
    steps=(
        EventStep(LOCK_CARD, referent=CARD, initiator=CLIENT.name),
        EventStep(
            UNLOCK_CARD,
            referent=CARD,
            initiator=CLIENT.name,
            after=(1, 3),
            then=DROP,
            eta=(1, None),
        ),
    ),
)

REPLACE_CARD = Intent(
    "replace_card",
    roles={
        CARD: Existing(
            PAYMENT_CARD, where=value(HAS_STATUS, INACTIVE, ACTIVE, LOCKED)
        )
    },
    steps=(
        EventStep(CLOSE_CARD, referent=CARD, initiator=CLIENT.name),
        # Same group: the card is closed by the time the replacement's
        # command is judged, so `replaces` opts out of the card's filter.
        # The INIT copies the account link from the card it replaces.
        EventStep(
            ISSUE_REPLACEMENT_CARD,
            creates=REPLACEMENT,
            links={REPLACES: unchecked(CARD)},
            initiator=BANK.name,
        ),
        activating(REPLACEMENT),
    ),
)

# The plain route to a debit card, with no service case opened for it and
# no review: the client asks, the bank issues, so the operator states it.
ISSUE_DEBIT_CARD = Intent(
    "issue_debit_card",
    roles={
        ACCOUNT: Existing(
            DEPOSIT_ACCOUNT,
            where=value(KIND, CHECKING)
            & live
            & no_live_linked(PAYMENT_CARD, HAS_CORRESPONDING_ACCOUNT),
        )
    },
    steps=(
        EventStep(
            ISSUE_CARD,
            creates=CARD,
            links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
            initiator=CLIENT.name,
            source=OPERATOR.id,
        ),
        activating(CARD),
    ),
)

CARD_INTENTS = (LOCK_CARD_INTENT, REPLACE_CARD, ISSUE_DEBIT_CARD)
