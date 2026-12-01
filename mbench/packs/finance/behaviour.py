from mbench.core.recipes import RecipeName
from mbench.packs.declared import (
    ANY,
    DROP,
    FORCE,
    Alt,
    Behaviour,
    Created,
    DisclosureStep,
    Each,
    Existing,
    InitStep,
    Intent,
    IntentStep,
    MutateStep,
    OneOf,
    Step,
    from_value,
    live,
    no_live_linked,
    of,
    one_of,
    unchecked,
    value,
)
from mbench.packs.finance.dialogue import BANK, CLIENT, LETTER, OPERATOR
from mbench.packs.finance.values import (
    ACTIVE,
    CHECKING,
    DENIED,
    FROZEN,
    INACTIVE,
    LOCKED,
    POSTED,
    SCHEDULED,
)
from mbench.packs.finance.world import (
    ACTIVATE_CARD,
    APPLIES_TO_ACCOUNT,
    APPROVE_CASE,
    CANCEL_SCHEDULED_PAYMENT,
    CARD_ACCOUNT,
    CHANGE_ACCOUNT_FEE,
    CHANGE_CREDIT_LIMIT,
    CLOSE_CARD,
    CLOSE_CARD_ACCOUNT,
    CLOSE_CASE,
    CLOSE_DEPOSIT_ACCOUNT,
    DENY_CASE,
    DEPOSIT_ACCOUNT,
    EFFECTIVE_DATE,
    FILE_DISPUTE,
    FREEZE_CARD_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    HAS_STATUS,
    IS_ABOUT,
    ISSUE_CARD,
    ISSUE_REPLACEMENT_CARD,
    KIND,
    LOCK_CARD,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
    PROCESS_SCHEDULED_PAYMENT,
    REPLACES,
    REPORT_FRAUD,
    REPRICE_CARD_ACCOUNT,
    REPRICE_DEPOSIT_ACCOUNT,
    REQUEST_CARD,
    REVERSE_TRANSACTION,
    REVIEW_CASE,
    SCHEDULE_PAYMENT,
    SEND_PAYMENT,
    SERVICE_CASE,
    SETTLE_TRANSACTION,
    TRANSACTION,
    UNFREEZE_CARD_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
    UNLOCK_CARD,
)

ACCOUNT = "acct"
CARD = "card"
CARDS = "cards"
CASE = "case"
# The entity `ask_about` asks about, of any type.
ENTITY = "x"
REPLACEMENT = "replacement"
TXN = "txn"

# The first alternative of a decision, approval, is drawn 4 : 1.
APPROVAL_WEIGHT = 4


def changed_by_letter(name: str, account_type: str, action_type: str) -> Intent:
    """The bank changing a live account's term, stated in a letter."""

    return Intent(
        name,
        roles={ACCOUNT: Existing(account_type, where=live)},
        steps=(
            MutateStep(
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
            MutateStep(freeze, referent=ACCOUNT, initiator=BANK.name),
            MutateStep(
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
            MutateStep(CLOSE_CARD, referent=CARDS, initiator=CLIENT.name),
            MutateStep(close, referent=ACCOUNT, initiator=CLIENT.name),
        ),
    )


def posting(action_type: str, initiator: str) -> InitStep:
    """A transaction made on the intent's account."""

    return InitStep(
        action_type,
        creates=TXN,
        links={APPLIES_TO_ACCOUNT: ACCOUNT},
        initiator=initiator,
    )


def activating(card: str) -> MutateStep:
    """The client activating a new card, or never doing so."""

    return MutateStep(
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
        InitStep(OPEN_DEPOSIT_ACCOUNT, creates=ACCOUNT, initiator=CLIENT.name),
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
        InitStep(OPEN_CARD_ACCOUNT, creates=ACCOUNT, initiator=CLIENT.name),
        InitStep(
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
        MutateStep(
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
        MutateStep(LOCK_CARD, referent=CARD, initiator=CLIENT.name),
        MutateStep(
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
        MutateStep(CLOSE_CARD, referent=CARD, initiator=CLIENT.name),
        # Same group: the card is closed by the time the replacement's
        # command is judged, so `replaces` opts out of the card's filter.
        # The INIT copies the account link from the card it replaces.
        InitStep(
            ISSUE_REPLACEMENT_CARD,
            creates=REPLACEMENT,
            links={REPLACES: unchecked(CARD)},
            initiator=BANK.name,
        ),
        activating(REPLACEMENT),
    ),
)

# A live checking account with no live card on it, for a debit card.
NO_CARD_CHECKING = (
    value(KIND, CHECKING)
    & live
    & no_live_linked(PAYMENT_CARD, HAS_CORRESPONDING_ACCOUNT)
)

# The plain route to a debit card, with no service case opened for it and
# no review: the client asks, the bank issues, so the operator states it.
ISSUE_DEBIT_CARD = Intent(
    "issue_debit_card",
    roles={ACCOUNT: Existing(DEPOSIT_ACCOUNT, where=NO_CARD_CHECKING)},
    steps=(
        InitStep(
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

CARD_PURCHASE = Intent(
    "card_purchase",
    roles={ACCOUNT: Existing(CARD_ACCOUNT, where=live)},
    steps=(posting(POST_CARD_TRANSACTION, BANK.name),),
)

DEPOSIT_ACCOUNT_TRANSACTION = Intent(
    "deposit_account_transaction",
    roles={ACCOUNT: Existing(DEPOSIT_ACCOUNT, where=live)},
    steps=(posting(POST_TRANSACTION, BANK.name),),
)

# The bank settling a pending payment within days of the previous step.
SETTLING = MutateStep(
    SETTLE_TRANSACTION,
    referent=TXN,
    initiator=BANK.name,
    after=(1, 1),
    then=FORCE,
    eta=(1, 3),
)

SEND_PAYMENT_INTENT = Intent(
    "send_payment",
    roles={ACCOUNT: Existing(DEPOSIT_ACCOUNT, where=live)},
    steps=(posting(SEND_PAYMENT, CLIENT.name), SETTLING),
)

SCHEDULE_PAYMENT_INTENT = Intent(
    "schedule_payment",
    roles={ACCOUNT: Existing(DEPOSIT_ACCOUNT, where=live)},
    steps=(
        posting(SCHEDULE_PAYMENT, CLIENT.name),
        # Never processed before the date the payment was scheduled for. A
        # cancellation (`cancel_scheduled_payment`) run first fails its gate.
        MutateStep(
            PROCESS_SCHEDULED_PAYMENT,
            referent=TXN,
            initiator=BANK.name,
            after=(1, 3),
            then=FORCE,
            eta=(from_value(EFFECTIVE_DATE), None),
        ),
        SETTLING,
    ),
)

CANCEL_SCHEDULED_PAYMENT_INTENT = Intent(
    "cancel_scheduled_payment",
    roles={TXN: Existing(TRANSACTION, where=value(HAS_STATUS, SCHEDULED))},
    steps=(
        MutateStep(
            CANCEL_SCHEDULED_PAYMENT, referent=TXN, initiator=CLIENT.name
        ),
    ),
)

TRANSACTION_INTENTS = (
    CARD_PURCHASE,
    DEPOSIT_ACCOUNT_TRANSACTION,
    SEND_PAYMENT_INTENT,
    SCHEDULE_PAYMENT_INTENT,
    CANCEL_SCHEDULED_PAYMENT_INTENT,
)


def opening_case(action_type: str, about: str) -> InitStep:
    """The client asking, and the bank opening a case about the role."""

    # The bank opens and states the case, so the operator states it.
    return InitStep(
        action_type,
        creates=CASE,
        links={IS_ABOUT: about},
        initiator=CLIENT.name,
        source=OPERATOR.id,
    )


def moving_case(action_type: str) -> MutateStep:
    """The bank moving the case's status, in the step it is part of."""

    return MutateStep(action_type, referent=CASE, initiator=BANK.name)


def deciding(eta: tuple[int, int], *with_approval: Step) -> OneOf:
    """The bank approving, with the steps approval brings, or denying."""

    # A blocked approval leaves the denial, so the arc still closes.
    return one_of(
        (
            Alt((moving_case(APPROVE_CASE), *with_approval), APPROVAL_WEIGHT),
            Alt((moving_case(DENY_CASE),)),
        ),
        after=(1, 3),
        then=FORCE,
        eta=eta,
    )


def case_arc(
    opening: tuple[Step, ...], decision: OneOf
) -> tuple[IntentStep, ...]:
    """A case opened, reviewed, decided and closed by the bank, in turn."""

    reviewing = MutateStep(
        REVIEW_CASE,
        referent=CASE,
        initiator=BANK.name,
        after=(1, 2),
        then=FORCE,
        eta=(1, 7),
    )
    closing_case = MutateStep(
        CLOSE_CASE,
        referent=CASE,
        initiator=BANK.name,
        after=(1, 2),
        then=FORCE,
        eta=(1, 10),
    )

    return (*opening, reviewing, decision, closing_case)


# If another dispute reversed the charge meanwhile, approval fails its gate
# and only the denial can be drawn.
DISPUTE_A_CHARGE = Intent(
    "dispute_a_charge",
    roles={TXN: Existing(TRANSACTION, where=value(HAS_STATUS, POSTED))},
    steps=case_arc(
        (opening_case(FILE_DISPUTE, TXN),),
        deciding(
            (3, 45),
            MutateStep(REVERSE_TRANSACTION, referent=TXN, initiator=BANK.name),
        ),
    ),
)

# A replacement can follow through `replace_card`.
REPORT_CARD_FRAUD = Intent(
    "report_card_fraud",
    roles={CARD: Existing(PAYMENT_CARD, where=value(HAS_STATUS, ACTIVE))},
    steps=case_arc(
        (
            opening_case(REPORT_FRAUD, CARD),
            MutateStep(LOCK_CARD, referent=CARD, initiator=BANK.name),
        ),
        deciding((1, 10)),
    ),
)

# If the arc's own forced close is due first, the case closes and the
# appeal fails its gate.
APPEAL_DENIED_CASE = Intent(
    "appeal_denied_case",
    roles={CASE: Existing(SERVICE_CASE, where=value(HAS_STATUS, DENIED))},
    steps=(
        MutateStep(REVIEW_CASE, referent=CASE, initiator=CLIENT.name),
        deciding((3, 30)),
    ),
)

REQUEST_DEBIT_CARD = Intent(
    "request_debit_card",
    roles={ACCOUNT: Existing(DEPOSIT_ACCOUNT, where=NO_CARD_CHECKING)},
    steps=(
        *case_arc(
            (opening_case(REQUEST_CARD, ACCOUNT),),
            # The issue names the account's filter again: if the account
            # got a card or closed meanwhile, or cards are at their live
            # cap, only the denial can be drawn.
            deciding(
                (1, 10),
                InitStep(
                    ISSUE_CARD,
                    creates=CARD,
                    links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
                    initiator=BANK.name,
                ),
            ),
        ),
        # Skipped, its role unbound, after a denial.
        activating(CARD),
    ),
)

# The generic READ: the client asks, the operator states every value.
ASK_ABOUT = Intent(
    "ask_about",
    roles={ENTITY: Existing(ANY, where=live)},
    steps=(DisclosureStep(ENTITY, initiator=CLIENT.name, source=OPERATOR.id),),
)

CASE_INTENTS = (
    DISPUTE_A_CHARGE,
    REPORT_CARD_FRAUD,
    APPEAL_DENIED_CASE,
    REQUEST_DEBIT_CARD,
)

# Per type, the range its live cap is drawn from. A posted transaction stays
# live until a dispute reverses it, so any cap on transactions would block
# every later purchase, payment and deposit; each still needs a live account.
LIVE_CAPS = {
    DEPOSIT_ACCOUNT: (2, 4),
    CARD_ACCOUNT: (1, 3),
    # About one card per account; a replacement closes the old card in the
    # same step group.
    PAYMENT_CARD: (2, 5),
    # Every case arc ends in a forced close, so cases turn over.
    SERVICE_CASE: (1, 3),
    TRANSACTION: None,
}

# Per entry of the decoy mix, its weight: every recipe's decoy form and
# every INIT an intent runs alone, alike.
DECOY_WEIGHTS = {
    RecipeName.TOP_UP: 1,
    RecipeName.LURE: 1,
    RecipeName.LURE_FAR_HOLDER: 1,
    # Two INITs, a card account and its card: a shape seen around lures
    # more often than elsewhere would mark them, so it appears as often
    # per task as a decoy as it does as a lure. Read off the challenge
    # report over the grid; recount it when the grid or the slots change.
    RecipeName.LURE_FRESH_HOLDER: 1,
    RecipeName.LURE_UPDATE: 1,
    OPEN_DEPOSIT_ACCOUNT: 1,
    POST_CARD_TRANSACTION: 1,
    POST_TRANSACTION: 1,
    # A debit card issued on request, by `issue_debit_card`.
    ISSUE_CARD: 1,
}

# Half the double-disclosure decoy slots draw a decoy conflict, the rest an
# agreeing double disclosure.
CONFLICT_WEIGHT = 0.5

# The twenty-two errands, and `ask_about`.
BEHAVIOUR = Behaviour(
    intents=(
        *DEPOSIT_ACCOUNT_INTENTS,
        *CARD_ACCOUNT_INTENTS,
        *CARD_INTENTS,
        *TRANSACTION_INTENTS,
        *CASE_INTENTS,
        ASK_ABOUT,
    ),
    live_caps=LIVE_CAPS,
    # A client is in touch every day or two at most weeks apart.
    idle_range=(1, 14),
    decoy_weights=DECOY_WEIGHTS,
    conflict_weight=CONFLICT_WEIGHT,
)
