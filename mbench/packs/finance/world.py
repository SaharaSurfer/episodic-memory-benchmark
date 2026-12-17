from mbench.core.values.day_offset import DayOffset
from mbench.packs.declared import Fixed, Init, Move, Rel, Sampled, TypeBlock
from mbench.packs.finance.values import (
    ACTIVE,
    APPROVED,
    CANCELLED,
    CARD_REQUEST,
    CLOSED,
    CREDIT,
    DEBIT,
    DENIED,
    DISPUTE,
    FRAUD_REPORT,
    FROZEN,
    INACTIVE,
    LOCKED,
    OPEN,
    PENDING,
    POSTED,
    PURCHASE,
    REVERSED,
    SCHEDULED,
    UNDER_REVIEW,
    CardType,
    CaseKind,
    CounterpartyName,
    DayOfMonth,
    DepositKind,
    InterestRate,
    LastFour,
    LifecycleStatus,
    MonetaryAmount,
    ProductName,
    ReferenceNumber,
    TransactionKind,
)
from mbench.packs.spec import ByType, Copy, CopyLink

DEPOSIT_ACCOUNT = "DEPOSIT_ACCOUNT"
CARD_ACCOUNT = "CARD_ACCOUNT"
PAYMENT_CARD = "PAYMENT_CARD"
TRANSACTION = "TRANSACTION"
SERVICE_CASE = "SERVICE_CASE"

KIND = "kind"
LAST_FOUR = "lastFour"
PRODUCT_NAME = "productName"
HAS_STATUS = "hasStatus"
HAS_INTEREST_RATE = "hasInterestRate"
HAS_MONTHLY_FEE = "hasMonthlyFee"
HAS_CREDIT_LIMIT = "hasCreditLimit"
ANNUAL_FEE = "annualFee"
PAYMENT_DUE_DAY = "paymentDueDay"
CARD_TYPE = "cardType"
COUNTERPARTY = "counterparty"
AMOUNT = "amount"
EFFECTIVE_DATE = "effectiveDate"
CASE_NUMBER = "caseNumber"

HAS_CORRESPONDING_ACCOUNT = "hasCorrespondingAccount"
REPLACES = "replaces"
APPLIES_TO_ACCOUNT = "appliesToAccount"
IS_ABOUT = "isAbout"

OPEN_DEPOSIT_ACCOUNT = "OPEN_DEPOSIT_ACCOUNT"
REPRICE_DEPOSIT_ACCOUNT = "REPRICE_DEPOSIT_ACCOUNT"
CHANGE_ACCOUNT_FEE = "CHANGE_ACCOUNT_FEE"
FREEZE_DEPOSIT_ACCOUNT = "FREEZE_DEPOSIT_ACCOUNT"
UNFREEZE_DEPOSIT_ACCOUNT = "UNFREEZE_DEPOSIT_ACCOUNT"
CLOSE_DEPOSIT_ACCOUNT = "CLOSE_DEPOSIT_ACCOUNT"

OPEN_CARD_ACCOUNT = "OPEN_CARD_ACCOUNT"
REPRICE_CARD_ACCOUNT = "REPRICE_CARD_ACCOUNT"
CHANGE_CREDIT_LIMIT = "CHANGE_CREDIT_LIMIT"
FREEZE_CARD_ACCOUNT = "FREEZE_CARD_ACCOUNT"
UNFREEZE_CARD_ACCOUNT = "UNFREEZE_CARD_ACCOUNT"
CLOSE_CARD_ACCOUNT = "CLOSE_CARD_ACCOUNT"

ISSUE_CARD = "ISSUE_CARD"
ISSUE_REPLACEMENT_CARD = "ISSUE_REPLACEMENT_CARD"
ACTIVATE_CARD = "ACTIVATE_CARD"
LOCK_CARD = "LOCK_CARD"
UNLOCK_CARD = "UNLOCK_CARD"
CLOSE_CARD = "CLOSE_CARD"

POST_CARD_TRANSACTION = "POST_CARD_TRANSACTION"
POST_TRANSACTION = "POST_TRANSACTION"
SEND_PAYMENT = "SEND_PAYMENT"
SCHEDULE_PAYMENT = "SCHEDULE_PAYMENT"
PROCESS_SCHEDULED_PAYMENT = "PROCESS_SCHEDULED_PAYMENT"
CANCEL_SCHEDULED_PAYMENT = "CANCEL_SCHEDULED_PAYMENT"
SETTLE_TRANSACTION = "SETTLE_TRANSACTION"
REVERSE_TRANSACTION = "REVERSE_TRANSACTION"

FILE_DISPUTE = "FILE_DISPUTE"
REPORT_FRAUD = "REPORT_FRAUD"
REQUEST_CARD = "REQUEST_CARD"
REVIEW_CASE = "REVIEW_CASE"
APPROVE_CASE = "APPROVE_CASE"
DENY_CASE = "DENY_CASE"
CLOSE_CASE = "CLOSE_CASE"

# Named by its kind and last four, as "the savings account ending 4471".
# Its product name is set once, at opening; the bank may change its rate
# and its fee.
DEPOSIT_ACCOUNT_BLOCK = TypeBlock(
    DEPOSIT_ACCOUNT,
    nameable=True,
    anchor=(KIND, LAST_FOUR),
    relations={
        KIND: Rel(DepositKind),
        LAST_FOUR: Rel(LastFour),
        PRODUCT_NAME: Rel(ProductName, askable=True),
        HAS_STATUS: Rel(LifecycleStatus, askable=True),
        HAS_INTEREST_RATE: Rel(
            InterestRate, askable=True, extended_by=REPRICE_DEPOSIT_ACCOUNT
        ),
        HAS_MONTHLY_FEE: Rel(
            MonetaryAmount, askable=True, extended_by=CHANGE_ACCOUNT_FEE
        ),
    },
    status=HAS_STATUS,
    status_moves=(
        Move(FREEZE_DEPOSIT_ACCOUNT, from_=(ACTIVE,), to=FROZEN),
        Move(UNFREEZE_DEPOSIT_ACCOUNT, from_=(FROZEN,), to=ACTIVE),
        Move(CLOSE_DEPOSIT_ACCOUNT, from_=(ACTIVE, FROZEN), to=CLOSED),
    ),
    inits=(
        Init(
            OPEN_DEPOSIT_ACCOUNT,
            entry=ACTIVE,
            provenance={
                KIND: Sampled(),
                LAST_FOUR: Sampled(),
                PRODUCT_NAME: Sampled(),
                HAS_INTEREST_RATE: Sampled(),
                HAS_MONTHLY_FEE: Sampled(),
            },
        ),
    ),
)

# Every card account is a credit card account, so it has no kind and is
# named by its last four alone, as "the credit card account ending 1234".
# Its product name, annual fee and due day are set once, at opening; the
# bank may change its APR and its credit limit.
CARD_ACCOUNT_BLOCK = TypeBlock(
    CARD_ACCOUNT,
    nameable=True,
    anchor=(LAST_FOUR,),
    relations={
        LAST_FOUR: Rel(LastFour),
        PRODUCT_NAME: Rel(ProductName, askable=True),
        HAS_STATUS: Rel(LifecycleStatus, askable=True),
        # The APR.
        HAS_INTEREST_RATE: Rel(
            InterestRate, askable=True, extended_by=REPRICE_CARD_ACCOUNT
        ),
        HAS_CREDIT_LIMIT: Rel(
            MonetaryAmount, askable=True, extended_by=CHANGE_CREDIT_LIMIT
        ),
        ANNUAL_FEE: Rel(MonetaryAmount, askable=True),
        PAYMENT_DUE_DAY: Rel(DayOfMonth, askable=True),
    },
    status=HAS_STATUS,
    status_moves=(
        Move(FREEZE_CARD_ACCOUNT, from_=(ACTIVE,), to=FROZEN),
        Move(UNFREEZE_CARD_ACCOUNT, from_=(FROZEN,), to=ACTIVE),
        Move(CLOSE_CARD_ACCOUNT, from_=(ACTIVE, FROZEN), to=CLOSED),
    ),
    inits=(
        Init(
            OPEN_CARD_ACCOUNT,
            entry=ACTIVE,
            provenance={
                PRODUCT_NAME: Sampled(),
                LAST_FOUR: Sampled(),
                HAS_INTEREST_RATE: Sampled(),
                HAS_CREDIT_LIMIT: Sampled(),
                ANNUAL_FEE: Sampled(),
                PAYMENT_DUE_DAY: Sampled(),
            },
        ),
    ),
)

# Named by its type and last four, as "the debit card ending 4471". A card
# draws on one account, a credit card on a card account and a debit card on
# a deposit account, and a replacement keeps the account of the card it
# replaces. Neither link is ever re-pointed once the card is issued.
PAYMENT_CARD_BLOCK = TypeBlock(
    PAYMENT_CARD,
    nameable=True,
    anchor=(CARD_TYPE, LAST_FOUR),
    relations={
        CARD_TYPE: Rel(CardType),
        LAST_FOUR: Rel(LastFour),
        HAS_STATUS: Rel(LifecycleStatus, askable=True),
    },
    links={
        HAS_CORRESPONDING_ACCOUNT: frozenset({DEPOSIT_ACCOUNT, CARD_ACCOUNT}),
        REPLACES: frozenset({PAYMENT_CARD}),
    },
    status=HAS_STATUS,
    status_moves=(
        Move(ACTIVATE_CARD, from_=(INACTIVE,), to=ACTIVE),
        Move(LOCK_CARD, from_=(ACTIVE,), to=LOCKED),
        Move(UNLOCK_CARD, from_=(LOCKED,), to=ACTIVE),
        Move(CLOSE_CARD, from_=(INACTIVE, ACTIVE, LOCKED), to=CLOSED),
    ),
    # A new card's account comes from the step and a replacement's is
    # copied, and an INIT writes each relation by one recipe, so they are two.
    inits=(
        Init(
            ISSUE_CARD,
            entry=INACTIVE,
            links={HAS_CORRESPONDING_ACCOUNT: {}},
            provenance={
                CARD_TYPE: ByType(
                    HAS_CORRESPONDING_ACCOUNT,
                    {CARD_ACCOUNT: CREDIT, DEPOSIT_ACCOUNT: DEBIT},
                ),
                LAST_FOUR: Sampled(),
            },
        ),
        Init(
            ISSUE_REPLACEMENT_CARD,
            entry=INACTIVE,
            links={REPLACES: {}},
            provenance={
                CARD_TYPE: Copy(REPLACES, CARD_TYPE),
                LAST_FOUR: Sampled(),
                HAS_CORRESPONDING_ACCOUNT: CopyLink(
                    REPLACES, HAS_CORRESPONDING_ACCOUNT
                ),
            },
        ),
    ),
)

# Picked out by counterparty and amount, as "the $42.17 transaction with
# Chang-Fisher", but never named. Every value is set once, when the
# transaction is made; only its status moves after. Its account comes from
# the step: a card purchase's a card account, the others' a deposit account.
TRANSACTION_BLOCK = TypeBlock(
    TRANSACTION,
    anchor=(COUNTERPARTY, AMOUNT),
    relations={
        # Not askable: the counterparty and the noun for the transaction
        # already say it.
        KIND: Rel(TransactionKind),
        COUNTERPARTY: Rel(CounterpartyName, askable=True),
        AMOUNT: Rel(MonetaryAmount, askable=True),
        # Days from the session the transaction is made in.
        EFFECTIVE_DATE: Rel(DayOffset, askable=True),
        HAS_STATUS: Rel(LifecycleStatus, askable=True),
    },
    links={APPLIES_TO_ACCOUNT: frozenset({DEPOSIT_ACCOUNT, CARD_ACCOUNT})},
    status=HAS_STATUS,
    # Said beside its events, it can date them apart from their session.
    own_date=EFFECTIVE_DATE,
    status_moves=(
        Move(PROCESS_SCHEDULED_PAYMENT, from_=(SCHEDULED,), to=PENDING),
        Move(CANCEL_SCHEDULED_PAYMENT, from_=(SCHEDULED,), to=CANCELLED),
        Move(SETTLE_TRANSACTION, from_=(PENDING,), to=POSTED),
        Move(REVERSE_TRANSACTION, from_=(POSTED,), to=REVERSED),
    ),
    inits=(
        Init(
            POST_CARD_TRANSACTION,
            entry=POSTED,
            links={APPLIES_TO_ACCOUNT: {}},
            provenance={
                KIND: Fixed(PURCHASE),
                COUNTERPARTY: Sampled(),
                AMOUNT: Sampled(),
                EFFECTIVE_DATE: Sampled(),
            },
        ),
        Init(
            POST_TRANSACTION,
            entry=POSTED,
            links={APPLIES_TO_ACCOUNT: {}},
            provenance={
                KIND: Sampled(),
                COUNTERPARTY: Sampled(),
                AMOUNT: Sampled(),
                EFFECTIVE_DATE: Sampled(),
            },
        ),
        Init(
            SEND_PAYMENT,
            entry=PENDING,
            links={APPLIES_TO_ACCOUNT: {}},
            provenance={
                KIND: Sampled(),
                COUNTERPARTY: Sampled(),
                AMOUNT: Sampled(),
                EFFECTIVE_DATE: Sampled(),
            },
        ),
        Init(
            SCHEDULE_PAYMENT,
            entry=SCHEDULED,
            links={APPLIES_TO_ACCOUNT: {}},
            provenance={
                KIND: Sampled(),
                COUNTERPARTY: Sampled(),
                AMOUNT: Sampled(),
                EFFECTIVE_DATE: Sampled(),
            },
        ),
    ),
)

# Named by its kind and number, as "the dispute case 48213". A dispute is
# about a transaction, a fraud report about a card and a card request about
# a deposit account; which one is the step's to name, and the intents' role
# filters narrow it (a posted transaction, an active card, a checking
# account). The three kinds share one status graph, and a denied case can
# be reviewed again, on appeal.
SERVICE_CASE_BLOCK = TypeBlock(
    SERVICE_CASE,
    nameable=True,
    anchor=(KIND, CASE_NUMBER),
    relations={
        KIND: Rel(CaseKind),
        CASE_NUMBER: Rel(ReferenceNumber),
        HAS_STATUS: Rel(LifecycleStatus, askable=True),
    },
    links={IS_ABOUT: frozenset({TRANSACTION, PAYMENT_CARD, DEPOSIT_ACCOUNT})},
    status=HAS_STATUS,
    status_moves=(
        Move(REVIEW_CASE, from_=(OPEN, DENIED), to=UNDER_REVIEW),
        Move(APPROVE_CASE, from_=(UNDER_REVIEW,), to=APPROVED),
        Move(DENY_CASE, from_=(UNDER_REVIEW,), to=DENIED),
        Move(
            CLOSE_CASE,
            from_=(OPEN, UNDER_REVIEW, APPROVED, DENIED),
            to=CLOSED,
        ),
    ),
    inits=(
        Init(
            FILE_DISPUTE,
            entry=OPEN,
            links={IS_ABOUT: {}},
            provenance={KIND: Fixed(DISPUTE), CASE_NUMBER: Sampled()},
        ),
        Init(
            REPORT_FRAUD,
            entry=OPEN,
            links={IS_ABOUT: {}},
            provenance={KIND: Fixed(FRAUD_REPORT), CASE_NUMBER: Sampled()},
        ),
        Init(
            REQUEST_CARD,
            entry=OPEN,
            links={IS_ABOUT: {}},
            provenance={KIND: Fixed(CARD_REQUEST), CASE_NUMBER: Sampled()},
        ),
    ),
)

TYPES = (
    DEPOSIT_ACCOUNT_BLOCK,
    CARD_ACCOUNT_BLOCK,
    PAYMENT_CARD_BLOCK,
    TRANSACTION_BLOCK,
    SERVICE_CASE_BLOCK,
)
