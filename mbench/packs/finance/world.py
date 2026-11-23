from mbench.packs.declared import Init, Move, Rel, Sampled, TypeBlock
from mbench.packs.finance.values import (
    ACTIVE,
    CLOSED,
    FROZEN,
    DepositKind,
    InterestRate,
    LastFour,
    LifecycleStatus,
    MonetaryAmount,
    ProductName,
)

DEPOSIT_ACCOUNT = "DEPOSIT_ACCOUNT"

KIND = "kind"
LAST_FOUR = "lastFour"
PRODUCT_NAME = "productName"
HAS_STATUS = "hasStatus"
HAS_INTEREST_RATE = "hasInterestRate"
HAS_MONTHLY_FEE = "hasMonthlyFee"

OPEN_DEPOSIT_ACCOUNT = "OPEN_DEPOSIT_ACCOUNT"
REPRICE_DEPOSIT_ACCOUNT = "REPRICE_DEPOSIT_ACCOUNT"
CHANGE_ACCOUNT_FEE = "CHANGE_ACCOUNT_FEE"
FREEZE_DEPOSIT_ACCOUNT = "FREEZE_DEPOSIT_ACCOUNT"
UNFREEZE_DEPOSIT_ACCOUNT = "UNFREEZE_DEPOSIT_ACCOUNT"
CLOSE_DEPOSIT_ACCOUNT = "CLOSE_DEPOSIT_ACCOUNT"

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

TYPES = (DEPOSIT_ACCOUNT_BLOCK,)
