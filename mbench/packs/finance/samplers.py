from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import Block, ByValue, Choice, Range, Step
from mbench.packs.finance.pools import (
    BILLERS_POOL,
    CARD_PRODUCTS_POOL,
    CHECKING_PRODUCTS_POOL,
    MERCHANTS_POOL,
    PAYERS_POOL,
    RECIPIENTS_POOL,
    SAVINGS_PRODUCTS_POOL,
)
from mbench.packs.finance.values import (
    BILL_PAY,
    CHECKING,
    DEPOSIT,
    P2P,
    PURCHASE,
    SAVINGS,
    WIRE,
    CounterpartyName,
    DayOfMonth,
    InterestRate,
    LastFour,
    MonetaryAmount,
    ProductName,
    ReferenceNumber,
)
from mbench.packs.finance.world import (
    AMOUNT,
    ANNUAL_FEE,
    CARD_ACCOUNT,
    CASE_NUMBER,
    COUNTERPARTY,
    DEPOSIT_ACCOUNT,
    EFFECTIVE_DATE,
    FILE_DISPUTE,
    HAS_CREDIT_LIMIT,
    HAS_INTEREST_RATE,
    HAS_MONTHLY_FEE,
    ISSUE_CARD,
    ISSUE_REPLACEMENT_CARD,
    KIND,
    LAST_FOUR,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_DUE_DAY,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
    PRODUCT_NAME,
    REPORT_FRAUD,
    REQUEST_CARD,
    SCHEDULE_PAYMENT,
    SEND_PAYMENT,
)

# Four or five digits as a string are not a decimal, so a list stands in
# for a range.
ANY_LAST_FOUR = Choice(tuple(LastFour(f"{n:04}") for n in range(10_000)))
ANY_CASE_NUMBER = Choice(
    tuple(ReferenceNumber(f"{n:05}") for n in range(100_000))
)

CHECKING_RATES = Range(
    InterestRate, Decimal("0.00"), Decimal("0.50"), Decimal("0.01")
)
SAVINGS_RATES = Range(
    InterestRate, Decimal("0.01"), Decimal("4.50"), Decimal("0.01")
)
# A fee of $0 is a waiver.
MONTHLY_FEES = Choice(
    tuple(MonetaryAmount(Decimal(fee)) for fee in ("0", "5", "10", "12", "15"))
)
# A repricing moves the rate a little, and never out of its kind's range.
RATE_STEP_MIN = Decimal("0.05")
RATE_STEP_MAX = Decimal("0.50")

APRS = Range(InterestRate, Decimal("17.99"), Decimal("29.99"), Decimal("0.01"))
APR_STEP_MIN = Decimal("0.25")
APR_STEP_MAX = Decimal("3.00")
# A limit moves in multiples of $500, the range's own step.
CREDIT_LIMITS = Range(
    MonetaryAmount, Decimal("500"), Decimal("15000"), Decimal("500")
)
LIMIT_STEP_MIN = Decimal("500")
LIMIT_STEP_MAX = Decimal("5000")
ANNUAL_FEES = Choice(
    tuple(MonetaryAmount(Decimal(fee)) for fee in ("0", "95", "250", "550"))
)
DUE_DAYS = Range(DayOfMonth, Decimal("1"), Decimal("28"), Decimal("1"))

# Every transaction INIT shares these two, so each has a branch for every
# kind, more than any one INIT draws.
COUNTERPARTIES = ByValue[CounterpartyName](
    KIND,
    {
        PURCHASE: Choice(MERCHANTS_POOL),
        DEPOSIT: Choice(PAYERS_POOL),
        P2P: Choice(RECIPIENTS_POOL),
        WIRE: Choice(RECIPIENTS_POOL),
        BILL_PAY: Choice(BILLERS_POOL),
    },
)
CENT = Decimal("0.01")
AMOUNTS: ByValue[MonetaryAmount] = ByValue(
    KIND,
    {
        PURCHASE: Range(MonetaryAmount, Decimal("3"), Decimal("400"), CENT),
        DEPOSIT: Range(MonetaryAmount, Decimal("50"), Decimal("3000"), CENT),
        P2P: Range(MonetaryAmount, Decimal("10"), Decimal("500"), CENT),
        BILL_PAY: Range(MonetaryAmount, Decimal("20"), Decimal("400"), CENT),
        WIRE: Range(MonetaryAmount, Decimal("500"), Decimal("10000"), CENT),
    },
)
# Days from the session that writes the transaction, never that session's
# own day, so the session's date never gives the answer away.
DAYS_BACK = Range(DayOffset, Decimal("-7"), Decimal("-1"), Decimal("1"))
DAYS_AHEAD = Range(DayOffset, Decimal("1"), Decimal("30"), Decimal("1"))

# First values, keyed by (INIT, relation), drawn in this order: an INIT's
# kind comes first so the samplers after it can read it.
INIT_SAMPLERS: Mapping[tuple[str, str], Block[Any]] = {
    (OPEN_DEPOSIT_ACCOUNT, KIND): Choice(
        (CHECKING, SAVINGS), weights=(0.6, 0.4)
    ),
    (OPEN_DEPOSIT_ACCOUNT, LAST_FOUR): ANY_LAST_FOUR,
    (OPEN_DEPOSIT_ACCOUNT, PRODUCT_NAME): ByValue[ProductName](
        KIND,
        {
            CHECKING: Choice(CHECKING_PRODUCTS_POOL),
            SAVINGS: Choice(SAVINGS_PRODUCTS_POOL),
        },
    ),
    (OPEN_DEPOSIT_ACCOUNT, HAS_INTEREST_RATE): ByValue(
        KIND, {CHECKING: CHECKING_RATES, SAVINGS: SAVINGS_RATES}
    ),
    (OPEN_DEPOSIT_ACCOUNT, HAS_MONTHLY_FEE): MONTHLY_FEES,
    (OPEN_CARD_ACCOUNT, PRODUCT_NAME): Choice[ProductName](CARD_PRODUCTS_POOL),
    (OPEN_CARD_ACCOUNT, LAST_FOUR): ANY_LAST_FOUR,
    (OPEN_CARD_ACCOUNT, HAS_INTEREST_RATE): APRS,
    (OPEN_CARD_ACCOUNT, HAS_CREDIT_LIMIT): CREDIT_LIMITS,
    (OPEN_CARD_ACCOUNT, ANNUAL_FEE): ANNUAL_FEES,
    (OPEN_CARD_ACCOUNT, PAYMENT_DUE_DAY): DUE_DAYS,
    # A card's type and account come from its links, so only its last four
    # is drawn.
    (ISSUE_CARD, LAST_FOUR): ANY_LAST_FOUR,
    (ISSUE_REPLACEMENT_CARD, LAST_FOUR): ANY_LAST_FOUR,
    # A card purchase's kind is fixed, so it is not drawn.
    (POST_CARD_TRANSACTION, COUNTERPARTY): COUNTERPARTIES,
    (POST_CARD_TRANSACTION, AMOUNT): AMOUNTS,
    (POST_CARD_TRANSACTION, EFFECTIVE_DATE): DAYS_BACK,
    (POST_TRANSACTION, KIND): Choice((DEPOSIT, PURCHASE)),
    (POST_TRANSACTION, COUNTERPARTY): COUNTERPARTIES,
    (POST_TRANSACTION, AMOUNT): AMOUNTS,
    (POST_TRANSACTION, EFFECTIVE_DATE): DAYS_BACK,
    (SEND_PAYMENT, KIND): Choice((P2P, WIRE, BILL_PAY)),
    (SEND_PAYMENT, COUNTERPARTY): COUNTERPARTIES,
    (SEND_PAYMENT, AMOUNT): AMOUNTS,
    (SEND_PAYMENT, EFFECTIVE_DATE): DAYS_BACK,
    (SCHEDULE_PAYMENT, KIND): Choice((BILL_PAY, P2P)),
    (SCHEDULE_PAYMENT, COUNTERPARTY): COUNTERPARTIES,
    (SCHEDULE_PAYMENT, AMOUNT): AMOUNTS,
    (SCHEDULE_PAYMENT, EFFECTIVE_DATE): DAYS_AHEAD,
    # A case's kind is fixed by its INIT, so only its number is drawn.
    (FILE_DISPUTE, CASE_NUMBER): ANY_CASE_NUMBER,
    (REPORT_FRAUD, CASE_NUMBER): ANY_CASE_NUMBER,
    (REQUEST_CARD, CASE_NUMBER): ANY_CASE_NUMBER,
}

# Next values, keyed by (entity type, relation).
STEP_SAMPLERS: Mapping[tuple[str, str], Block[Any]] = {
    (DEPOSIT_ACCOUNT, HAS_INTEREST_RATE): ByValue(
        KIND,
        {
            CHECKING: Step(CHECKING_RATES, RATE_STEP_MIN, RATE_STEP_MAX),
            SAVINGS: Step(SAVINGS_RATES, RATE_STEP_MIN, RATE_STEP_MAX),
        },
    ),
    # A fee change draws another fee from the list an opening draws from.
    (DEPOSIT_ACCOUNT, HAS_MONTHLY_FEE): MONTHLY_FEES,
    (CARD_ACCOUNT, HAS_INTEREST_RATE): Step(APRS, APR_STEP_MIN, APR_STEP_MAX),
    (CARD_ACCOUNT, HAS_CREDIT_LIMIT): Step(
        CREDIT_LIMITS, LIMIT_STEP_MIN, LIMIT_STEP_MAX
    ),
}
