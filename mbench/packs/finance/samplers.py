from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from mbench.core.values.samplers import ByValue, Choice, Range, Sampler, Step
from mbench.packs.finance.pools import (
    CHECKING_PRODUCTS_POOL,
    SAVINGS_PRODUCTS_POOL,
)
from mbench.packs.finance.values import (
    CHECKING,
    SAVINGS,
    InterestRate,
    LastFour,
    MonetaryAmount,
    ProductName,
)
from mbench.packs.finance.world import (
    DEPOSIT_ACCOUNT,
    HAS_INTEREST_RATE,
    HAS_MONTHLY_FEE,
    KIND,
    LAST_FOUR,
    OPEN_DEPOSIT_ACCOUNT,
    PRODUCT_NAME,
)

# Four digits as a string are not a decimal, so a list stands in for a range.
ANY_LAST_FOUR = Choice(tuple(LastFour(f"{n:04}") for n in range(10_000)))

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

# First values, keyed by (INIT, relation), drawn in this order: an INIT's
# kind comes first so the samplers after it can read it.
INIT_SAMPLERS: Mapping[tuple[str, str], Sampler[Any]] = {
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
}

# Next values, keyed by (entity type, relation).
STEP_SAMPLERS: Mapping[tuple[str, str], Sampler[Any]] = {
    (DEPOSIT_ACCOUNT, HAS_INTEREST_RATE): ByValue(
        KIND,
        {
            CHECKING: Step(CHECKING_RATES, RATE_STEP_MIN, RATE_STEP_MAX),
            SAVINGS: Step(SAVINGS_RATES, RATE_STEP_MIN, RATE_STEP_MAX),
        },
    ),
    # A fee change draws another fee from the list an opening draws from.
    (DEPOSIT_ACCOUNT, HAS_MONTHLY_FEE): MONTHLY_FEES,
}
