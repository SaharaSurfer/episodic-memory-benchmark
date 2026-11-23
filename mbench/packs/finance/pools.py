from collections.abc import Mapping
from typing import Any

from mbench.packs.finance.counterparties import (
    BILLERS,
    MERCHANTS,
    PAYERS,
    RECIPIENTS,
)
from mbench.packs.finance.values import (
    CARD_PRODUCTS,
    CHECKING_PRODUCTS,
    SAVINGS_PRODUCTS,
    CounterpartyName,
    ProductName,
)
from mbench.packs.spec import Pool

CHECKING_PRODUCTS_POOL = "checking_products"
SAVINGS_PRODUCTS_POOL = "savings_products"
CARD_PRODUCTS_POOL = "card_products"
MERCHANTS_POOL = "merchants"
PAYERS_POOL = "payers"
BILLERS_POOL = "billers"
RECIPIENTS_POOL = "recipients"

# The name lists are the one source: the pools hold them as values, and
# each class accepts exactly the union of its lists.
POOLS: Mapping[str, Pool[Any]] = {
    CHECKING_PRODUCTS_POOL: Pool(
        ProductName, tuple(map(ProductName, CHECKING_PRODUCTS))
    ),
    SAVINGS_PRODUCTS_POOL: Pool(
        ProductName, tuple(map(ProductName, SAVINGS_PRODUCTS))
    ),
    CARD_PRODUCTS_POOL: Pool(
        ProductName, tuple(map(ProductName, CARD_PRODUCTS))
    ),
    MERCHANTS_POOL: Pool(
        CounterpartyName, tuple(map(CounterpartyName, MERCHANTS))
    ),
    PAYERS_POOL: Pool(CounterpartyName, tuple(map(CounterpartyName, PAYERS))),
    BILLERS_POOL: Pool(CounterpartyName, tuple(map(CounterpartyName, BILLERS))),
    RECIPIENTS_POOL: Pool(
        CounterpartyName, tuple(map(CounterpartyName, RECIPIENTS))
    ),
}
