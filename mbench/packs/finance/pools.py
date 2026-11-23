from collections.abc import Mapping
from typing import Any

from mbench.packs.finance.values import (
    CARD_PRODUCTS,
    CHECKING_PRODUCTS,
    SAVINGS_PRODUCTS,
    ProductName,
)
from mbench.packs.spec import Pool

CHECKING_PRODUCTS_POOL = "checking_products"
SAVINGS_PRODUCTS_POOL = "savings_products"
CARD_PRODUCTS_POOL = "card_products"

# The name lists in the values module are the one source: the pools hold
# them as values, and the class accepts exactly their union.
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
}
