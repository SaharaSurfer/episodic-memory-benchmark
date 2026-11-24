from collections.abc import Mapping
from typing import Any

from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.counterparties import COUNTERPARTY_LISTS
from mbench.packs.finance.values import (
    PRODUCT_LISTS,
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


def _pools[V: ValueClass](
    cls: type[V], lists: Mapping[str, tuple[str, ...]]
) -> dict[str, Pool[V]]:
    """One pool of the class per named list, holding the list's values."""

    return {
        name: Pool(cls, tuple(map(cls, names))) for name, names in lists.items()
    }


# The name-keyed lists are the one source: each becomes a pool, and each
# class accepts exactly the union of its lists.
POOLS: Mapping[str, Pool[Any]] = {
    **_pools(ProductName, PRODUCT_LISTS),
    **_pools(CounterpartyName, COUNTERPARTY_LISTS),
}
