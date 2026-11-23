from collections.abc import Iterator
from decimal import Decimal

import pytest

from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.factory import Factory
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.counterparties import (
    BILLERS,
    MERCHANTS,
    PAYERS,
    RECIPIENTS,
)
from mbench.packs.finance.values import (
    BILL_PAY,
    DEPOSIT,
    P2P,
    PURCHASE,
    WIRE,
    CounterpartyName,
    MonetaryAmount,
    TransactionKind,
)
from mbench.packs.finance.world import (
    AMOUNT,
    APPLIES_TO_ACCOUNT,
    COUNTERPARTY,
    EFFECTIVE_DATE,
    KIND,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
    SCHEDULE_PAYMENT,
    SEND_PAYMENT,
)
from mbench.packs.spec import LoadedPack
from tests.core.world import ISSUED_IN, OPENED_IN, World
from tests.packs.finance.helpers import SEEDS, created_by

# Per transaction INIT, the INIT opening the account it applies to.
ACCOUNT_OPENED_BY = {
    POST_CARD_TRANSACTION: OPEN_CARD_ACCOUNT,
    POST_TRANSACTION: OPEN_DEPOSIT_ACCOUNT,
    SEND_PAYMENT: OPEN_DEPOSIT_ACCOUNT,
    SCHEDULE_PAYMENT: OPEN_DEPOSIT_ACCOUNT,
}
TRANSACTION_INITS = list(ACCOUNT_OPENED_BY)

# Per kind, the list its counterparty is drawn from.
COUNTERPARTIES_BY_KIND: dict[ValueClass, tuple[str, ...]] = {
    PURCHASE: MERCHANTS,
    DEPOSIT: PAYERS,
    P2P: RECIPIENTS,
    WIRE: RECIPIENTS,
    BILL_PAY: BILLERS,
}

# Per kind, the lowest and highest amount it draws.
AMOUNTS_BY_KIND: dict[ValueClass, tuple[str, str]] = {
    PURCHASE: ("3", "400"),
    DEPOSIT: ("50", "3000"),
    P2P: ("10", "500"),
    BILL_PAY: ("20", "400"),
    WIRE: ("500", "10000"),
}


def _filled(world: World, factory: Factory, init: str) -> InitCommand:
    """The INIT on a new account of the type it applies to, values drawn."""

    account = created_by(
        world,
        factory,
        InitCommand(OPENED_IN, "CLIENT", ACCOUNT_OPENED_BY[init], writes={}),
    )

    unfilled = InitCommand(
        ISSUED_IN,
        "CLIENT",
        init,
        writes={},
        links={APPLIES_TO_ACCOUNT: account},
    )
    filled = factory.fill(unfilled, world.registry)
    assert isinstance(filled, InitCommand)

    return filled


def _filled_per_seed(
    loaded: LoadedPack, init: str
) -> Iterator[tuple[World, InitCommand]]:
    """Per seed, a new world and the INIT filled in it."""

    for seed in SEEDS:
        world = World(loaded)
        yield world, _filled(world, Factory(seed=seed, pack=loaded), init)


def _drawn(loaded: LoadedPack, init: str, relation: str) -> list[ValueClass]:
    """The value each seed's filled INIT writes to the relation."""

    return [
        filled.writes[relation] for _, filled in _filled_per_seed(loaded, init)
    ]


@pytest.mark.parametrize("init", TRANSACTION_INITS)
def test_decide_accepts_each_init_on_the_account_it_applies_to(
    loaded: LoadedPack, init: str
) -> None:
    for world, filled in _filled_per_seed(loaded, init):
        assert not isinstance(world.decide(filled), Refusal)


# Twenty seeds over at most three kinds draw each of them.
@pytest.mark.parametrize(
    ("init", "kinds"),
    [
        (POST_CARD_TRANSACTION, {PURCHASE}),
        (POST_TRANSACTION, {DEPOSIT, PURCHASE}),
        (SEND_PAYMENT, {P2P, WIRE, BILL_PAY}),
        (SCHEDULE_PAYMENT, {BILL_PAY, P2P}),
    ],
)
def test_each_init_draws_the_kinds_it_lists(
    loaded: LoadedPack, init: str, kinds: set[TransactionKind]
) -> None:
    assert set(_drawn(loaded, init, KIND)) == kinds


@pytest.mark.parametrize("init", TRANSACTION_INITS)
def test_a_counterparty_comes_from_its_kinds_list(
    loaded: LoadedPack, init: str
) -> None:
    for _, filled in _filled_per_seed(loaded, init):
        counterparty = filled.writes[COUNTERPARTY]

        assert isinstance(counterparty, CounterpartyName)
        assert (
            counterparty.payload in COUNTERPARTIES_BY_KIND[filled.writes[KIND]]
        )


@pytest.mark.parametrize("init", TRANSACTION_INITS)
def test_an_amount_lies_in_its_kinds_range(
    loaded: LoadedPack, init: str
) -> None:
    for _, filled in _filled_per_seed(loaded, init):
        amount = filled.writes[AMOUNT]
        low, high = AMOUNTS_BY_KIND[filled.writes[KIND]]

        assert isinstance(amount, MonetaryAmount)
        assert Decimal(low) <= amount.payload <= Decimal(high)


@pytest.mark.parametrize(
    ("init", "low", "high"),
    [
        (POST_CARD_TRANSACTION, -7, -1),
        (POST_TRANSACTION, -7, -1),
        (SEND_PAYMENT, -7, -1),
        (SCHEDULE_PAYMENT, 1, 30),
    ],
)
def test_an_effective_date_falls_on_its_inits_side_of_the_session(
    loaded: LoadedPack, init: str, low: int, high: int
) -> None:
    for date in _drawn(loaded, init, EFFECTIVE_DATE):
        assert isinstance(date, DayOffset)
        assert low <= date.payload <= high
