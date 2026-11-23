import json
import warnings
from collections.abc import Mapping
from decimal import Decimal

import pytest

from mbench.core.folds.registry import Registry
from mbench.core.legality.predicate import Refusal, decide
from mbench.core.records.commands import InitCommand, MutateCommand
from mbench.core.records.ids import IdAllocator
from mbench.core.values.factory import Factory
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Range
from mbench.packs.finance import PACK
from mbench.packs.finance.counterparties import (
    BILLERS,
    MERCHANTS,
    PAYERS,
    RECIPIENTS,
)
from mbench.packs.finance.samplers import (
    CHECKING_RATES,
    MONTHLY_FEES,
    RATE_STEP_MAX,
    RATE_STEP_MIN,
    SAVINGS_RATES,
)
from mbench.packs.finance.values import (
    ACTIVE,
    CARD_PRODUCTS,
    CHECKING,
    CHECKING_PRODUCTS,
    CLOSED,
    SAVINGS,
    SAVINGS_PRODUCTS,
    DepositKind,
    InterestRate,
    LastFour,
    MonetaryAmount,
    ProductName,
)
from mbench.packs.finance.world import (
    CHANGE_ACCOUNT_FEE,
    DEPOSIT_ACCOUNT,
    HAS_INTEREST_RATE,
    HAS_MONTHLY_FEE,
    HAS_STATUS,
    KIND,
    LAST_FOUR,
    OPEN_DEPOSIT_ACCOUNT,
    PRODUCT_NAME,
    REPRICE_DEPOSIT_ACCOUNT,
)
from mbench.packs.loader import load
from mbench.packs.spec import InitAction, LoadedPack
from tests.core.world import World, created_id

SEEDS = range(20)


@pytest.fixture(scope="module")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load(PACK)


def test_the_pack_loads_with_no_error_and_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(PACK)


def test_a_deposit_account_enters_active(loaded: LoadedPack) -> None:
    action = loaded.action_types[OPEN_DEPOSIT_ACCOUNT]

    assert isinstance(action, InitAction)
    assert action.fixes[HAS_STATUS] == ACTIVE


# Frozen is left again, so a missing unfreeze or close shows here.
def test_a_deposit_accounts_only_terminal_status_is_closed(
    loaded: LoadedPack,
) -> None:
    assert loaded.entity_types[DEPOSIT_ACCOUNT].terminal == {CLOSED}


def test_openings_are_filled_accepted_and_of_both_kinds(
    loaded: LoadedPack,
) -> None:
    kinds: set[ValueClass] = set()

    for seed in range(5):
        unfilled = InitCommand(1, "CLIENT", OPEN_DEPOSIT_ACCOUNT, writes={})
        filled = Factory(seed=seed, pack=loaded).fill(unfilled, Registry())

        assert isinstance(filled, InitCommand)
        outcome = decide(filled, Registry(), loaded, IdAllocator(seed=seed))
        assert not isinstance(outcome, Refusal)
        kinds.add(filled.writes[KIND])

    assert kinds == {CHECKING, SAVINGS}


def _opened(
    loaded: LoadedPack, kind: DepositKind, rate: str, fee: str
) -> tuple[World, MutateCommand, MutateCommand]:
    """A world holding one account, and a reprice and a fee change of it."""

    world = World(loaded)
    products = CHECKING_PRODUCTS if kind == CHECKING else SAVINGS_PRODUCTS
    writes: Mapping[str, ValueClass] = {
        KIND: kind,
        LAST_FOUR: LastFour("4471"),
        PRODUCT_NAME: ProductName(products[0]),
        HAS_INTEREST_RATE: InterestRate(Decimal(rate)),
        HAS_MONTHLY_FEE: MonetaryAmount(Decimal(fee)),
        HAS_STATUS: ACTIVE,
    }
    account = created_id(
        world.accept(
            InitCommand(1, "CLIENT", OPEN_DEPOSIT_ACCOUNT, writes=writes)
        )
    )

    return (
        world,
        MutateCommand(2, "BANK", REPRICE_DEPOSIT_ACCOUNT, referent=account),
        MutateCommand(2, "BANK", CHANGE_ACCOUNT_FEE, referent=account),
    )


# Each account opens at an end of its kind's range, where a step drawn from
# the other kind's range would leave it.
@pytest.mark.parametrize(
    ("kind", "rate", "rates"),
    [(CHECKING, "0.50", CHECKING_RATES), (SAVINGS, "4.50", SAVINGS_RATES)],
)
def test_a_repricing_steps_within_its_kinds_range(
    loaded: LoadedPack, kind: DepositKind, rate: str, rates: Range[InterestRate]
) -> None:
    world, reprice, _ = _opened(loaded, kind, rate, "5")

    for seed in SEEDS:
        filled = Factory(seed=seed, pack=loaded).fill(reprice, world.registry)

        assert isinstance(filled, MutateCommand)
        assert isinstance(filled.value, InterestRate)
        moved = abs(filled.value.payload - Decimal(rate))
        assert RATE_STEP_MIN <= moved <= RATE_STEP_MAX
        assert rates.index_of(filled.value) is not None
        assert not isinstance(world.decide(filled), Refusal)


def test_a_fee_change_draws_another_fee_from_the_list(
    loaded: LoadedPack,
) -> None:
    world, _, change_fee = _opened(loaded, SAVINGS, "1.00", "5")

    for seed in SEEDS:
        filled = Factory(seed=seed, pack=loaded).fill(
            change_fee, world.registry
        )

        assert isinstance(filled, MutateCommand)
        assert filled.value in MONTHLY_FEES.options
        assert filled.value != MonetaryAmount(Decimal("5"))
        assert not isinstance(world.decide(filled), Refusal)


def _persona_names() -> set[str]:
    names: set[str] = set()
    for speaker in PACK.dialogue.speakers:
        text = (PACK.folder / speaker.personas).read_text(encoding="utf-8")
        names |= {json.loads(line)["name"] for line in text.splitlines()}

    return names


# The load check covers declared pools only; this also covers the lists
# pools will be built from, until the counterparty pools are declared.
def test_no_persona_is_named_like_a_pool_member() -> None:
    members = (
        CHECKING_PRODUCTS
        + SAVINGS_PRODUCTS
        + CARD_PRODUCTS
        + MERCHANTS
        + PAYERS
        + BILLERS
        + RECIPIENTS
    )
    folded = {member.casefold() for member in members}
    names = {name.casefold() for name in _persona_names()}

    assert names
    assert names & folded == set()
