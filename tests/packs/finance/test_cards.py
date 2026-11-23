from decimal import Decimal

import pytest

from mbench.core.folds.registry import true_value
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand, MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.values.factory import Factory
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Range
from mbench.packs.finance.samplers import (
    APR_STEP_MAX,
    APR_STEP_MIN,
    APRS,
    CREDIT_LIMITS,
    LIMIT_STEP_MAX,
    LIMIT_STEP_MIN,
)
from mbench.packs.finance.values import (
    CREDIT,
    DEBIT,
    InterestRate,
    MonetaryAmount,
)
from mbench.packs.finance.world import (
    CARD_TYPE,
    CHANGE_CREDIT_LIMIT,
    HAS_CORRESPONDING_ACCOUNT,
    HAS_CREDIT_LIMIT,
    HAS_INTEREST_RATE,
    ISSUE_CARD,
    ISSUE_REPLACEMENT_CARD,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    REPLACES,
    REPRICE_CARD_ACCOUNT,
)
from mbench.packs.spec import LoadedPack
from tests.core.world import (
    ISSUED_IN,
    OPENED_IN,
    REPLACED_IN,
    World,
)
from tests.packs.finance.helpers import SEEDS, created_by

# The account type a card is issued on, and the card type it derives.
CARD_TYPE_BY_ACCOUNT = [
    (OPEN_CARD_ACCOUNT, CREDIT),
    (OPEN_DEPOSIT_ACCOUNT, DEBIT),
]


def _opened(world: World, factory: Factory, init: str) -> NodeId:
    """The id of a new account the INIT opens, its values drawn."""

    command = InitCommand(OPENED_IN, "CLIENT", init, writes={})

    return created_by(world, factory, command)


def _issued(world: World, factory: Factory, account: NodeId) -> NodeId:
    """The id of a new card on the account, its values drawn."""

    command = InitCommand(
        ISSUED_IN,
        "BANK",
        ISSUE_CARD,
        writes={},
        links={HAS_CORRESPONDING_ACCOUNT: account},
    )

    return created_by(world, factory, command)


def _value(world: World, entity: NodeId, relation: str) -> ValueClass | None:
    """The entity's current value of the relation."""

    entry = world.registry.entry(entity)
    assert entry is not None

    return true_value(entry, relation)


@pytest.mark.parametrize(
    ("mutate", "relation", "within", "step_min", "step_max"),
    [
        (
            REPRICE_CARD_ACCOUNT,
            HAS_INTEREST_RATE,
            APRS,
            APR_STEP_MIN,
            APR_STEP_MAX,
        ),
        (
            CHANGE_CREDIT_LIMIT,
            HAS_CREDIT_LIMIT,
            CREDIT_LIMITS,
            LIMIT_STEP_MIN,
            LIMIT_STEP_MAX,
        ),
    ],
)
def test_a_card_accounts_value_change_steps_within_its_range(
    loaded: LoadedPack,
    mutate: str,
    relation: str,
    within: Range[InterestRate] | Range[MonetaryAmount],
    step_min: Decimal,
    step_max: Decimal,
) -> None:
    for seed in SEEDS:
        world = World(loaded)
        factory = Factory(seed=seed, pack=loaded)
        account = _opened(world, factory, OPEN_CARD_ACCOUNT)
        before = _value(world, account, relation)
        assert isinstance(before, InterestRate | MonetaryAmount)
        unfilled = MutateCommand(ISSUED_IN, "BANK", mutate, referent=account)

        filled = factory.fill(unfilled, world.registry)

        assert isinstance(filled, MutateCommand)
        assert isinstance(filled.value, InterestRate | MonetaryAmount)
        moved = abs(filled.value.payload - before.payload)
        assert step_min <= moved <= step_max
        assert within.index_of(filled.value) is not None
        assert not isinstance(world.decide(filled), Refusal)


@pytest.mark.parametrize(("init", "card_type"), CARD_TYPE_BY_ACCOUNT)
def test_a_card_takes_its_type_from_its_accounts_type(
    loaded: LoadedPack, init: str, card_type: ValueClass
) -> None:
    world = World(loaded)
    factory = Factory(seed=0, pack=loaded)
    account = _opened(world, factory, init)

    card = _issued(world, factory, account)

    assert _value(world, card, CARD_TYPE) == card_type


@pytest.mark.parametrize(("init", "card_type"), CARD_TYPE_BY_ACCOUNT)
def test_a_replacement_copies_its_cards_type_and_account(
    loaded: LoadedPack, init: str, card_type: ValueClass
) -> None:
    world = World(loaded)
    factory = Factory(seed=0, pack=loaded)
    account = _opened(world, factory, init)
    card = _issued(world, factory, account)
    command = InitCommand(
        REPLACED_IN,
        "BANK",
        ISSUE_REPLACEMENT_CARD,
        writes={},
        links={REPLACES: card},
    )

    replacement = created_by(world, factory, command)

    entry = world.registry.entry(replacement)
    assert entry is not None
    assert true_value(entry, CARD_TYPE) == card_type
    assert entry.links[HAS_CORRESPONDING_ACCOUNT] == account
