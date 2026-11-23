from decimal import Decimal

import pytest

from mbench.core.folds.registry import true_value
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand, MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.values.factory import Factory
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Range
from mbench.packs.finance import PACK
from mbench.packs.finance.samplers import (
    APR_STEP_MAX,
    APR_STEP_MIN,
    APRS,
    CREDIT_LIMITS,
    LIMIT_STEP_MAX,
    LIMIT_STEP_MIN,
)
from mbench.packs.finance.values import (
    ACTIVE,
    CLOSED,
    CREDIT,
    DEBIT,
    FROZEN,
    INACTIVE,
    LOCKED,
    InterestRate,
    LifecycleStatus,
    MonetaryAmount,
)
from mbench.packs.finance.world import (
    ACTIVATE_CARD,
    CARD_ACCOUNT,
    CARD_TYPE,
    CHANGE_CREDIT_LIMIT,
    CLOSE_CARD,
    CLOSE_CARD_ACCOUNT,
    FREEZE_CARD_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    HAS_CREDIT_LIMIT,
    HAS_INTEREST_RATE,
    HAS_STATUS,
    ISSUE_CARD,
    ISSUE_REPLACEMENT_CARD,
    LOCK_CARD,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    REPLACES,
    REPRICE_CARD_ACCOUNT,
    UNFREEZE_CARD_ACCOUNT,
    UNLOCK_CARD,
)
from mbench.packs.loader import load
from mbench.packs.spec import InitAction, LoadedPack
from tests.core.world import (
    ISSUED_IN,
    OPENED_IN,
    REPLACED_IN,
    World,
    created_id,
)

SEEDS = range(20)

# The account type a card is issued on, and the card type it derives.
CARD_TYPE_BY_ACCOUNT = [
    (OPEN_CARD_ACCOUNT, CREDIT),
    (OPEN_DEPOSIT_ACCOUNT, DEBIT),
]


@pytest.fixture(scope="module")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load(PACK)


@pytest.mark.parametrize(
    ("init", "entry"),
    [
        (OPEN_CARD_ACCOUNT, ACTIVE),
        (ISSUE_CARD, INACTIVE),
        (ISSUE_REPLACEMENT_CARD, INACTIVE),
    ],
)
def test_each_init_enters_its_types_entry_status(
    loaded: LoadedPack, init: str, entry: LifecycleStatus
) -> None:
    action = loaded.action_types[init]

    assert isinstance(action, InitAction)
    assert action.fixes[HAS_STATUS] == entry


@pytest.mark.parametrize("entity_type", [CARD_ACCOUNT, PAYMENT_CARD])
def test_each_types_only_terminal_status_is_closed(
    loaded: LoadedPack, entity_type: str
) -> None:
    assert loaded.entity_types[entity_type].terminal == {CLOSED}


# Every transition each move makes, so a move missing a source status
# shows here.
@pytest.mark.parametrize(
    ("entity_type", "before", "after", "move"),
    [
        (CARD_ACCOUNT, ACTIVE, FROZEN, FREEZE_CARD_ACCOUNT),
        (CARD_ACCOUNT, FROZEN, ACTIVE, UNFREEZE_CARD_ACCOUNT),
        (CARD_ACCOUNT, ACTIVE, CLOSED, CLOSE_CARD_ACCOUNT),
        (CARD_ACCOUNT, FROZEN, CLOSED, CLOSE_CARD_ACCOUNT),
        (PAYMENT_CARD, INACTIVE, ACTIVE, ACTIVATE_CARD),
        (PAYMENT_CARD, ACTIVE, LOCKED, LOCK_CARD),
        (PAYMENT_CARD, LOCKED, ACTIVE, UNLOCK_CARD),
        (PAYMENT_CARD, INACTIVE, CLOSED, CLOSE_CARD),
        (PAYMENT_CARD, ACTIVE, CLOSED, CLOSE_CARD),
        (PAYMENT_CARD, LOCKED, CLOSED, CLOSE_CARD),
    ],
)
def test_each_status_move_is_found_for_its_transition(
    loaded: LoadedPack,
    entity_type: str,
    before: LifecycleStatus,
    after: LifecycleStatus,
    move: str,
) -> None:
    action = loaded.action_for(entity_type, HAS_STATUS, (before, after))

    assert action is not None
    assert action.name == move


def _created_by(world: World, factory: Factory, command: InitCommand) -> NodeId:
    """The id of the entity the command creates, its values drawn."""

    filled = factory.fill(command, world.registry)
    assert isinstance(filled, InitCommand)

    return created_id(world.accept(filled))


def _opened(world: World, factory: Factory, init: str) -> NodeId:
    """The id of a new account the INIT opens, its values drawn."""

    command = InitCommand(OPENED_IN, "CLIENT", init, writes={})

    return _created_by(world, factory, command)


def _issued(world: World, factory: Factory, account: NodeId) -> NodeId:
    """The id of a new card on the account, its values drawn."""

    command = InitCommand(
        ISSUED_IN,
        "BANK",
        ISSUE_CARD,
        writes={},
        links={HAS_CORRESPONDING_ACCOUNT: account},
    )

    return _created_by(world, factory, command)


def _value(world: World, entity: NodeId, relation: str) -> ValueClass | None:
    """The entity's current value of the relation."""

    entry = world.registry.entry(entity)
    assert entry is not None

    return true_value(entry, relation)


@pytest.mark.parametrize(
    ("mutate", "relation", "grid", "step_min", "step_max"),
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
    grid: Range[InterestRate] | Range[MonetaryAmount],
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
        assert grid.index_of(filled.value) is not None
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

    replacement = _created_by(world, factory, command)

    entry = world.registry.entry(replacement)
    assert entry is not None
    assert true_value(entry, CARD_TYPE) == card_type
    assert entry.links[HAS_CORRESPONDING_ACCOUNT] == account
