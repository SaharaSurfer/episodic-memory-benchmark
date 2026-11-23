import pytest

from mbench.core.legality.predicate import Reason, Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand
from mbench.core.values.factory import Factory
from mbench.packs.finance import PACK
from mbench.packs.finance.values import (
    APPROVED,
    CARD_REQUEST,
    CLOSED,
    DENIED,
    DISPUTE,
    FRAUD_REPORT,
    OPEN,
    UNDER_REVIEW,
    CaseKind,
    LifecycleStatus,
)
from mbench.packs.finance.world import (
    APPLIES_TO_ACCOUNT,
    APPROVE_CASE,
    CARD_ACCOUNT,
    CLOSE_CASE,
    DENY_CASE,
    DEPOSIT_ACCOUNT,
    FILE_DISPUTE,
    HAS_CORRESPONDING_ACCOUNT,
    HAS_STATUS,
    IS_ABOUT,
    ISSUE_CARD,
    KIND,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    POST_TRANSACTION,
    REPORT_FRAUD,
    REQUEST_CARD,
    REVIEW_CASE,
    SERVICE_CASE,
    TRANSACTION,
)
from mbench.packs.loader import load
from mbench.packs.spec import InitAction, LoadedPack
from tests.core.world import (
    ISSUED_IN,
    OPENED_IN,
    REPORTED_IN,
    World,
    created_id,
)

# The kind each case INIT fixes.
KIND_BY_INIT = {
    FILE_DISPUTE: DISPUTE,
    REPORT_FRAUD: FRAUD_REPORT,
    REQUEST_CARD: CARD_REQUEST,
}
CASE_INITS = list(KIND_BY_INIT)

# The types a case may be about.
ENDPOINT_TYPES = [TRANSACTION, PAYMENT_CARD, DEPOSIT_ACCOUNT]


@pytest.fixture(scope="module")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load(PACK)


@pytest.mark.parametrize(("init", "kind"), KIND_BY_INIT.items())
def test_each_case_init_opens_a_case_of_its_own_kind(
    loaded: LoadedPack, init: str, kind: CaseKind
) -> None:
    action = loaded.action_types[init]

    assert isinstance(action, InitAction)
    assert action.fixes[HAS_STATUS] == OPEN
    assert action.fixes[KIND] == kind


def test_a_cases_only_terminal_status_is_closed(loaded: LoadedPack) -> None:
    assert loaded.entity_types[SERVICE_CASE].terminal == {CLOSED}


@pytest.mark.parametrize(
    ("before", "after", "move"),
    [
        (OPEN, UNDER_REVIEW, REVIEW_CASE),
        # An appeal.
        (DENIED, UNDER_REVIEW, REVIEW_CASE),
        (UNDER_REVIEW, APPROVED, APPROVE_CASE),
        (UNDER_REVIEW, DENIED, DENY_CASE),
        (OPEN, CLOSED, CLOSE_CASE),
        (UNDER_REVIEW, CLOSED, CLOSE_CASE),
        (APPROVED, CLOSED, CLOSE_CASE),
        (DENIED, CLOSED, CLOSE_CASE),
    ],
)
def test_each_status_move_is_found_for_its_transition(
    loaded: LoadedPack,
    before: LifecycleStatus,
    after: LifecycleStatus,
    move: str,
) -> None:
    action = loaded.action_for(SERVICE_CASE, HAS_STATUS, (before, after))

    assert action is not None
    assert action.name == move


def _accepted(world: World, factory: Factory, command: InitCommand) -> NodeId:
    """The id of the entity the command creates, its values drawn."""

    filled = factory.fill(command, world.registry)
    assert isinstance(filled, InitCommand)

    return created_id(world.accept(filled))


def _world_of_endpoints(
    loaded: LoadedPack,
) -> tuple[World, Factory, dict[str, NodeId]]:
    """A world holding one entity per type, with the factory that drew them."""

    world = World(loaded)
    factory = Factory(seed=0, pack=loaded)

    account = _accepted(
        world,
        factory,
        InitCommand(OPENED_IN, "CLIENT", OPEN_DEPOSIT_ACCOUNT, writes={}),
    )
    card_account = _accepted(
        world,
        factory,
        InitCommand(OPENED_IN, "CLIENT", OPEN_CARD_ACCOUNT, writes={}),
    )
    transaction = _accepted(
        world,
        factory,
        InitCommand(
            ISSUED_IN,
            "CLIENT",
            POST_TRANSACTION,
            writes={},
            links={APPLIES_TO_ACCOUNT: account},
        ),
    )
    card = _accepted(
        world,
        factory,
        InitCommand(
            ISSUED_IN,
            "BANK",
            ISSUE_CARD,
            writes={},
            links={HAS_CORRESPONDING_ACCOUNT: account},
        ),
    )

    return (
        world,
        factory,
        {
            DEPOSIT_ACCOUNT: account,
            CARD_ACCOUNT: card_account,
            TRANSACTION: transaction,
            PAYMENT_CARD: card,
        },
    )


def _decided(
    loaded: LoadedPack, init: str, endpoint_type: str
) -> AcceptedCommand | Refusal:
    """The case INIT about an entity of the type, filled and decided."""

    world, factory, endpoints = _world_of_endpoints(loaded)
    unfilled = InitCommand(
        REPORTED_IN,
        "CLIENT",
        init,
        writes={},
        links={IS_ABOUT: endpoints[endpoint_type]},
    )
    filled = factory.fill(unfilled, world.registry)
    assert isinstance(filled, InitCommand)

    return world.decide(filled)


# The endpoint conditions of §16.5 are step 3's role filters, not gates, so
# every case INIT takes every type isAbout allows.
@pytest.mark.parametrize("endpoint_type", ENDPOINT_TYPES)
@pytest.mark.parametrize("init", CASE_INITS)
def test_decide_accepts_each_case_init_on_each_endpoint_type(
    loaded: LoadedPack, init: str, endpoint_type: str
) -> None:
    assert not isinstance(_decided(loaded, init, endpoint_type), Refusal)


@pytest.mark.parametrize("init", CASE_INITS)
def test_decide_refuses_a_case_about_a_card_account(
    loaded: LoadedPack, init: str
) -> None:
    outcome = _decided(loaded, init, CARD_ACCOUNT)

    assert outcome == Refusal(Reason.ENDPOINT_WRONG_TYPE)
