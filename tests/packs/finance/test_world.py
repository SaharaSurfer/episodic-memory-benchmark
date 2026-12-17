from collections import Counter
from enum import Enum

import pytest

from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.values.factory import Factory
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import PACK
from mbench.packs.finance.values import (
    ACTIVE,
    APPROVED,
    CANCELLED,
    CLOSED,
    DENIED,
    FROZEN,
    INACTIVE,
    LOCKED,
    OPEN,
    PENDING,
    POSTED,
    REVERSED,
    SCHEDULED,
    UNDER_REVIEW,
)
from mbench.packs.finance.world import (
    ACTIVATE_CARD,
    APPLIES_TO_ACCOUNT,
    APPROVE_CASE,
    CANCEL_SCHEDULED_PAYMENT,
    CARD_ACCOUNT,
    CLOSE_CARD,
    CLOSE_CARD_ACCOUNT,
    CLOSE_CASE,
    CLOSE_DEPOSIT_ACCOUNT,
    DENY_CASE,
    DEPOSIT_ACCOUNT,
    EFFECTIVE_DATE,
    FILE_DISPUTE,
    FREEZE_CARD_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    IS_ABOUT,
    ISSUE_CARD,
    ISSUE_REPLACEMENT_CARD,
    LOCK_CARD,
    OPEN_CARD_ACCOUNT,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    POST_CARD_TRANSACTION,
    POST_TRANSACTION,
    PROCESS_SCHEDULED_PAYMENT,
    REPLACES,
    REPORT_FRAUD,
    REQUEST_CARD,
    REVERSE_TRANSACTION,
    REVIEW_CASE,
    SCHEDULE_PAYMENT,
    SEND_PAYMENT,
    SERVICE_CASE,
    SETTLE_TRANSACTION,
    TRANSACTION,
    UNFREEZE_CARD_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
    UNLOCK_CARD,
)
from mbench.packs.spec import InitAction, LoadedPack, MutateAction
from tests.core.world import (
    ISSUED_IN,
    OPENED_IN,
    REPORTED_IN,
    World,
)
from tests.packs.finance.helpers import created_by

# Per INIT, the type it creates and the status it enters with.
ENTRY_BY_INIT = {
    OPEN_DEPOSIT_ACCOUNT: (DEPOSIT_ACCOUNT, ACTIVE),
    OPEN_CARD_ACCOUNT: (CARD_ACCOUNT, ACTIVE),
    ISSUE_CARD: (PAYMENT_CARD, INACTIVE),
    ISSUE_REPLACEMENT_CARD: (PAYMENT_CARD, INACTIVE),
    POST_CARD_TRANSACTION: (TRANSACTION, POSTED),
    POST_TRANSACTION: (TRANSACTION, POSTED),
    SEND_PAYMENT: (TRANSACTION, PENDING),
    SCHEDULE_PAYMENT: (TRANSACTION, SCHEDULED),
    FILE_DISPUTE: (SERVICE_CASE, OPEN),
    REPORT_FRAUD: (SERVICE_CASE, OPEN),
    REQUEST_CARD: (SERVICE_CASE, OPEN),
}

# Per type, the statuses no move leaves.
TERMINAL_BY_TYPE = {
    DEPOSIT_ACCOUNT: {CLOSED},
    CARD_ACCOUNT: {CLOSED},
    PAYMENT_CARD: {CLOSED},
    TRANSACTION: {REVERSED, CANCELLED},
    SERVICE_CASE: {CLOSED},
}

# Every status move: its type, the statuses it leaves and the one it enters.
STATUS_MOVES = {
    FREEZE_DEPOSIT_ACCOUNT: (DEPOSIT_ACCOUNT, {ACTIVE}, FROZEN),
    UNFREEZE_DEPOSIT_ACCOUNT: (DEPOSIT_ACCOUNT, {FROZEN}, ACTIVE),
    CLOSE_DEPOSIT_ACCOUNT: (DEPOSIT_ACCOUNT, {ACTIVE, FROZEN}, CLOSED),
    FREEZE_CARD_ACCOUNT: (CARD_ACCOUNT, {ACTIVE}, FROZEN),
    UNFREEZE_CARD_ACCOUNT: (CARD_ACCOUNT, {FROZEN}, ACTIVE),
    CLOSE_CARD_ACCOUNT: (CARD_ACCOUNT, {ACTIVE, FROZEN}, CLOSED),
    ACTIVATE_CARD: (PAYMENT_CARD, {INACTIVE}, ACTIVE),
    LOCK_CARD: (PAYMENT_CARD, {ACTIVE}, LOCKED),
    UNLOCK_CARD: (PAYMENT_CARD, {LOCKED}, ACTIVE),
    CLOSE_CARD: (PAYMENT_CARD, {INACTIVE, ACTIVE, LOCKED}, CLOSED),
    PROCESS_SCHEDULED_PAYMENT: (TRANSACTION, {SCHEDULED}, PENDING),
    CANCEL_SCHEDULED_PAYMENT: (TRANSACTION, {SCHEDULED}, CANCELLED),
    SETTLE_TRANSACTION: (TRANSACTION, {PENDING}, POSTED),
    REVERSE_TRANSACTION: (TRANSACTION, {POSTED}, REVERSED),
    REVIEW_CASE: (SERVICE_CASE, {OPEN, DENIED}, UNDER_REVIEW),
    APPROVE_CASE: (SERVICE_CASE, {UNDER_REVIEW}, APPROVED),
    DENY_CASE: (SERVICE_CASE, {UNDER_REVIEW}, DENIED),
    CLOSE_CASE: (
        SERVICE_CASE,
        {OPEN, UNDER_REVIEW, APPROVED, DENIED},
        CLOSED,
    ),
}

# Every (type, before, after, move) the status moves give, one per row and
# named by its move and statuses.
TRANSITIONS = [
    pytest.param(
        entity_type,
        before,
        after,
        move,
        id=f"{move}:{before.payload}->{after.payload}",
    )
    for move, (entity_type, sources, after) in STATUS_MOVES.items()
    for before in sorted(sources, key=str)
]

# Every link: the type it goes from and the types it may reach.
LINKS = {
    HAS_CORRESPONDING_ACCOUNT: (
        PAYMENT_CARD,
        {DEPOSIT_ACCOUNT, CARD_ACCOUNT},
    ),
    REPLACES: (PAYMENT_CARD, {PAYMENT_CARD}),
    APPLIES_TO_ACCOUNT: (TRANSACTION, {DEPOSIT_ACCOUNT, CARD_ACCOUNT}),
    IS_ABOUT: (SERVICE_CASE, {TRANSACTION, PAYMENT_CARD, DEPOSIT_ACCOUNT}),
}

# Per type, how many of its relations a question may ask: sixteen in all.
ASKABLE_BY_TYPE = {
    DEPOSIT_ACCOUNT: 4,
    CARD_ACCOUNT: 6,
    PAYMENT_CARD: 1,
    TRANSACTION: 4,
    SERVICE_CASE: 1,
}

# Every INIT in an order that creates each endpoint before its use: the
# session, the initiator, and the link it sets with the INIT whose entity
# that link reaches.
SMOKE_ORDER: list[tuple[str, int, str, tuple[str, str] | None]] = [
    (OPEN_DEPOSIT_ACCOUNT, OPENED_IN, "CLIENT", None),
    (OPEN_CARD_ACCOUNT, OPENED_IN, "CLIENT", None),
    (
        ISSUE_CARD,
        ISSUED_IN,
        "BANK",
        (HAS_CORRESPONDING_ACCOUNT, OPEN_DEPOSIT_ACCOUNT),
    ),
    (ISSUE_REPLACEMENT_CARD, ISSUED_IN, "BANK", (REPLACES, ISSUE_CARD)),
    (
        POST_CARD_TRANSACTION,
        ISSUED_IN,
        "CLIENT",
        (APPLIES_TO_ACCOUNT, OPEN_CARD_ACCOUNT),
    ),
    (
        POST_TRANSACTION,
        ISSUED_IN,
        "CLIENT",
        (APPLIES_TO_ACCOUNT, OPEN_DEPOSIT_ACCOUNT),
    ),
    (
        SEND_PAYMENT,
        ISSUED_IN,
        "CLIENT",
        (APPLIES_TO_ACCOUNT, OPEN_DEPOSIT_ACCOUNT),
    ),
    (
        SCHEDULE_PAYMENT,
        ISSUED_IN,
        "CLIENT",
        (APPLIES_TO_ACCOUNT, OPEN_DEPOSIT_ACCOUNT),
    ),
    (FILE_DISPUTE, REPORTED_IN, "CLIENT", (IS_ABOUT, POST_TRANSACTION)),
    (REPORT_FRAUD, REPORTED_IN, "CLIENT", (IS_ABOUT, ISSUE_CARD)),
    (REQUEST_CARD, REPORTED_IN, "CLIENT", (IS_ABOUT, OPEN_DEPOSIT_ACCOUNT)),
]


class ActionKind(Enum):
    """The three kinds of ActionType a pack declares."""

    INIT = "init"
    VALUE_MUTATE = "value mutate"
    STATUS_MOVE = "status move"


def _kind_of(loaded: LoadedPack, action: str) -> ActionKind:
    """Whether the ActionType is an INIT, a value MUTATE or a status move."""

    found = loaded.action_types[action]
    if isinstance(found, InitAction):
        return ActionKind.INIT

    status = loaded.entity_types[found.referent_type].status
    if found.relation == status:
        return ActionKind.STATUS_MOVE
    return ActionKind.VALUE_MUTATE


def test_the_world_has_33_actions_split_by_kind(loaded: LoadedPack) -> None:
    kinds = Counter(_kind_of(loaded, name) for name in loaded.action_types)

    assert kinds == {
        ActionKind.INIT: 11,
        ActionKind.VALUE_MUTATE: 4,
        ActionKind.STATUS_MOVE: 18,
    }


def test_the_world_has_four_links_with_their_targets(
    loaded: LoadedPack,
) -> None:
    links = {
        link: (entity_type.name, set(targets))
        for entity_type in loaded.entity_types.values()
        for link, targets in entity_type.links.items()
    }

    assert links == LINKS


# Its keys also pin the five types.
def test_the_world_has_sixteen_askable_relations() -> None:
    askable = {
        block.name: sum(rel.askable for rel in block.relations.values())
        for block in PACK.types
    }

    assert askable == ASKABLE_BY_TYPE


def test_only_a_transaction_has_an_own_date_its_effective_date(
    loaded: LoadedPack,
) -> None:
    own_dates = {
        name: entity_type.own_date
        for name, entity_type in loaded.entity_types.items()
        if entity_type.own_date is not None
    }

    # Said beside its events in both twins, it can date them apart from
    # the session saying them.
    assert own_dates == {TRANSACTION: EFFECTIVE_DATE}


def test_each_init_creates_its_type_in_its_entry_status(
    loaded: LoadedPack,
) -> None:
    entries = {}
    for action in loaded.action_types.values():
        if isinstance(action, InitAction):
            status = loaded.entity_types[action.referent_type].status
            assert status is not None
            entries[action.name] = (action.referent_type, action.fixes[status])

    assert entries == ENTRY_BY_INIT


def test_each_types_terminal_statuses_are_those_no_move_leaves(
    loaded: LoadedPack,
) -> None:
    terminal = {
        name: set(entity_type.terminal)
        for name, entity_type in loaded.entity_types.items()
    }

    assert terminal == TERMINAL_BY_TYPE


# The whole table, so a move that gains a source status fails here.
def test_each_status_move_leaves_and_enters_its_own_statuses(
    loaded: LoadedPack,
) -> None:
    moves = {
        action.name: (
            action.referent_type,
            set(action.gate[action.relation]),
            action.fixes,
        )
        for action in loaded.action_types.values()
        if isinstance(action, MutateAction)
        and _kind_of(loaded, action.name) == ActionKind.STATUS_MOVE
    }

    assert moves == STATUS_MOVES


@pytest.mark.parametrize(
    ("entity_type", "before", "after", "move"), TRANSITIONS
)
def test_each_transition_finds_its_move(
    loaded: LoadedPack,
    entity_type: str,
    before: ValueClass,
    after: ValueClass,
    move: str,
) -> None:
    status = loaded.entity_types[entity_type].status
    assert status is not None

    found = loaded.action_for(entity_type, status, (before, after))

    assert found is not None
    assert found.name == move


def test_the_smoke_order_lists_every_init_once(loaded: LoadedPack) -> None:
    inits = [
        name
        for name in loaded.action_types
        if _kind_of(loaded, name) == ActionKind.INIT
    ]

    assert sorted(init for init, *_ in SMOKE_ORDER) == sorted(inits)


@pytest.mark.parametrize("seed", range(5))
def test_one_log_accepts_every_init(loaded: LoadedPack, seed: int) -> None:
    world = World(loaded)
    factory = Factory(seed=seed, pack=loaded)
    created: dict[str, NodeId] = {}

    for init, session, initiator, link in SMOKE_ORDER:
        links = {} if link is None else {link[0]: created[link[1]]}
        command = InitCommand(session, initiator, init, writes={}, links=links)

        created[init] = created_by(world, factory, command)
