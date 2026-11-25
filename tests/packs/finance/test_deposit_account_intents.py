import pytest

from mbench.packs.checks import Check, PackLoadError
from mbench.packs.finance.behaviour import (
    ACCOUNT,
    CARDS,
    DEPOSIT_ACCOUNT_INTENTS,
)
from mbench.packs.finance.values import ACTIVE, FROZEN
from mbench.packs.finance.world import (
    CHANGE_ACCOUNT_FEE,
    CLOSE_CARD,
    CLOSE_DEPOSIT_ACCOUNT,
    DEPOSIT_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    HAS_STATUS,
    OPEN_DEPOSIT_ACCOUNT,
    PAYMENT_CARD,
    REPRICE_DEPOSIT_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
)
from mbench.packs.spec import (
    Eta,
    LoadedEventStep,
    LoadedIntent,
    LoadedPack,
    LoadedRole,
    RoleFilter,
    Then,
    Window,
)
from tests.packs.finance.partial import (
    LATER_INTENT_CHECKS,
    load_partial,
    partial_load_error,
)

CLIENT = "CLIENT"
BANK = "BANK"


def _filter(intent: str, role: str) -> str:
    """The name the loader gives the role's filter."""

    return f"{intent}.{role}"


@pytest.fixture(scope="module")
def partial() -> LoadedPack:
    """The finance pack with the deposit-account intents attached."""

    return load_partial(*DEPOSIT_ACCOUNT_INTENTS)


@pytest.fixture(scope="module")
def error() -> PackLoadError:
    """The error the full load of that pack raises."""

    return partial_load_error(*DEPOSIT_ACCOUNT_INTENTS)


def _account_role(intent: str) -> LoadedRole:
    """The intent's deposit-account role, filtered under its own name."""

    return LoadedRole(DEPOSIT_ACCOUNT, filter=_filter(intent, ACCOUNT))


def test_the_load_fails_only_checks_later_intents_meet(
    error: PackLoadError,
) -> None:
    assert error.checks <= LATER_INTENT_CHECKS


def test_no_action_type_the_deposit_account_intents_use_is_unused(
    partial: LoadedPack, error: PackLoadError
) -> None:
    used = {
        step.action_type
        for intent in DEPOSIT_ACCOUNT_INTENTS
        for step in partial.intents[intent.name].steps
        if isinstance(step, LoadedEventStep)
    }

    unused = {
        name
        for failure in error.failures
        if failure.check is Check.EVERY_ACTION_TYPE_USED
        for name in failure.names
    }
    assert unused
    assert not used & unused


def test_opening_a_deposit_account_creates_it_in_one_client_step(
    partial: LoadedPack,
) -> None:
    name = "open_deposit_account"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={},
        steps=(
            LoadedEventStep(
                OPEN_DEPOSIT_ACCOUNT, initiator=CLIENT, creates=ACCOUNT
            ),
        ),
    )


@pytest.mark.parametrize(
    ("name", "action_type"),
    [
        pytest.param("deposit_rate_change", REPRICE_DEPOSIT_ACCOUNT, id="rate"),
        pytest.param("account_fee_change", CHANGE_ACCOUNT_FEE, id="fee"),
    ],
)
def test_the_bank_changes_a_live_accounts_terms_by_letter(
    partial: LoadedPack, name: str, action_type: str
) -> None:
    assert partial.intents[name] == LoadedIntent(
        name,
        roles={ACCOUNT: _account_role(name)},
        steps=(
            LoadedEventStep(
                action_type,
                initiator=BANK,
                referent=ACCOUNT,
                source="letter",
            ),
        ),
    )
    assert partial.role_filters[_filter(name, ACCOUNT)] == RoleFilter(
        _filter(name, ACCOUNT), DEPOSIT_ACCOUNT, live=True
    )


def test_a_freeze_on_an_active_account_forces_its_unfreeze(
    partial: LoadedPack,
) -> None:
    name = "deposit_account_freeze"
    intent = partial.intents[name]

    assert intent == LoadedIntent(
        name,
        roles={ACCOUNT: _account_role(name)},
        steps=(
            LoadedEventStep(
                FREEZE_DEPOSIT_ACCOUNT, initiator=BANK, referent=ACCOUNT
            ),
            LoadedEventStep(
                UNFREEZE_DEPOSIT_ACCOUNT,
                initiator=BANK,
                referent=ACCOUNT,
                window=Window(1, 3, Then.FORCE),
                eta=Eta(3, 30),
            ),
        ),
    )
    assert partial.role_filters[_filter(name, ACCOUNT)] == RoleFilter(
        _filter(name, ACCOUNT),
        DEPOSIT_ACCOUNT,
        values={HAS_STATUS: frozenset({ACTIVE})},
    )


def test_closing_an_account_closes_each_live_card_on_it_first(
    partial: LoadedPack,
) -> None:
    name = "close_deposit_account"
    intent = partial.intents[name]

    assert intent == LoadedIntent(
        name,
        roles={
            ACCOUNT: _account_role(name),
            CARDS: LoadedRole(
                PAYMENT_CARD, each=True, filter=_filter(name, CARDS)
            ),
        },
        steps=(
            LoadedEventStep(CLOSE_CARD, initiator=CLIENT, referent=CARDS),
            LoadedEventStep(
                CLOSE_DEPOSIT_ACCOUNT, initiator=CLIENT, referent=ACCOUNT
            ),
        ),
    )
    assert intent.step_groups == ((0, 1),)


def test_a_closing_account_is_active_or_frozen_and_its_cards_live(
    partial: LoadedPack,
) -> None:
    name = "close_deposit_account"

    assert partial.role_filters[_filter(name, ACCOUNT)] == RoleFilter(
        _filter(name, ACCOUNT),
        DEPOSIT_ACCOUNT,
        values={HAS_STATUS: frozenset({ACTIVE, FROZEN})},
    )
    assert partial.role_filters[_filter(name, CARDS)] == RoleFilter(
        _filter(name, CARDS), PAYMENT_CARD, live=True, of=ACCOUNT
    )
