from mbench.packs.finance.behaviour import ACCOUNT, CARD, CASE, ENTITY, TXN
from mbench.packs.finance.values import ACTIVE, CHECKING, DENIED, POSTED
from mbench.packs.finance.world import (
    ACTIVATE_CARD,
    APPROVE_CASE,
    CLOSE_CASE,
    DENY_CASE,
    DEPOSIT_ACCOUNT,
    FILE_DISPUTE,
    HAS_CORRESPONDING_ACCOUNT,
    HAS_STATUS,
    IS_ABOUT,
    ISSUE_CARD,
    KIND,
    LOCK_CARD,
    PAYMENT_CARD,
    REPORT_FRAUD,
    REQUEST_CARD,
    REVERSE_TRANSACTION,
    REVIEW_CASE,
    SERVICE_CASE,
    TRANSACTION,
)
from mbench.packs.spec import (
    Eta,
    Linker,
    LoadedAlt,
    LoadedDisclosureStep,
    LoadedEventStep,
    LoadedIntent,
    LoadedOneOf,
    LoadedPack,
    LoadedRole,
    LoadedStep,
    RoleFilter,
    Then,
    Window,
)
from tests.packs.finance.partial import BANK, CLIENT, OPERATOR, filter_name

# The first alternative of every decision, approval, is drawn 4 : 1.
APPROVAL_WEIGHT = 4


def _opening(intent: str, action_type: str, about: str) -> LoadedEventStep:
    """The client asking, and the bank opening a case about the role."""

    # The client asks; the operator, speaking for the bank, is the source.
    return LoadedEventStep(
        action_type,
        initiator=CLIENT,
        creates=CASE,
        links={IS_ABOUT: about},
        filters={IS_ABOUT: filter_name(intent, about)},
        source=OPERATOR,
    )


def _case_move(action_type: str) -> LoadedEventStep:
    """The bank moving the case's status."""

    return LoadedEventStep(action_type, initiator=BANK, referent=CASE)


def _review() -> LoadedEventStep:
    """The bank reviewing the case one or two sessions after its opening."""

    return LoadedEventStep(
        REVIEW_CASE,
        initiator=BANK,
        referent=CASE,
        window=Window(1, 2, Then.FORCE),
        eta=Eta(1, 7),
    )


def _decision(eta: Eta, *with_approval: LoadedStep) -> LoadedOneOf:
    """The bank approving, with any steps the approval brings, or denying."""

    return LoadedOneOf(
        (
            LoadedAlt(
                (_case_move(APPROVE_CASE), *with_approval), APPROVAL_WEIGHT
            ),
            LoadedAlt((_case_move(DENY_CASE),), 1),
        ),
        window=Window(1, 3, Then.FORCE),
        eta=eta,
    )


def _close() -> LoadedEventStep:
    """The bank closing the case after its decision."""

    return LoadedEventStep(
        CLOSE_CASE,
        initiator=BANK,
        referent=CASE,
        window=Window(1, 2, Then.FORCE),
        eta=Eta(1, 10),
    )


def test_a_dispute_reverses_the_charge_if_approved(
    partial: LoadedPack,
) -> None:
    name = "dispute_a_charge"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={TXN: LoadedRole(TRANSACTION, filter=filter_name(name, TXN))},
        steps=(
            _opening(name, FILE_DISPUTE, TXN),
            _review(),
            _decision(
                Eta(3, 45),
                LoadedEventStep(
                    REVERSE_TRANSACTION, initiator=BANK, referent=TXN
                ),
            ),
            _close(),
        ),
    )
    assert partial.role_filters[filter_name(name, TXN)] == RoleFilter(
        filter_name(name, TXN),
        TRANSACTION,
        values={HAS_STATUS: frozenset({POSTED})},
    )


def test_a_fraud_report_has_the_bank_lock_the_card_as_the_case_opens(
    partial: LoadedPack,
) -> None:
    name = "report_card_fraud"
    intent = partial.intents[name]

    assert intent == LoadedIntent(
        name,
        roles={CARD: LoadedRole(PAYMENT_CARD, filter=filter_name(name, CARD))},
        steps=(
            _opening(name, REPORT_FRAUD, CARD),
            LoadedEventStep(LOCK_CARD, initiator=BANK, referent=CARD),
            _review(),
            _decision(Eta(1, 10)),
            _close(),
        ),
    )
    assert intent.step_groups == ((0, 1), (2,), (3,), (4,))
    assert partial.role_filters[filter_name(name, CARD)] == RoleFilter(
        filter_name(name, CARD),
        PAYMENT_CARD,
        values={HAS_STATUS: frozenset({ACTIVE})},
    )


def test_an_appeal_has_the_client_reopen_a_denied_case_for_a_decision(
    partial: LoadedPack,
) -> None:
    name = "appeal_denied_case"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={CASE: LoadedRole(SERVICE_CASE, filter=filter_name(name, CASE))},
        steps=(
            LoadedEventStep(REVIEW_CASE, initiator=CLIENT, referent=CASE),
            _decision(Eta(3, 30)),
        ),
    )
    assert partial.role_filters[filter_name(name, CASE)] == RoleFilter(
        filter_name(name, CASE),
        SERVICE_CASE,
        values={HAS_STATUS: frozenset({DENIED})},
    )


def test_a_debit_card_request_issues_the_card_only_on_approval(
    partial: LoadedPack,
) -> None:
    name = "request_debit_card"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={
            ACCOUNT: LoadedRole(
                DEPOSIT_ACCOUNT, filter=filter_name(name, ACCOUNT)
            )
        },
        steps=(
            _opening(name, REQUEST_CARD, ACCOUNT),
            _review(),
            # The issue names the account's filter again, so an account
            # that got a card or closed meanwhile leaves only the denial.
            _decision(
                Eta(1, 10),
                LoadedEventStep(
                    ISSUE_CARD,
                    initiator=BANK,
                    creates=CARD,
                    links={HAS_CORRESPONDING_ACCOUNT: ACCOUNT},
                    filters={
                        HAS_CORRESPONDING_ACCOUNT: filter_name(name, ACCOUNT)
                    },
                ),
            ),
            _close(),
            LoadedEventStep(
                ACTIVATE_CARD,
                initiator=CLIENT,
                referent=CARD,
                window=Window(1, 2, Then.DROP),
                eta=Eta(5, None),
            ),
        ),
    )
    assert partial.role_filters[filter_name(name, ACCOUNT)] == RoleFilter(
        filter_name(name, ACCOUNT),
        DEPOSIT_ACCOUNT,
        values={KIND: frozenset({CHECKING})},
        live=True,
        no_live_linkers=(Linker(PAYMENT_CARD, HAS_CORRESPONDING_ACCOUNT),),
    )


def test_asking_about_binds_any_live_entity_with_the_operator_as_source(
    partial: LoadedPack,
) -> None:
    name = "ask_about"

    assert partial.intents[name] == LoadedIntent(
        name,
        roles={ENTITY: LoadedRole(None, filter=filter_name(name, ENTITY))},
        steps=(
            LoadedDisclosureStep(ENTITY, initiator=CLIENT, source=OPERATOR),
        ),
    )
    assert partial.role_filters[filter_name(name, ENTITY)] == RoleFilter(
        filter_name(name, ENTITY), None, live=True
    )
