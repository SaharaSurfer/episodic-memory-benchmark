import datetime
from typing import get_type_hints

import pytest

from mbench.challenge.construction import Anchor, Selector, TargetSpec
from mbench.challenge.cue import CueEvent, CueForm, DatedCue
from mbench.core.answer_schema import AskedRelation
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import values as finance
from mbench.packs.spec import Direction, Hop, LoadedPack
from mbench.questions.formulation import FormulatedQuestion, formulate
from tests.packs.finance.shapes import load_finance
from tests.testpack import values as testpack
from tests.testpack.pack import LOADED_PACK as TEST_PACK


@pytest.fixture(scope="module")
def finance_pack() -> LoadedPack:
    """The finance pack loaded once, so a load failure fails tests only."""

    return load_finance()


def _latest(selector: Selector) -> TargetSpec:
    """A latest-mode target spec on the selector."""

    return TargetSpec(selector, cue=None)


_SAVINGS_4471 = Anchor(
    "DEPOSIT_ACCOUNT",
    {
        "kind": finance.DepositKind("savings"),
        "lastFour": finance.LastFour("4471"),
    },
)


def test_a_latest_question_at_hops_0_names_the_entity_by_its_mention_text(
    finance_pack: LoadedPack,
) -> None:
    question = formulate(
        _latest(Selector(_SAVINGS_4471, "hasMonthlyFee")), finance_pack
    )

    assert question == FormulatedQuestion(
        "What is the monthly fee on the savings account ending 4471?",
        AskedRelation("DEPOSIT_ACCOUNT", "hasMonthlyFee"),
    )


_CREDIT_CARD_4471 = Anchor(
    "PAYMENT_CARD",
    {
        "cardType": finance.CardType("credit"),
        "lastFour": finance.LastFour("4471"),
    },
)
_DRAWS_ON = Hop("hasCorrespondingAccount", Direction.FORWARD, "CARD_ACCOUNT")


def test_a_hop_with_an_override_is_said_by_the_packs_phrase(
    finance_pack: LoadedPack,
) -> None:
    selector = Selector(_CREDIT_CARD_4471, "hasInterestRate", (_DRAWS_ON,))

    question = formulate(_latest(selector), finance_pack)

    assert question == FormulatedQuestion(
        "What is the APR on the account the credit card ending 4471 draws on?",
        AskedRelation("CARD_ACCOUNT", "hasInterestRate"),
    )


def test_a_hop_with_no_override_is_said_by_the_cores_phrase() -> None:
    fraud_report = Anchor(
        "SERVICE_CASE",
        {
            "kind": testpack.CaseKind("fraud_report"),
            "caseNumber": testpack.ReferenceNumber("30551"),
        },
    )
    about = Hop("isAbout", Direction.FORWARD, "DEPOSIT_ACCOUNT")
    selector = Selector(fraud_report, "hasInterestRate", (about,))

    question = formulate(_latest(selector), TEST_PACK)

    assert question == FormulatedQuestion(
        "What is the interest rate on the account linked to the fraud report"
        " case 30551?",
        AskedRelation("DEPOSIT_ACCOUNT", "hasInterestRate"),
    )


def test_each_hop_wraps_the_phrase_of_the_hops_before_it(
    finance_pack: LoadedPack,
) -> None:
    replaced = Hop("replaces", Direction.FORWARD, "PAYMENT_CARD")
    selector = Selector(
        _CREDIT_CARD_4471, "hasInterestRate", (replaced, _DRAWS_ON)
    )

    question = formulate(_latest(selector), finance_pack)

    assert question == FormulatedQuestion(
        "What is the APR on the account the card the credit card ending 4471"
        " replaced draws on?",
        AskedRelation("CARD_ACCOUNT", "hasInterestRate"),
    )


def test_formulation_takes_the_target_spec_and_the_loaded_pack_only() -> None:
    assert get_type_hints(formulate) == {
        "target_spec": TargetSpec,
        "pack": LoadedPack,
        "return": FormulatedQuestion,
    }


_4_AUGUST_2022 = datetime.date(2022, 8, 4)


def test_a_coarse_cue_names_the_conversation_by_its_month_and_year(
    finance_pack: LoadedPack,
) -> None:
    target_spec = TargetSpec(
        Selector(_SAVINGS_4471, "hasMonthlyFee"),
        DatedCue(CueForm.COARSE, _4_AUGUST_2022),
    )

    question = formulate(target_spec, finance_pack)

    assert question == FormulatedQuestion(
        "What was the monthly fee on the savings account ending 4471 in the"
        " conversation in August 2022?",
        AskedRelation("DEPOSIT_ACCOUNT", "hasMonthlyFee"),
    )


def test_an_exact_cue_names_the_date_as_of_which_the_value_is_asked(
    finance_pack: LoadedPack,
) -> None:
    target_spec = TargetSpec(
        Selector(_SAVINGS_4471, "hasMonthlyFee"),
        DatedCue(CueForm.EXACT, _4_AUGUST_2022),
    )

    question = formulate(target_spec, finance_pack)

    assert question.question == (
        "What was the monthly fee on the savings account ending 4471 as of"
        " 4 August 2022?"
    )


def test_an_exact_cue_after_a_phrase_ending_on_a_preposition_keeps_both(
    finance_pack: LoadedPack,
) -> None:
    target_spec = TargetSpec(
        Selector(_CREDIT_CARD_4471, "hasInterestRate", (_DRAWS_ON,)),
        DatedCue(CueForm.EXACT, _4_AUGUST_2022),
    )

    question = formulate(target_spec, finance_pack)

    assert question.question == (
        "What was the APR on the account the credit card ending 4471 draws on"
        " as of 4 August 2022?"
    )


_CREDIT_CARD_3307 = Anchor(
    "PAYMENT_CARD",
    {
        "cardType": finance.CardType("credit"),
        "lastFour": finance.LastFour("3307"),
    },
)


def _event_other(
    entity: Anchor,
    relation: str | None = None,
    value: ValueClass | None = None,
) -> DatedCue:
    """An event_other cue on another entity's event."""

    return DatedCue(
        CueForm.EVENT_OTHER,
        _4_AUGUST_2022,
        CueEvent(entity, relation, value),
    )


def test_an_event_other_cue_on_an_init_names_the_entity_made(
    finance_pack: LoadedPack,
) -> None:
    # A hop to the holder and another type's INIT, as a full question reads.
    fraud_report_30551 = Anchor(
        "SERVICE_CASE",
        {
            "kind": finance.CaseKind("fraud_report"),
            "caseNumber": finance.ReferenceNumber("30551"),
        },
    )
    target_spec = TargetSpec(
        Selector(_CREDIT_CARD_3307, "hasInterestRate", (_DRAWS_ON,)),
        _event_other(fraud_report_30551),
    )

    question = formulate(target_spec, finance_pack)

    assert question == FormulatedQuestion(
        "What was the APR on the account the credit card ending 3307 draws on"
        " when the fraud report case 30551 was opened?",
        AskedRelation("CARD_ACCOUNT", "hasInterestRate"),
    )


def test_an_event_other_cue_on_a_status_move_names_the_status_reached(
    finance_pack: LoadedPack,
) -> None:
    debit_card_4471 = Anchor(
        "PAYMENT_CARD",
        {
            "cardType": finance.CardType("debit"),
            "lastFour": finance.LastFour("4471"),
        },
    )
    target_spec = TargetSpec(
        Selector(_SAVINGS_4471, "hasMonthlyFee"),
        _event_other(debit_card_4471, "hasStatus", finance.LOCKED),
    )

    question = formulate(target_spec, finance_pack)

    assert question.question == (
        "What was the monthly fee on the savings account ending 4471"
        " when the debit card ending 4471 was locked?"
    )


def test_an_event_other_cue_on_a_value_update_names_the_value_changed(
    finance_pack: LoadedPack,
) -> None:
    card_account_6105 = Anchor(
        "CARD_ACCOUNT", {"lastFour": finance.LastFour("6105")}
    )
    target_spec = TargetSpec(
        Selector(_SAVINGS_4471, "hasMonthlyFee"),
        _event_other(card_account_6105, "hasCreditLimit"),
    )

    question = formulate(target_spec, finance_pack)

    assert question.question == (
        "What was the monthly fee on the savings account ending 4471"
        " when the credit limit on the credit card account ending 6105 was"
        " changed?"
    )
