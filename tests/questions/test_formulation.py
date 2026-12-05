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
        "What is the APR on the account behind the credit card ending 4471?",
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
        "What is the APR on the account behind the card the credit card ending"
        " 4471 replaced?",
        AskedRelation("CARD_ACCOUNT", "hasInterestRate"),
    )


def test_a_hop_override_with_a_noun_names_the_end_by_its_types_noun(
    finance_pack: LoadedPack,
) -> None:
    dispute = Anchor(
        "SERVICE_CASE",
        {
            "kind": finance.CaseKind("dispute"),
            "caseNumber": finance.ReferenceNumber("15967"),
        },
    )
    about = Hop("isAbout", Direction.FORWARD, "TRANSACTION")

    question = formulate(
        _latest(Selector(dispute, "amount", (about,))), finance_pack
    )

    assert question.question == (
        "What is the amount of the transaction in the dispute case 15967?"
    )


def test_a_backward_hop_with_an_override_is_said_by_the_packs_phrase(
    finance_pack: LoadedPack,
) -> None:
    replaced_by = Hop("replaces", Direction.BACKWARD, "PAYMENT_CARD")

    question = formulate(
        _latest(Selector(_CREDIT_CARD_4471, "hasStatus", (replaced_by,))),
        finance_pack,
    )

    assert question.question == (
        "What is the status of the card that replaced the credit card ending"
        " 4471?"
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


def test_an_exact_cue_after_a_phrase_ending_on_a_preposition_keeps_both() -> (
    None
):
    # The test pack's hop phrase ends on "on"; finance's no longer does.
    debit_card = Anchor(
        "PAYMENT_CARD",
        {
            "cardType": testpack.CardType("debit"),
            "lastFour": testpack.LastFour("4471"),
        },
    )
    draws_on = Hop(
        "hasCorrespondingAccount", Direction.FORWARD, "DEPOSIT_ACCOUNT"
    )
    target_spec = TargetSpec(
        Selector(debit_card, "hasInterestRate", (draws_on,)),
        DatedCue(CueForm.EXACT, _4_AUGUST_2022),
    )

    question = formulate(target_spec, TEST_PACK)

    assert question.question == (
        "What was the interest rate on the account the debit card ending 4471"
        " draws on as of 4 August 2022?"
    )


_CREDIT_CARD_3307 = Anchor(
    "PAYMENT_CARD",
    {
        "cardType": finance.CardType("credit"),
        "lastFour": finance.LastFour("3307"),
    },
)


_CARD_ACCOUNT_6105 = Anchor(
    "CARD_ACCOUNT", {"lastFour": finance.LastFour("6105")}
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
        "What was the APR on the account behind the credit card ending 3307"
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
    target_spec = TargetSpec(
        Selector(_SAVINGS_4471, "hasMonthlyFee"),
        _event_other(_CARD_ACCOUNT_6105, "hasCreditLimit"),
    )

    question = formulate(target_spec, finance_pack)

    assert question.question == (
        "What was the monthly fee on the savings account ending 4471"
        " when the credit limit on the credit card account ending 6105 was"
        " changed?"
    )


def _event_own(relation: str | None = None) -> DatedCue:
    """An event_own cue on the version's own write: its INIT by default."""

    return DatedCue(CueForm.EVENT_OWN, _4_AUGUST_2022, CueEvent(None, relation))


def test_an_event_own_init_at_hops_0_names_the_entity_as_it(
    finance_pack: LoadedPack,
) -> None:
    target_spec = TargetSpec(
        Selector(_SAVINGS_4471, "hasMonthlyFee"), _event_own()
    )

    question = formulate(target_spec, finance_pack)

    assert question == FormulatedQuestion(
        "What was the monthly fee on the savings account ending 4471 when it"
        " was opened?",
        AskedRelation("DEPOSIT_ACCOUNT", "hasMonthlyFee"),
    )


def test_an_event_own_init_at_hops_1_names_the_holder_by_its_types_noun(
    finance_pack: LoadedPack,
) -> None:
    target_spec = TargetSpec(
        Selector(_CREDIT_CARD_3307, "hasInterestRate", (_DRAWS_ON,)),
        _event_own(),
    )

    question = formulate(target_spec, finance_pack)

    assert question == FormulatedQuestion(
        "What was the APR on the account behind the credit card ending 3307"
        " when that card account was opened?",
        AskedRelation("CARD_ACCOUNT", "hasInterestRate"),
    )


_REPLACES = Hop("replaces", Direction.FORWARD, "PAYMENT_CARD")


def test_an_event_own_init_on_a_holder_of_the_anchors_type_repeats_it(
    finance_pack: LoadedPack,
) -> None:
    # Two cards are named, so "that card" could be either.
    target_spec = TargetSpec(
        Selector(_CREDIT_CARD_3307, "hasStatus", (_REPLACES,)), _event_own()
    )

    question = formulate(target_spec, finance_pack)

    assert question.question == (
        "What was the status of the card the credit card ending 3307 replaced"
        " when the card the credit card ending 3307 replaced was issued?"
    )


def test_an_event_own_init_on_a_holder_of_an_earlier_hops_type_repeats_it(
    finance_pack: LoadedPack,
) -> None:
    # The anchor is an account; the card drawing on it is the earlier hop's.
    drawn_on_by = Hop(
        "hasCorrespondingAccount", Direction.BACKWARD, "PAYMENT_CARD"
    )
    selector = Selector(
        _CARD_ACCOUNT_6105, "hasStatus", (drawn_on_by, _REPLACES)
    )

    question = formulate(TargetSpec(selector, _event_own()), finance_pack)

    assert question.question == (
        "What was the status of the card the card linked to the credit card"
        " account ending 6105 replaced when the card the card linked to the"
        " credit card account ending 6105 replaced was issued?"
    )


def test_an_event_own_value_update_asks_what_the_value_was_changed_to(
    finance_pack: LoadedPack,
) -> None:
    target_spec = TargetSpec(
        Selector(_CARD_ACCOUNT_6105, "hasCreditLimit"),
        _event_own("hasCreditLimit"),
    )

    question = formulate(target_spec, finance_pack)

    assert question == FormulatedQuestion(
        "What was the credit limit on the credit card account ending 6105"
        " changed to?",
        AskedRelation("CARD_ACCOUNT", "hasCreditLimit"),
    )
