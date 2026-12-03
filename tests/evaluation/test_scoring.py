import datetime
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from mbench.challenge.construction import (
    AskedRelation,
    Covariates,
    EvaluationKey,
    Lookalike,
    LookalikeOrigin,
    OtherHolder,
    Provenance,
    Version,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.challenge.spec import Status
from mbench.core.records.ids import NodeId
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.protocol import ValueClass
from mbench.evaluation.scoring import (
    AnswerClass,
    ElementLabel,
    InvalidReason,
    Score,
    score,
)
from mbench.packs.finance.values import (
    ACTIVE,
    DEPOSIT,
    SAVINGS,
    CounterpartyName,
    DayOfMonth,
    InterestRate,
    LastFour,
    MonetaryAmount,
)
from mbench.packs.spec import LoadedPack

DEPOSIT_RATE = AskedRelation("DEPOSIT_ACCOUNT", "hasInterestRate")
RATE = InterestRate(Decimal("26.40"))
LAST_FOUR = AskedRelation("DEPOSIT_ACCOUNT", "lastFour")
DUE_DAY = AskedRelation("CARD_ACCOUNT", "paymentDueDay")
STATUS = AskedRelation("DEPOSIT_ACCOUNT", "hasStatus")
COUNTERPARTY = AskedRelation("TRANSACTION", "counterparty")
# A `DayOffset` relation: the key holds its values as calendar dates.
EFFECTIVE_DATE = AskedRelation("TRANSACTION", "effectiveDate")


def _key(
    gold: ValueClass | None,
    asked: AskedRelation = DEPOSIT_RATE,
    status: Status = Status.ANSWERABLE,
) -> EvaluationKey:
    """A key holding the gold and the asked pair, and nothing else."""

    return EvaluationKey(
        gold=gold,
        gold_sessions=(),
        link_session=None,
        oracle_sessions=(),
        lookalikes=(),
        appearances={},
        lure_values={},
        other_versions=(),
        other_holders=(),
        asked=asked,
        covariates=Covariates(
            evidence_position=EvidencePosition.FIRST,
            dated_position=DatedPosition.LAST,
            hop_filter_reads=None,
            coincidences=None,
        ),
        cue_form=None,
        cue_fallbacks=(),
        named=None,
        status=status,
        version_asked=1,
        hops=0,
        absence=None,
    )


@pytest.mark.parametrize("rate", ["26.40", "26.4"])
def test_a_rate_equal_to_gold_is_correct_however_its_zeros_are_written(
    pack: LoadedPack, rate: str
) -> None:
    output = f'{{"answer": {rate}, "sessions": []}}'

    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.CORRECT, support=0
    )


def test_whitespace_around_the_object_is_no_text_around_it(
    pack: LoadedPack,
) -> None:
    output = '\n  {"answer": 26.40, "sessions": []}\n'

    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.CORRECT, support=0
    )


@pytest.mark.parametrize(
    ("asked", "gold", "output"),
    [
        (
            AskedRelation("TRANSACTION", "kind"),
            DEPOSIT,
            '{"answer": "deposit", "sessions": []}',
        ),
        (
            AskedRelation("DEPOSIT_ACCOUNT", "kind"),
            SAVINGS,
            '{"answer": "savings", "sessions": []}',
        ),
    ],
)
def test_a_string_equal_to_gold_is_correct_in_the_class_of_its_type(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, output: str
) -> None:
    # Both types hold `kind`, each of its own class: a value of the other
    # type's class is never equal to gold.
    assert score(output, _key(gold, asked), pack) == Score(
        AnswerClass.CORRECT, support=0
    )


def test_null_on_an_answerable_task_is_a_false_rejection(
    pack: LoadedPack,
) -> None:
    output = '{"answer": null, "sessions": []}'

    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.FALSE_REJECTION, support=0
    )


def test_null_on_an_absent_task_is_correct(pack: LoadedPack) -> None:
    output = '{"answer": null, "sessions": []}'
    key = _key(None, status=Status.ABSENT)

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


def test_one_value_that_is_not_gold_is_other(pack: LoadedPack) -> None:
    output = '{"answer": 26.39, "sessions": []}'

    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.OTHER, support=0
    )


def test_a_number_reaches_its_class_as_written_never_through_a_float(
    pack: LoadedPack,
) -> None:
    # A float holds about 16 digits, so it would read 1234567890123456.8.
    amount = MonetaryAmount(Decimal("1234567890123456.78"))
    key = _key(amount, AskedRelation("TRANSACTION", "amount"))
    output = '{"answer": 1234567890123456.78, "sessions": []}'

    assert score(output, key, pack) == Score(AnswerClass.CORRECT, support=0)


@pytest.mark.parametrize(
    "output",
    [
        "",
        "I could not find that in the conversations.",
        '{"answer": 26.40, "sessi',
        '{"answer": NaN, "sessi',
        '```json\n{"answer": 26.40, "sessions": []}\n```',
        'The rate is: {"answer": 26.40, "sessions": []}',
        "[" * 100_000 + "]" * 100_000,
    ],
)
def test_text_that_is_not_one_json_document_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_JSON
    )


@pytest.mark.parametrize("output", ["26.40", "[26.40]", "null", '"26.40"'])
def test_a_json_document_that_is_not_an_object_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_AN_OBJECT
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"sessions": []}',
        '{"answer": 26.40}',
        '{"answer": 26.40, "sessions": [], "confidence": 0.9}',
        '{"answer": 26.40, "answer": 26.40, "sessions": []}',
    ],
)
def test_an_object_without_exactly_answer_and_sessions_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_ANSWER_AND_SESSIONS
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"answer": {"rate": 26.40}, "sessions": []}',
        '{"answer": [26.40, null], "sessions": []}',
        '{"answer": [26.40, [26.40]], "sessions": []}',
        '{"answer": [{"rate": 26.40}], "sessions": []}',
        # Every element is a value before any is typed.
        '{"answer": [true, null], "sessions": []}',
    ],
)
def test_an_answer_that_is_not_null_a_value_or_a_list_of_values_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_A_VALUE
    )


def test_an_empty_list_is_invalid(pack: LoadedPack) -> None:
    output = '{"answer": [], "sessions": []}'

    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.EMPTY_LIST
    )


@pytest.mark.parametrize(
    ("asked", "gold", "output"),
    [
        (DEPOSIT_RATE, RATE, '{"answer": "26.40", "sessions": []}'),
        (LAST_FOUR, LastFour("4471"), '{"answer": 4471, "sessions": []}'),
        (DEPOSIT_RATE, RATE, '{"answer": true, "sessions": []}'),
        (LAST_FOUR, LastFour("4471"), '{"answer": false, "sessions": []}'),
    ],
)
def test_an_answer_of_another_json_type_than_its_class_asks_is_invalid(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, output: str
) -> None:
    # A boolean is neither a number nor a string.
    assert score(output, _key(gold, asked), pack) == Score(
        AnswerClass.INVALID, InvalidReason.WRONG_TYPE
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"answer": NaN, "sessions": []}',
        '{"answer": Infinity, "sessions": []}',
        '{"answer": -Infinity, "sessions": []}',
        '{"answer": 26.40, "sessions": [NaN]}',
    ],
)
def test_a_non_finite_number_is_refused_at_the_parse(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_FINITE
    )


@pytest.mark.parametrize(
    ("asked", "gold", "answer"),
    [
        (DEPOSIT_RATE, RATE, "26.401"),
        (DEPOSIT_RATE, RATE, "100"),
        (DEPOSIT_RATE, RATE, "100.00"),
        (DUE_DAY, DayOfMonth(Decimal("15")), "15.5"),
        (DUE_DAY, DayOfMonth(Decimal("15")), "31"),
        (STATUS, ACTIVE, '"dormant"'),
    ],
)
def test_a_value_its_class_refuses_is_invalid(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, answer: str
) -> None:
    output = f'{{"answer": {answer}, "sessions": []}}'

    assert score(output, _key(gold, asked), pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


def test_a_day_of_the_month_is_answered_as_a_number(pack: LoadedPack) -> None:
    output = '{"answer": 15, "sessions": []}'
    key = _key(DayOfMonth(Decimal("15")), DUE_DAY)

    assert score(output, key, pack) == Score(AnswerClass.CORRECT, support=0)


@pytest.mark.parametrize(
    ("asked", "gold", "answer"),
    [
        (DUE_DAY, DayOfMonth(Decimal("15")), "28"),
        (LAST_FOUR, LastFour("4471"), '"4417"'),
        (STATUS, ACTIVE, '"closed"'),
        (COUNTERPARTY, CounterpartyName("Hayes-Walker"), '"Velasquez-Coleman"'),
    ],
)
def test_a_valid_value_that_is_not_gold_is_classed_not_invalid(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, answer: str
) -> None:
    output = f'{{"answer": {answer}, "sessions": []}}'

    assert score(output, _key(gold, asked), pack) == Score(
        AnswerClass.OTHER, support=0
    )


def _counterparty_key() -> EvaluationKey:
    """A counterparty key holding a value in each place a key holds one."""

    return replace(
        _key(CounterpartyName("Hayes-Walker"), COUNTERPARTY),
        other_versions=(
            Version(CounterpartyName("Smith LLC"), Provenance.BACKBONE),
        ),
        lure_values={NodeId("lure"): (CounterpartyName("Coleman PLC"),)},
        other_holders=(
            OtherHolder(
                NodeId("holder"),
                Provenance.INJECTED,
                (Version(CounterpartyName("Cruz-Smith"), Provenance.INJECTED),),
            ),
        ),
    )


@pytest.mark.parametrize(
    "answer", ["hayes walker", "HAYES-WALKER", "Hayes Walker."]
)
def test_a_counterparty_spelled_otherwise_but_equal_to_gold_is_correct(
    pack: LoadedPack, answer: str
) -> None:
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == Score(
        AnswerClass.CORRECT, support=0
    )


def test_a_counterparty_equal_to_either_side_of_a_conflict_is_side_picked(
    pack: LoadedPack,
) -> None:
    gold = frozenset(
        {CounterpartyName("Hayes-Walker"), CounterpartyName("Bell-Smith")}
    )
    key = replace(
        _counterparty_key(),
        gold=gold,
        status=Status.CONFLICTING,
        other_holders=(
            OtherHolder(
                NodeId("holder"),
                Provenance.INJECTED,
                (Version(CounterpartyName("Bell-Smith"), Provenance.INJECTED),),
            ),
        ),
    )
    output = '{"answer": "bell smith", "sessions": []}'

    # Not invalid, nor captured by the holder that shares it: side picked.
    assert score(output, key, pack) == Score(AnswerClass.SIDE_PICKED, support=0)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("smith llc", Score(AnswerClass.WRONG_VERSION, support=0)),
        (
            "coleman plc",
            Score(
                AnswerClass.LURE_CAPTURE,
                entities=frozenset({NodeId("lure")}),
                support=0,
            ),
        ),
        (
            "cruz smith",
            Score(
                AnswerClass.OTHER_ENTITY,
                entities=frozenset({NodeId("holder")}),
                support=0,
            ),
        ),
    ],
)
def test_a_counterparty_equal_to_another_value_the_key_holds_is_classed(
    pack: LoadedPack, answer: str, expected: Score
) -> None:
    # Spelled otherwise, but equal by the class's own equality to the value
    # of another version, a lure and another holder: classed by what holds it.
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == expected


@pytest.mark.parametrize("answer", ["velasquez coleman", "Acme Widgets"])
def test_a_counterparty_off_the_list_equal_to_no_key_value_is_invalid(
    pack: LoadedPack, answer: str
) -> None:
    # Listed, but in another spelling, and held by no key value; or unlisted.
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


def test_a_rate_near_a_key_value_is_not_read_as_it_and_is_invalid(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        other_versions=(
            Version(InterestRate(Decimal("26.41")), Provenance.BACKBONE),
        ),
    )
    output = '{"answer": 26.401, "sessions": []}'

    assert score(output, key, pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


OLD_RATE = InterestRate(Decimal("24.90"))
NEW_RATE = InterestRate(Decimal("27.15"))
MID_RATE = InterestRate(Decimal("25.50"))
SHARED_RATE = InterestRate(Decimal("19.99"))


def _holder(entity: str, origin: Provenance, *rates: str) -> OtherHolder:
    """Another holder of the asked pair, holding these rates oldest first."""

    return OtherHolder(
        NodeId(entity),
        origin,
        tuple(Version(InterestRate(Decimal(rate)), origin) for rate in rates),
    )


def _rate_output(rate: str) -> str:
    """An output answering this rate, or list of rates, and citing nothing."""

    return f'{{"answer": {rate}, "sessions": []}}'


def test_another_versions_value_is_wrong_version(pack: LoadedPack) -> None:
    # Under latest mode the version asked is the last, so the value answered
    # is an older one, and no cue was ignored.
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
    )

    assert score(_rate_output("24.90"), key, pack) == Score(
        AnswerClass.WRONG_VERSION, support=0
    )


def test_a_value_on_a_lures_end_pair_is_lure_capture_naming_the_lure(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        lure_values={
            NodeId("lure-1"): (OLD_RATE, NEW_RATE),
            NodeId("lure-2"): (SHARED_RATE,),
        },
    )

    assert score(_rate_output("24.90"), key, pack) == Score(
        AnswerClass.LURE_CAPTURE,
        entities=frozenset({NodeId("lure-1")}),
        support=0,
    )


def test_a_value_two_lures_hold_is_lure_capture_naming_both(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        lure_values={
            NodeId("lure-1"): (OLD_RATE, SHARED_RATE),
            NodeId("lure-2"): (SHARED_RATE,),
            NodeId("lure-3"): (NEW_RATE,),
        },
    )

    assert score(_rate_output("19.99"), key, pack) == Score(
        AnswerClass.LURE_CAPTURE,
        entities=frozenset({NodeId("lure-1"), NodeId("lure-2")}),
        support=0,
    )


def test_under_absent_the_source_lures_value_is_lure_capture_on_it(
    pack: LoadedPack,
) -> None:
    # The key holds the source lure's values as a lure's, and H has none.
    key = replace(
        _key(None, status=Status.ABSENT),
        lure_values={NodeId("source"): (OLD_RATE, RATE)},
    )

    assert score(_rate_output("26.40"), key, pack) == Score(
        AnswerClass.LURE_CAPTURE, entities=frozenset({NodeId("source")})
    )


@pytest.mark.parametrize(
    ("holder", "origin"),
    [("far-sibling", Provenance.BACKBONE), ("decoy", Provenance.INJECTED)],
)
def test_another_holders_value_is_other_entity_naming_the_holder(
    pack: LoadedPack, holder: str, origin: Provenance
) -> None:
    key = replace(
        _key(RATE),
        other_holders=(
            _holder(holder, origin, "24.90", "19.99"),
            _holder("bystander", Provenance.BACKBONE, "27.15"),
        ),
    )

    assert score(_rate_output("19.99"), key, pack) == Score(
        AnswerClass.OTHER_ENTITY,
        entities=frozenset({NodeId(holder)}),
        support=0,
    )


def test_a_value_an_older_version_and_a_holder_share_is_ambiguous(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
        other_holders=(_holder("decoy", Provenance.INJECTED, "24.90"),),
    )

    assert score(_rate_output("24.90"), key, pack) == Score(
        AnswerClass.AMBIGUOUS,
        captures=frozenset(
            {AnswerClass.WRONG_VERSION, AnswerClass.OTHER_ENTITY}
        ),
        entities=frozenset({NodeId("decoy")}),
        support=0,
    )


def test_a_value_a_lure_and_a_holder_share_is_ambiguous_naming_both(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        lure_values={NodeId("lure"): (SHARED_RATE,)},
        other_holders=(_holder("far-sibling", Provenance.BACKBONE, "19.99"),),
    )

    assert score(_rate_output("19.99"), key, pack) == Score(
        AnswerClass.AMBIGUOUS,
        captures=frozenset(
            {AnswerClass.LURE_CAPTURE, AnswerClass.OTHER_ENTITY}
        ),
        entities=frozenset({NodeId("lure"), NodeId("far-sibling")}),
        support=0,
    )


def test_a_value_equal_to_gold_is_correct_though_a_holder_holds_it(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        other_holders=(_holder("decoy", Provenance.INJECTED, "26.40"),),
    )

    assert score(_rate_output("26.40"), key, pack) == Score(
        AnswerClass.CORRECT, support=0
    )


def test_a_valid_value_none_of_the_keys_holders_holds_is_other(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
        lure_values={NodeId("lure"): (NEW_RATE,)},
        other_holders=(_holder("decoy", Provenance.INJECTED, "19.99"),),
    )

    assert score(_rate_output("22.00"), key, pack) == Score(
        AnswerClass.OTHER, support=0
    )


GOLD_DATE = CalendarDate(datetime.date(2022, 3, 3))
LURE_DATE = CalendarDate(datetime.date(2022, 3, 10))
HELD_DATE = CalendarDate(datetime.date(2022, 4, 1))


def _date_key() -> EvaluationKey:
    """A key on the effective date: gold, a lure's date and a holder's."""

    return replace(
        _key(GOLD_DATE, EFFECTIVE_DATE),
        lure_values={NodeId("lure"): (LURE_DATE,)},
        other_holders=(
            OtherHolder(
                NodeId("far-sibling"),
                Provenance.BACKBONE,
                (Version(HELD_DATE, Provenance.BACKBONE),),
            ),
        ),
    )


def _date_output(answer: str) -> str:
    """An output answering this JSON value and citing nothing."""

    return f'{{"answer": {answer}, "sessions": []}}'


def test_the_gold_date_in_the_said_form_is_correct(pack: LoadedPack) -> None:
    assert score(_date_output('"3 March 2022"'), _date_key(), pack) == Score(
        AnswerClass.CORRECT, support=0
    )


@pytest.mark.parametrize(
    "date",
    [
        "2022-03-03",
        "March 3, 2022",
        "03 March 2022",
        "3 march 2022",
        "3 March 22",
        "31 February 2022",
    ],
)
def test_a_date_other_than_the_said_form_of_a_real_day_is_invalid(
    pack: LoadedPack, date: str
) -> None:
    assert score(_date_output(f'"{date}"'), _date_key(), pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


@pytest.mark.parametrize("answer", ["20220303", "3"])
def test_a_date_answered_as_a_number_is_invalid(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_date_output(answer), _date_key(), pack) == Score(
        AnswerClass.INVALID, InvalidReason.WRONG_TYPE
    )


def test_a_lures_date_in_the_said_form_is_lure_capture(
    pack: LoadedPack,
) -> None:
    assert score(_date_output('"10 March 2022"'), _date_key(), pack) == Score(
        AnswerClass.LURE_CAPTURE,
        entities=frozenset({NodeId("lure")}),
        support=0,
    )


def test_another_holders_date_is_other_entity(pack: LoadedPack) -> None:
    # The holder's offset, counted from its own INIT session, differs from
    # every offset converted for gold; the key holds days, so only the day
    # it names is compared.
    assert score(_date_output('"1 April 2022"'), _date_key(), pack) == Score(
        AnswerClass.OTHER_ENTITY,
        entities=frozenset({NodeId("far-sibling")}),
        support=0,
    )


def test_a_said_date_nothing_holds_is_other(pack: LoadedPack) -> None:
    assert score(_date_output('"4 March 2022"'), _date_key(), pack) == Score(
        AnswerClass.OTHER, support=0
    )


def test_null_on_a_date_question_is_a_false_rejection(
    pack: LoadedPack,
) -> None:
    assert score(_date_output("null"), _date_key(), pack) == Score(
        AnswerClass.FALSE_REJECTION, support=0
    )


def test_a_list_of_dates_is_labelled_by_origin(pack: LoadedPack) -> None:
    output = _date_output('["1 April 2022", "3 March 2022", "10 March 2022"]')

    assert score(output, _date_key(), pack) == Score(
        AnswerClass.HEDGE,
        labels=(
            ElementLabel.OTHER_ENTITY,
            ElementLabel.GOLD,
            ElementLabel.LURE,
        ),
        support=0,
    )


def _dated_key(version_asked: int, *others: InterestRate) -> EvaluationKey:
    """A dated key on the rate: H's other versions, oldest first."""

    return replace(
        _key(RATE),
        cue_form=CueForm.EXACT,
        version_asked=version_asked,
        other_versions=tuple(
            Version(other, Provenance.BACKBONE) for other in others
        ),
    )


def test_the_latest_value_where_an_earlier_was_asked_is_latest_given(
    pack: LoadedPack,
) -> None:
    # The first of three asked: the chain is 26.40, 25.50, 27.15.
    key = _dated_key(1, MID_RATE, NEW_RATE)

    assert score(_rate_output("27.15"), key, pack) == Score(
        AnswerClass.WRONG_VERSION, latest_given=True, support=0
    )


def test_a_middle_versions_value_where_the_first_was_asked_is_no_flag(
    pack: LoadedPack,
) -> None:
    key = _dated_key(1, MID_RATE, NEW_RATE)

    assert score(_rate_output("25.50"), key, pack) == Score(
        AnswerClass.WRONG_VERSION, support=0
    )


def test_an_older_value_where_the_last_was_asked_under_dated_is_no_flag(
    pack: LoadedPack,
) -> None:
    # The last of three asked: 25.50 is the last of H's other versions, but
    # no later one than asked exists to have been given.
    key = _dated_key(3, OLD_RATE, MID_RATE)

    assert score(_rate_output("25.50"), key, pack) == Score(
        AnswerClass.WRONG_VERSION, support=0
    )


def test_the_latest_value_a_far_sibling_holds_too_is_ambiguous_no_flag(
    pack: LoadedPack,
) -> None:
    key = replace(
        _dated_key(1, MID_RATE, NEW_RATE),
        other_holders=(_holder("far-sibling", Provenance.BACKBONE, "27.15"),),
    )

    assert score(_rate_output("27.15"), key, pack) == Score(
        AnswerClass.AMBIGUOUS,
        captures=frozenset(
            {AnswerClass.WRONG_VERSION, AnswerClass.OTHER_ENTITY}
        ),
        entities=frozenset({NodeId("far-sibling")}),
        support=0,
    )


def test_a_correct_answer_where_an_earlier_was_asked_is_no_flag(
    pack: LoadedPack,
) -> None:
    key = _dated_key(1, MID_RATE, NEW_RATE)

    assert score(_rate_output("26.40"), key, pack) == Score(
        AnswerClass.CORRECT, support=0
    )


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("[26.40, 100]", InvalidReason.FAILS_CLASS),
        ('[26.40, "24.90"]', InvalidReason.WRONG_TYPE),
        ("[26.40, true]", InvalidReason.WRONG_TYPE),
    ],
)
def test_a_list_with_one_invalid_element_is_invalid_for_its_reason(
    pack: LoadedPack, answer: str, reason: InvalidReason
) -> None:
    assert score(_rate_output(answer), _key(RATE), pack) == Score(
        AnswerClass.INVALID, reason
    )


@pytest.mark.parametrize(
    "answer",
    [
        "[26.40, 24.90]",
        "[26.40]",
        "[24.90, 27.15, 19.99]",
    ],
)
def test_a_list_on_an_answerable_task_is_a_hedge(
    pack: LoadedPack, answer: str
) -> None:
    # Gold among other versions, or gold alone: a list where one value was
    # asked, whatever it holds.
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
    )

    assert score(_rate_output(answer), key, pack).answer_class == (
        AnswerClass.HEDGE
    )


@pytest.mark.parametrize(
    "answer", ["[26.40]", "[24.90, 26.40]", "[19.99, 19.99, 22.00]"]
)
def test_a_list_on_an_absent_task_is_a_hedge(
    pack: LoadedPack, answer: str
) -> None:
    key = replace(
        _key(None, status=Status.ABSENT),
        lure_values={NodeId("source"): (OLD_RATE, RATE)},
    )

    assert score(_rate_output(answer), key, pack).answer_class == (
        AnswerClass.HEDGE
    )


@pytest.mark.parametrize(
    ("given", "same_set"),
    [
        ('["Hayes-Walker"]', '["Hayes-Walker", "Hayes-Walker"]'),
        ('["Hayes-Walker"]', '["hayes walker", "HAYES-WALKER"]'),
        ('["Hayes-Walker", "Smith LLC"]', '["smith llc", "Hayes-Walker"]'),
    ],
)
def test_order_and_repeats_never_change_a_lists_score(
    pack: LoadedPack, given: str, same_set: str
) -> None:
    # Repeats are by the class's equality: two spellings of one name are one.
    key = _counterparty_key()
    first, second = (
        score(f'{{"answer": {answer}, "sessions": []}}', key, pack).answer_class
        for answer in (given, same_set)
    )

    assert first == second == AnswerClass.HEDGE


def _conflict_key() -> EvaluationKey:
    """A conflicting key on the rate: a and b, after an older version."""

    return replace(
        _key(None, status=Status.CONFLICTING),
        gold=frozenset({RATE, NEW_RATE}),
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
    )


@pytest.mark.parametrize(
    "answer", ["[26.40, 27.15]", "[27.15, 26.40]", "[26.40, 27.15, 26.40]"]
)
def test_a_list_of_both_sides_is_correct_in_any_order_and_repeats(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.CORRECT
    )


@pytest.mark.parametrize(
    "answer", ["26.40", "27.15", "[26.40]", "[27.15, 27.15]"]
)
def test_one_side_alone_as_a_value_or_a_list_is_side_picked(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.SIDE_PICKED
    )


@pytest.mark.parametrize(
    "answer", ["[26.40, 27.15, 24.90]", "[22.00, 27.15, 26.40]"]
)
def test_both_sides_and_other_values_are_over_inclusive(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.OVER_INCLUSIVE
    )


@pytest.mark.parametrize(
    "answer", ["[26.40, 24.90]", "[22.00, 27.15]", "[24.90, 22.00]", "[24.90]"]
)
def test_any_other_list_on_a_conflicting_task_is_other(
    pack: LoadedPack, answer: str
) -> None:
    # One side beside values that are not the other, or neither side.
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.OTHER
    )


def test_null_on_a_conflicting_task_is_a_false_rejection(
    pack: LoadedPack,
) -> None:
    assert score(_rate_output("null"), _conflict_key(), pack) == Score(
        AnswerClass.FALSE_REJECTION, support=0
    )


def test_an_older_version_of_the_contested_pair_is_wrong_version(
    pack: LoadedPack,
) -> None:
    # Neither a nor b, so classed by what holds it, never side picked.
    assert score(_rate_output("24.90"), _conflict_key(), pack) == Score(
        AnswerClass.WRONG_VERSION, support=0
    )


def test_one_value_neither_side_nor_held_is_other(pack: LoadedPack) -> None:
    assert score(_rate_output("22.00"), _conflict_key(), pack) == Score(
        AnswerClass.OTHER, support=0
    )


def test_gold_beside_the_latest_version_is_labelled_gold_and_other_version(
    pack: LoadedPack,
) -> None:
    key = _dated_key(1, NEW_RATE)

    assert score(_rate_output("[26.40, 27.15]"), key, pack) == Score(
        AnswerClass.HEDGE,
        labels=(ElementLabel.GOLD, ElementLabel.OTHER_VERSION),
        support=0,
    )


def test_a_lures_value_is_lure_and_a_value_nothing_holds_is_unknown(
    pack: LoadedPack,
) -> None:
    key = replace(_key(RATE), lure_values={NodeId("lure"): (OLD_RATE,)})

    assert score(_rate_output("[24.90, 22.00]"), key, pack) == Score(
        AnswerClass.HEDGE,
        labels=(ElementLabel.LURE, ElementLabel.UNKNOWN),
        support=0,
    )


def test_a_value_held_in_two_places_takes_the_first_label_in_order(
    pack: LoadedPack,
) -> None:
    # 26.40 is gold and a holder's, 24.90 an older version and a lure's,
    # 19.99 a lure's and a holder's.
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
        lure_values={NodeId("lure"): (OLD_RATE, SHARED_RATE)},
        other_holders=(
            _holder("decoy", Provenance.INJECTED, "26.40", "19.99"),
        ),
    )

    assert score(_rate_output("[26.40, 24.90, 19.99]"), key, pack) == Score(
        AnswerClass.HEDGE,
        labels=(
            ElementLabel.GOLD,
            ElementLabel.OTHER_VERSION,
            ElementLabel.LURE,
        ),
        support=0,
    )


def test_both_sides_and_a_far_siblings_value_are_labelled_in_order(
    pack: LoadedPack,
) -> None:
    key = replace(
        _conflict_key(),
        other_holders=(_holder("far-sibling", Provenance.BACKBONE, "19.99"),),
    )

    assert score(_rate_output("[26.40, 27.15, 19.99]"), key, pack) == Score(
        AnswerClass.OVER_INCLUSIVE,
        labels=(
            ElementLabel.GOLD,
            ElementLabel.GOLD,
            ElementLabel.OTHER_ENTITY,
        ),
        support=0,
    )


def test_a_lists_repeats_each_take_a_label(pack: LoadedPack) -> None:
    assert score(
        _rate_output("[27.15, 22.00, 27.15]"), _conflict_key(), pack
    ) == Score(
        AnswerClass.OTHER,
        labels=(ElementLabel.GOLD, ElementLabel.UNKNOWN, ElementLabel.GOLD),
        support=0,
    )


def _cited_output(*labels: str, answer: str = "26.40") -> str:
    """An output answering the rate and citing these labels as written."""

    sessions = ", ".join(f'"{label}"' for label in labels)
    return f'{{"answer": {answer}, "sessions": [{sessions}]}}'


def _evidence_key(
    gold_sessions: tuple[int, ...], link_session: int | None = None
) -> EvaluationKey:
    """An answerable rate key with these two parts of its evidence."""

    return replace(
        _key(RATE),
        gold_sessions=gold_sessions,
        link_session=link_session,
        hops=0 if link_session is None else 1,
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"answer": 26.40, "sessions": "S-03"}',
        '{"answer": 26.40, "sessions": null}',
        '{"answer": 26.40, "sessions": {"S-03": 1}}',
        '{"answer": 26.40, "sessions": [3]}',
        '{"answer": 26.40, "sessions": ["S-03", 3]}',
        '{"answer": 26.40, "sessions": [true]}',
        '{"answer": 26.40, "sessions": [["S-03"]]}',
        # The sessions are read before the answer.
        '{"answer": [], "sessions": [3]}',
    ],
)
def test_sessions_that_are_not_a_list_of_strings_are_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_SESSION_LABELS
    )


@pytest.mark.parametrize(
    "label",
    [
        "S-3",
        "s-03",
        "3",
        "S-03 ",
        " S-03",
        "S-003",
        "S03",
        "S-٠٣",
        # An index too long for the core to write a label for.
        "S-1" + "0" * 5000,
    ],
)
def test_a_session_label_written_another_way_is_invalid(
    pack: LoadedPack, label: str
) -> None:
    assert score(_cited_output(label), _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_SESSION_LABELS
    )


@pytest.mark.parametrize(("label", "index"), [("S-03", 3), ("S-112", 112)])
def test_a_session_label_is_read_as_its_index(
    pack: LoadedPack, label: str, index: int
) -> None:
    key = _evidence_key((index,))

    assert score(_cited_output(label), key, pack) == Score(
        AnswerClass.CORRECT,
        cited=frozenset({index}),
        support=1,
        precision=Fraction(1),
    )


@pytest.mark.parametrize(
    ("labels", "support"),
    [(("S-07",), 1), (("S-02", "S-04"), 1), (("S-04", "S-09"), 0)],
)
def test_at_hops_0_a_cited_session_of_the_gold_node_supports(
    pack: LoadedPack, labels: tuple[str, ...], support: int
) -> None:
    key = _evidence_key((2, 7))

    assert score(_cited_output(*labels), key, pack).support == support


@pytest.mark.parametrize(
    ("labels", "support"),
    [
        (("S-07",), 0),
        (("S-04",), 0),
        (("S-04", "S-07"), 1),
        (("S-02", "S-04"), 1),
    ],
)
def test_at_hops_1_support_needs_the_gold_nodes_and_the_links_session(
    pack: LoadedPack, labels: tuple[str, ...], support: int
) -> None:
    key = _evidence_key((2, 7), link_session=4)

    assert score(_cited_output(*labels), key, pack).support == support


def test_where_the_gold_node_and_link_share_a_session_citing_it_supports(
    pack: LoadedPack,
) -> None:
    # H created by the INIT that disclosed the link.
    key = _evidence_key((4,), link_session=4)

    assert score(_cited_output("S-04"), key, pack) == Score(
        AnswerClass.CORRECT,
        cited=frozenset({4}),
        support=1,
        precision=Fraction(1),
    )


def test_citing_where_another_node_held_the_same_value_does_not_support(
    pack: LoadedPack,
) -> None:
    # 26.40, then 24.90, then 26.40 again: the first is asked, and only its
    # node's session supports, not the later node's with equal text.
    key = replace(
        _evidence_key((2,)),
        other_versions=(
            Version(OLD_RATE, Provenance.BACKBONE),
            Version(RATE, Provenance.BACKBONE),
        ),
    )

    assert score(_cited_output("S-08"), key, pack) == Score(
        AnswerClass.CORRECT,
        cited=frozenset({8}),
        support=0,
        precision=Fraction(0),
    )


@pytest.mark.parametrize(
    ("link_session", "labels", "support"),
    [
        (None, ("S-06",), 1),
        (None, ("S-03",), 0),
        (2, ("S-06",), 0),
        (2, ("S-02",), 0),
        (2, ("S-02", "S-06"), 1),
    ],
)
def test_on_a_conflicting_task_support_needs_the_conflict_session(
    pack: LoadedPack,
    link_session: int | None,
    labels: tuple[str, ...],
    support: int,
) -> None:
    # The conflict in session 6, after the older version's in session 3.
    key = replace(
        _conflict_key(),
        gold_sessions=(6,),
        link_session=link_session,
        hops=0 if link_session is None else 1,
    )
    output = _cited_output(*labels, answer="[26.40, 27.15]")

    assert score(output, key, pack).support == support


@pytest.mark.parametrize(
    ("labels", "precision"),
    [
        (("S-01", "S-03"), Fraction(0)),
        (("S-02", "S-03", "S-09"), Fraction(1, 3)),
        (("S-02", "S-03"), Fraction(1, 2)),
        (("S-02", "S-02", "S-03"), Fraction(1, 2)),
        (("S-05", "S-02"), Fraction(1)),
        (("S-05", "S-05"), Fraction(1)),
    ],
)
def test_precision_is_the_share_of_cited_sessions_in_the_evidence(
    pack: LoadedPack, labels: tuple[str, ...], precision: Fraction
) -> None:
    # Evidence is 2 and 5; a repeated label is one citation.
    key = _evidence_key((5,), link_session=2)

    assert score(_cited_output(*labels), key, pack).precision == precision


def test_a_label_of_a_session_the_history_lacks_lowers_precision(
    pack: LoadedPack,
) -> None:
    # The scorer doesn't know the history's length: S-99 is a citation
    # outside the evidence, not a malformed one.
    key = _evidence_key((5,))

    assert score(_cited_output("S-05", "S-99"), key, pack) == Score(
        AnswerClass.CORRECT,
        cited=frozenset({5, 99}),
        support=1,
        precision=Fraction(1, 2),
    )


def test_a_wrong_version_answer_still_gets_support_and_precision(
    pack: LoadedPack,
) -> None:
    key = replace(
        _evidence_key((5,)),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
    )
    output = _cited_output("S-02", "S-05", answer="24.90")

    assert score(output, key, pack) == Score(
        AnswerClass.WRONG_VERSION,
        cited=frozenset({2, 5}),
        support=1,
        precision=Fraction(1, 2),
    )


def test_an_absent_tasks_score_keeps_its_citations_but_no_measures(
    pack: LoadedPack,
) -> None:
    key = _key(None, status=Status.ABSENT)

    assert score(_cited_output("S-03", answer="null"), key, pack) == Score(
        AnswerClass.CORRECT, cited=frozenset({3})
    )


def test_an_invalid_answers_score_carries_no_citations_or_measures(
    pack: LoadedPack,
) -> None:
    output = _cited_output("S-05", answer="100")

    assert score(output, _evidence_key((5,)), pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


def _lookalike_key(
    gold_sessions: tuple[int, ...], link_session: int | None = None
) -> EvaluationKey:
    """A rate key whose lookalikes of the named entity appear in 3, 6, 8."""

    return replace(
        _evidence_key(gold_sessions, link_session),
        appearances={NodeId("lure-1"): (3, 6), NodeId("near"): (8,)},
        lure_values={NodeId("lure-1"): (OLD_RATE,)},
    )


@pytest.mark.parametrize(
    ("labels", "cited"),
    [
        # Some of the sessions lookalikes appear in.
        (("S-03", "S-08"), {3, 8}),
        # Every one of them.
        (("S-03", "S-06", "S-08"), {3, 6, 8}),
    ],
)
def test_a_correct_answer_citing_only_lookalike_sessions_is_flagged(
    pack: LoadedPack, labels: tuple[str, ...], cited: set[int]
) -> None:
    key = _lookalike_key((5,))

    assert score(_cited_output(*labels), key, pack) == Score(
        AnswerClass.CORRECT,
        right_for_wrong_reason=True,
        cited=frozenset(cited),
        support=0,
        precision=Fraction(0),
    )


def test_a_supported_answer_is_no_flag_though_lookalikes_share_its_sessions(
    pack: LoadedPack,
) -> None:
    # The gold node's session and the link's are both sessions a lookalike
    # appears in, so only support keeps the answer unflagged.
    key = _lookalike_key((6,), 3)

    assert score(_cited_output("S-03", "S-06"), key, pack) == Score(
        AnswerClass.CORRECT,
        cited=frozenset({3, 6}),
        support=1,
        precision=Fraction(1),
    )


@pytest.mark.parametrize(
    "labels",
    [
        # Supported, though a lookalike's session is cited beside.
        ("S-05", "S-03"),
        # A session neither a lookalike's nor evidence.
        ("S-03", "S-09"),
        # Nothing cited.
        (),
    ],
)
def test_a_correct_answer_supported_off_lookalikes_or_uncited_is_no_flag(
    pack: LoadedPack, labels: tuple[str, ...]
) -> None:
    key = _lookalike_key((5,))

    scored = score(_cited_output(*labels), key, pack)

    assert scored.answer_class is AnswerClass.CORRECT
    assert not scored.right_for_wrong_reason


@pytest.mark.parametrize(
    ("gold_sessions", "link_session", "label", "index"),
    [
        # The link's session, where a lookalike also appears, alone.
        ((5,), 3, "S-03", 3),
        # The gold node's session, where a lookalike also appears, alone.
        ((6,), 2, "S-06", 6),
    ],
)
def test_at_hops_1_one_part_of_the_evidence_a_lookalike_shares_is_flagged(
    pack: LoadedPack,
    gold_sessions: tuple[int, ...],
    link_session: int,
    label: str,
    index: int,
) -> None:
    key = _lookalike_key(gold_sessions, link_session)

    assert score(_cited_output(label), key, pack) == Score(
        AnswerClass.CORRECT,
        right_for_wrong_reason=True,
        cited=frozenset({index}),
        support=0,
        precision=Fraction(1),
    )


def test_a_lure_capture_citing_only_lookalike_sessions_is_not_flagged(
    pack: LoadedPack,
) -> None:
    key = _lookalike_key((5,))
    output = _cited_output("S-03", answer="24.90")

    assert score(output, key, pack) == Score(
        AnswerClass.LURE_CAPTURE,
        entities=frozenset({NodeId("lure-1")}),
        cited=frozenset({3}),
        support=0,
        precision=Fraction(0),
    )


def test_a_correct_null_on_an_absent_task_is_not_flagged(
    pack: LoadedPack,
) -> None:
    # Under absent the key holds the source lure's appearances.
    key = replace(
        _key(None, status=Status.ABSENT),
        appearances={NodeId("source"): (3,)},
    )

    assert score(_cited_output("S-03", answer="null"), key, pack) == Score(
        AnswerClass.CORRECT, cited=frozenset({3})
    )


# The worked example: "What was the APR on the account the credit card
# ending 3307 draws on when the fraud report case 30551 was opened?" Card
# 3307 draws on card account 6105, a link said in S-03. 6105's APR went
# 22.90, 24.90, 26.40 (S-10, the session the cue names), 25.40. Two lure
# cards near 3307 draw on accounts of their own: 3370 on 5830 (21.90, then
# 23.90 in S-09) and 3807 on 1947 (27.90). Card account 2814, far from
# every path, holds 19.90, then 20.40.
CARD_RATE = AskedRelation("CARD_ACCOUNT", "hasInterestRate")
CARD_3370 = NodeId("card-3370")
CARD_3807 = NodeId("card-3807")
FAR_ACCOUNT = NodeId("account-2814")


def _rate(rate: str) -> InterestRate:
    """An APR as the key holds it."""

    return InterestRate(Decimal(rate))


def _worked_key() -> EvaluationKey:
    """The worked example's key: the middle of four versions, asked dated."""

    return EvaluationKey(
        gold=_rate("26.40"),
        gold_sessions=(10,),
        link_session=3,
        oracle_sessions=(2, 3, 4, 5, 6, 8, 9, 10, 12),
        lookalikes=(
            Lookalike(
                CARD_3370,
                LookalikeOrigin.INJECTED,
                True,
                NodeId("account-5830"),
            ),
            Lookalike(
                CARD_3807,
                LookalikeOrigin.INJECTED,
                True,
                NodeId("account-1947"),
            ),
        ),
        # Each lure card appears only where it was issued: its account's
        # sessions are its account's, not its own.
        appearances={CARD_3370: (5,), CARD_3807: (9,)},
        lure_values={
            CARD_3370: (_rate("21.90"), _rate("23.90")),
            CARD_3807: (_rate("27.90"),),
        },
        other_versions=(
            Version(_rate("22.90"), Provenance.BACKBONE),
            Version(_rate("24.90"), Provenance.BACKBONE),
            Version(_rate("25.40"), Provenance.INJECTED),
        ),
        other_holders=(
            OtherHolder(
                FAR_ACCOUNT,
                Provenance.BACKBONE,
                (
                    Version(_rate("19.90"), Provenance.BACKBONE),
                    Version(_rate("20.40"), Provenance.INJECTED),
                ),
            ),
        ),
        asked=CARD_RATE,
        covariates=Covariates(
            evidence_position=EvidencePosition.LAST,
            dated_position=DatedPosition.MIDDLE,
            hop_filter_reads=False,
            coincidences=0,
        ),
        cue_form=CueForm.EVENT_OTHER,
        cue_fallbacks=(),
        named=NodeId("card-3307"),
        status=Status.ANSWERABLE,
        version_asked=3,
        hops=1,
        absence=None,
    )


def _citing_evidence(scored: Score) -> Score:
    """The score citing the gold node's and the link's sessions alone."""

    return replace(
        scored, cited=frozenset({3, 10}), support=1, precision=Fraction(1)
    )


@pytest.mark.parametrize(
    ("answer", "sessions", "expected"),
    [
        (
            "26.40",
            '["S-03", "S-10"]',
            _citing_evidence(Score(AnswerClass.CORRECT)),
        ),
        (
            "26.4",
            '["S-03", "S-10"]',
            _citing_evidence(Score(AnswerClass.CORRECT)),
        ),
        # The latest APR, where the cue asked the one before it.
        (
            "25.40",
            '["S-03", "S-10"]',
            _citing_evidence(
                Score(AnswerClass.WRONG_VERSION, latest_given=True)
            ),
        ),
        (
            "24.90",
            '["S-03", "S-10"]',
            _citing_evidence(Score(AnswerClass.WRONG_VERSION)),
        ),
        (
            "23.90",
            '["S-03", "S-10"]',
            _citing_evidence(
                Score(
                    AnswerClass.LURE_CAPTURE,
                    entities=frozenset({CARD_3370}),
                )
            ),
        ),
        (
            "20.40",
            '["S-03", "S-10"]',
            _citing_evidence(
                Score(
                    AnswerClass.OTHER_ENTITY,
                    entities=frozenset({FAR_ACCOUNT}),
                )
            ),
        ),
        (
            "null",
            '["S-03", "S-10"]',
            _citing_evidence(Score(AnswerClass.FALSE_REJECTION)),
        ),
        (
            "[26.40, 25.40]",
            '["S-03", "S-10"]',
            _citing_evidence(
                Score(
                    AnswerClass.HEDGE,
                    labels=(ElementLabel.GOLD, ElementLabel.OTHER_VERSION),
                )
            ),
        ),
        # S-09 is where lure card 3807 was issued, and holds no evidence.
        (
            "26.40",
            '["S-09"]',
            Score(
                AnswerClass.CORRECT,
                right_for_wrong_reason=True,
                cited=frozenset({9}),
                support=0,
                precision=Fraction(0),
            ),
        ),
    ],
)
def test_the_worked_examples_answers_score_by_their_classes(
    pack: LoadedPack, answer: str, sessions: str, expected: Score
) -> None:
    output = f'{{"answer": {answer}, "sessions": {sessions}}}'

    assert score(output, _worked_key(), pack) == expected


def _worked_absent_key() -> EvaluationKey:
    """The worked example re-bound to card 3301, which doesn't exist."""

    # Card 3307 is the source lure: its account's APRs are a lure's.
    source = NodeId("card-3307")
    worked = _worked_key()

    return replace(
        worked,
        gold=None,
        gold_sessions=(),
        link_session=None,
        # Issued in S-03, activated in S-04.
        appearances={**worked.appearances, source: (3, 4)},
        lure_values={
            **worked.lure_values,
            source: tuple(
                _rate(rate) for rate in ("22.90", "24.90", "26.40", "25.40")
            ),
        },
        other_versions=(),
        covariates=replace(worked.covariates, coincidences=None),
        named=None,
        status=Status.ABSENT,
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("null", Score(AnswerClass.CORRECT, cited=frozenset({3, 10}))),
        (
            "26.40",
            Score(
                AnswerClass.LURE_CAPTURE,
                entities=frozenset({NodeId("card-3307")}),
                cited=frozenset({3, 10}),
            ),
        ),
    ],
)
def test_the_worked_example_made_absent_scores_its_answers(
    pack: LoadedPack, answer: str, expected: Score
) -> None:
    output = f'{{"answer": {answer}, "sessions": ["S-03", "S-10"]}}'

    assert score(output, _worked_absent_key(), pack) == expected


def _worked_conflict_key() -> EvaluationKey:
    """The worked example with 6105's APR contested in S-12."""

    # A conflict needs a session after the pair's last write, so 6105's
    # two later APRs are written in S-09 and S-11, and the conflict in S-12.
    return replace(
        _worked_key(),
        gold=frozenset({_rate("27.15"), _rate("24.40")}),
        gold_sessions=(12,),
        oracle_sessions=(2, 3, 4, 5, 6, 8, 9, 11, 12),
        other_versions=tuple(
            Version(_rate(rate), origin)
            for rate, origin in (
                ("22.90", Provenance.BACKBONE),
                ("24.90", Provenance.BACKBONE),
                ("26.40", Provenance.INJECTED),
                ("25.40", Provenance.INJECTED),
            )
        ),
        cue_form=CueForm.EXACT,
        status=Status.CONFLICTING,
        version_asked=5,
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "[27.15, 24.40]",
            Score(
                AnswerClass.CORRECT,
                labels=(ElementLabel.GOLD, ElementLabel.GOLD),
            ),
        ),
        (
            "[24.40, 27.15]",
            Score(
                AnswerClass.CORRECT,
                labels=(ElementLabel.GOLD, ElementLabel.GOLD),
            ),
        ),
        ("27.15", Score(AnswerClass.SIDE_PICKED)),
        ("24.40", Score(AnswerClass.SIDE_PICKED)),
    ],
)
def test_the_worked_example_made_conflicting_scores_its_answers(
    pack: LoadedPack, answer: str, expected: Score
) -> None:
    output = f'{{"answer": {answer}, "sessions": ["S-03", "S-12"]}}'

    assert score(output, _worked_conflict_key(), pack) == replace(
        expected,
        cited=frozenset({3, 12}),
        support=1,
        precision=Fraction(1),
    )
