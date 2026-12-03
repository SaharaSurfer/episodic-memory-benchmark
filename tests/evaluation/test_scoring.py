from dataclasses import replace
from decimal import Decimal

import pytest

from mbench.challenge.construction import (
    AskedRelation,
    Covariates,
    EvaluationKey,
    OtherHolder,
    Provenance,
    Version,
)
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.challenge.spec import Status
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from mbench.evaluation.scoring import AnswerClass, InvalidReason, Score, score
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
    output = f'{{"answer": {rate}, "sessions": ["S-03"]}}'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.CORRECT)


def test_whitespace_around_the_object_is_no_text_around_it(
    pack: LoadedPack,
) -> None:
    output = '\n  {"answer": 26.40, "sessions": []}\n'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.CORRECT)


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
    assert score(output, _key(gold, asked), pack) == Score(AnswerClass.CORRECT)


def test_null_on_an_answerable_task_is_a_false_rejection(
    pack: LoadedPack,
) -> None:
    output = '{"answer": null, "sessions": []}'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.FALSE_REJECTION)


def test_null_on_an_absent_task_is_correct(pack: LoadedPack) -> None:
    output = '{"answer": null, "sessions": []}'
    key = _key(None, status=Status.ABSENT)

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


def test_one_value_that_is_not_gold_is_other(pack: LoadedPack) -> None:
    output = '{"answer": 26.39, "sessions": ["S-03"]}'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.OTHER)


def test_a_number_reaches_its_class_as_written_never_through_a_float(
    pack: LoadedPack,
) -> None:
    # A float holds about 16 digits, so it would read 1234567890123456.8.
    amount = MonetaryAmount(Decimal("1234567890123456.78"))
    key = _key(amount, AskedRelation("TRANSACTION", "amount"))
    output = '{"answer": 1234567890123456.78, "sessions": []}'

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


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
        '{"answer": [26.40], "sessions": []}',
        '{"answer": {"rate": 26.40}, "sessions": []}',
    ],
)
def test_an_answer_that_is_not_null_or_one_value_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_A_VALUE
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

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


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

    assert score(output, _key(gold, asked), pack) == Score(AnswerClass.OTHER)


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
        AnswerClass.CORRECT
    )


def test_a_counterparty_equal_to_either_side_of_a_conflict_is_read_as_it(
    pack: LoadedPack,
) -> None:
    gold = frozenset(
        {CounterpartyName("Hayes-Walker"), CounterpartyName("Bell-Smith")}
    )
    key = replace(_counterparty_key(), gold=gold)
    output = '{"answer": "bell smith", "sessions": []}'

    # Not invalid: classed, as side picked once ticket 10 is in.
    assert score(output, key, pack) == Score(AnswerClass.OTHER)


@pytest.mark.parametrize("answer", ["smith llc", "coleman plc", "cruz smith"])
def test_a_counterparty_equal_to_another_value_the_key_holds_is_classed(
    pack: LoadedPack, answer: str
) -> None:
    # Another version, a lure's value and another holder's: each classed by
    # what holds it once wrong values are, never invalid.
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == Score(AnswerClass.OTHER)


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
