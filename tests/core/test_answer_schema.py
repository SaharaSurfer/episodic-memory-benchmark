import datetime
from decimal import Decimal

import pytest

from mbench.core.answer_schema import (
    AskedRelation,
    InvalidReason,
    ReadAnswer,
    answer_class,
    read_answer,
)
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.values import (
    CounterpartyName,
    DayOfMonth,
    DepositKind,
    InterestRate,
    LastFour,
    MonetaryAmount,
    TransactionKind,
)
from mbench.packs.spec import LoadedPack
from tests.packs.finance.shapes import load_finance


@pytest.fixture(scope="module")
def pack() -> LoadedPack:
    """The finance pack, whose relations the lookup is asked for."""

    return load_finance()


def _output(answer: str, sessions: str = "[]") -> str:
    """An output answering this JSON value and citing these sessions."""

    return f'{{"answer": {answer}, "sessions": {sessions}}}'


@pytest.mark.parametrize(
    ("asked", "cls"),
    [
        (AskedRelation("DEPOSIT_ACCOUNT", "hasInterestRate"), InterestRate),
        (AskedRelation("TRANSACTION", "counterparty"), CounterpartyName),
        # Two types hold `kind`, each of its own class.
        (AskedRelation("TRANSACTION", "kind"), TransactionKind),
        (AskedRelation("DEPOSIT_ACCOUNT", "kind"), DepositKind),
    ],
)
def test_the_answer_class_is_the_relations_class_on_its_type(
    pack: LoadedPack, asked: AskedRelation, cls: type[ValueClass]
) -> None:
    assert answer_class(pack, asked) is cls


def test_a_day_offset_relation_is_answered_as_a_calendar_date(
    pack: LoadedPack,
) -> None:
    asked = AskedRelation("TRANSACTION", "effectiveDate")

    assert answer_class(pack, asked) is CalendarDate


@pytest.mark.parametrize("rate", ["26.40", "26.4"])
def test_a_rate_is_read_as_its_class_however_its_zeros_are_written(
    rate: str,
) -> None:
    assert read_answer(InterestRate, _output(rate)) == ReadAnswer(
        InterestRate(Decimal("26.40")), frozenset()
    )


def test_a_number_reaches_its_class_as_written_never_through_a_float() -> None:
    # A float holds about 16 digits, so it would read 1234567890123456.8.
    read = read_answer(MonetaryAmount, _output("1234567890123456.78"))

    assert isinstance(read, ReadAnswer)
    assert isinstance(read.answer, MonetaryAmount)
    assert read.answer.payload == Decimal("1234567890123456.78")
    assert str(read.answer.payload) == "1234567890123456.78"


def test_whitespace_around_the_object_is_no_text_around_it() -> None:
    output = '\n  {"answer": 26.40, "sessions": []}\n'

    assert read_answer(InterestRate, output) == ReadAnswer(
        InterestRate(Decimal("26.40")), frozenset()
    )


def test_null_is_read_as_no_answer() -> None:
    assert read_answer(InterestRate, _output("null")) == ReadAnswer(
        None, frozenset()
    )


def test_a_list_is_read_as_its_values_in_order_with_repeats() -> None:
    read = read_answer(InterestRate, _output("[27.15, 26.4, 27.15]"))

    assert read == ReadAnswer(
        (
            InterestRate(Decimal("27.15")),
            InterestRate(Decimal("26.40")),
            InterestRate(Decimal("27.15")),
        ),
        frozenset(),
    )


def test_a_value_is_built_but_never_validated() -> None:
    # A rate over 100 and a counterparty spelled otherwise: the scorer reads
    # one as a value its key holds, or refuses it.
    assert read_answer(InterestRate, _output("100.00")) == ReadAnswer(
        InterestRate(Decimal("100.00")), frozenset()
    )
    assert read_answer(
        CounterpartyName, _output('"chang fisher"')
    ) == ReadAnswer(CounterpartyName("chang fisher"), frozenset())


def test_a_day_of_the_month_is_answered_as_a_number() -> None:
    assert read_answer(DayOfMonth, _output("15")) == ReadAnswer(
        DayOfMonth(Decimal("15")), frozenset()
    )


def test_session_labels_are_read_as_indices_repeats_counted_once() -> None:
    output = _output("26.40", '["S-03", "S-12", "S-03"]')

    assert read_answer(InterestRate, output) == ReadAnswer(
        InterestRate(Decimal("26.40")), frozenset({3, 12})
    )


def test_a_label_of_any_session_is_read_however_long_the_history() -> None:
    read = read_answer(InterestRate, _output("26.40", '["S-99"]'))

    assert isinstance(read, ReadAnswer)
    assert read.cited == frozenset({99})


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
def test_text_that_is_not_one_json_document_is_invalid(output: str) -> None:
    assert read_answer(InterestRate, output) is InvalidReason.NOT_JSON


@pytest.mark.parametrize(
    "output",
    [
        _output("NaN"),
        _output("Infinity"),
        _output("-Infinity"),
        _output("26.40", "[NaN]"),
    ],
)
def test_a_non_finite_number_is_refused_at_the_parse(output: str) -> None:
    assert read_answer(InterestRate, output) is InvalidReason.NOT_FINITE


@pytest.mark.parametrize("output", ["26.40", "[26.40]", "null", '"26.40"'])
def test_a_json_document_that_is_not_an_object_is_invalid(
    output: str,
) -> None:
    assert read_answer(InterestRate, output) is InvalidReason.NOT_AN_OBJECT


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
    output: str,
) -> None:
    assert (
        read_answer(InterestRate, output)
        is InvalidReason.NOT_ANSWER_AND_SESSIONS
    )


@pytest.mark.parametrize(
    "sessions",
    [
        '"S-03"',
        "null",
        '{"S-03": 1}',
        "[3]",
        '["S-03", 3]',
        "[true]",
        '[["S-03"]]',
        '["S-3"]',
        '["s-03"]',
    ],
)
def test_sessions_that_are_not_a_list_of_session_labels_are_invalid(
    sessions: str,
) -> None:
    output = _output("26.40", sessions)

    assert read_answer(InterestRate, output) is InvalidReason.NOT_SESSION_LABELS


def test_the_sessions_are_read_before_the_answer() -> None:
    output = _output("[]", "[3]")

    assert read_answer(InterestRate, output) is InvalidReason.NOT_SESSION_LABELS


@pytest.mark.parametrize(
    "answer",
    [
        '{"rate": 26.40}',
        "[26.40, null]",
        "[26.40, [26.40]]",
        '[{"rate": 26.40}]',
        # Every element is a value before any is typed.
        "[true, null]",
    ],
)
def test_an_answer_that_is_not_null_a_value_or_a_list_of_values_is_invalid(
    answer: str,
) -> None:
    assert (
        read_answer(InterestRate, _output(answer)) is InvalidReason.NOT_A_VALUE
    )


def test_an_empty_list_is_invalid() -> None:
    assert read_answer(InterestRate, _output("[]")) is InvalidReason.EMPTY_LIST


@pytest.mark.parametrize(
    ("cls", "answer"),
    [
        (InterestRate, '"26.40"'),
        (LastFour, "4471"),
        (InterestRate, "true"),
        (LastFour, "false"),
        (CalendarDate, "20220303"),
        (CalendarDate, "3"),
        (InterestRate, '[26.40, "24.90"]'),
        (InterestRate, "[26.40, true]"),
    ],
)
def test_an_answer_of_another_json_type_than_its_class_asks_is_invalid(
    cls: type[ValueClass], answer: str
) -> None:
    # A boolean is neither a number nor a string.
    assert read_answer(cls, _output(answer)) is InvalidReason.WRONG_TYPE


def test_a_date_in_its_said_form_is_read_as_the_day() -> None:
    read = read_answer(
        CalendarDate, _output('["3 March 2022", "1 April 2022"]')
    )

    assert read == ReadAnswer(
        (
            CalendarDate(datetime.date(2022, 3, 3)),
            CalendarDate(datetime.date(2022, 4, 1)),
        ),
        frozenset(),
    )


@pytest.mark.parametrize(
    "answer",
    [
        # Its stored form, never read.
        '"2022-03-03"',
        '"March 3, 2022"',
        '"03 March 2022"',
        '"31 February 2022"',
        '["3 March 2022", "2022-03-03"]',
    ],
)
def test_a_date_not_in_its_said_form_of_a_real_day_fails_its_class(
    answer: str,
) -> None:
    assert (
        read_answer(CalendarDate, _output(answer)) is InvalidReason.FAILS_CLASS
    )
