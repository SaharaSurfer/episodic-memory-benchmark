from decimal import Decimal

import pytest

from mbench.challenge.construction import (
    AskedRelation,
    Covariates,
    EvaluationKey,
)
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.challenge.spec import Status
from mbench.core.values.protocol import ValueClass
from mbench.evaluation.scoring import AnswerClass, InvalidReason, Score, score
from mbench.packs.finance.values import (
    DEPOSIT,
    SAVINGS,
    InterestRate,
    MonetaryAmount,
)
from mbench.packs.spec import LoadedPack

DEPOSIT_RATE = AskedRelation("DEPOSIT_ACCOUNT", "hasInterestRate")
RATE = InterestRate(Decimal("26.40"))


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
