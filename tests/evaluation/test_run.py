import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.core.answer_schema import InvalidReason
from mbench.core.llm_client.client import LlmResponse, Usage
from mbench.core.records.ids import NodeId
from mbench.evaluation.conditions import Condition
from mbench.evaluation.run import (
    AnswerFileError,
    AnswerRecord,
    answer_file_text,
    read_answer_file,
)
from mbench.evaluation.scoring import AnswerClass, ElementLabel, Score

# One score of each class, each with the fields its class fills.
SCORES = {
    AnswerClass.INVALID: Score(AnswerClass.INVALID, InvalidReason.NOT_JSON),
    AnswerClass.CORRECT: Score(
        AnswerClass.CORRECT,
        cited=frozenset({3, 11}),
        support=0,
        precision=Fraction(1, 2),
        right_for_wrong_reason=True,
    ),
    AnswerClass.FALSE_REJECTION: Score(AnswerClass.FALSE_REJECTION, support=0),
    AnswerClass.HEDGE: Score(
        AnswerClass.HEDGE,
        labels=(ElementLabel.GOLD, ElementLabel.LURE, ElementLabel.GOLD),
        cited=frozenset({2}),
        support=1,
        precision=Fraction(1),
    ),
    AnswerClass.SIDE_PICKED: Score(
        AnswerClass.SIDE_PICKED, cited=frozenset({4}), support=1
    ),
    AnswerClass.OVER_INCLUSIVE: Score(
        AnswerClass.OVER_INCLUSIVE,
        labels=(
            ElementLabel.GOLD,
            ElementLabel.GOLD,
            ElementLabel.OTHER_ENTITY,
            ElementLabel.UNKNOWN,
            ElementLabel.OTHER_VERSION,
        ),
        support=0,
    ),
    AnswerClass.AMBIGUOUS: Score(
        AnswerClass.AMBIGUOUS,
        captures=frozenset(
            {AnswerClass.WRONG_VERSION, AnswerClass.LURE_CAPTURE}
        ),
        entities=frozenset({NodeId("e10"), NodeId("e2")}),
        support=0,
    ),
    AnswerClass.WRONG_VERSION: Score(
        AnswerClass.WRONG_VERSION,
        latest_given=True,
        cited=frozenset({0, 5, 9}),
        support=0,
        precision=Fraction(1, 3),
    ),
    AnswerClass.LURE_CAPTURE: Score(
        AnswerClass.LURE_CAPTURE, entities=frozenset({NodeId("e7")})
    ),
    AnswerClass.OTHER_ENTITY: Score(
        AnswerClass.OTHER_ENTITY,
        entities=frozenset({NodeId("e3"), NodeId("e4")}),
        support=0,
    ),
    AnswerClass.OTHER: Score(AnswerClass.OTHER, support=0),
}

USAGE = Usage(
    input_tokens=1200,
    output_tokens=40,
    cost=0.000123456789,
    reasoning_tokens=12,
    cached_input_tokens=1024,
)


def _record(
    condition: Condition = Condition.CLOSED_BOOK,
    score: Score = SCORES[AnswerClass.CORRECT],
) -> AnswerRecord:
    """A record of the condition, scored as given."""

    return AnswerRecord(
        condition=condition,
        response=LlmResponse(
            text='{"answer": "$5.00", "sessions": ["S-03"]}',
            model="maker/model-1",
            provider="maker",
            usage=USAGE,
        ),
        constrained=True,
        score=score,
    )


def _records() -> list[AnswerRecord]:
    """One record per condition, in condition order."""

    return [_record(condition) for condition in Condition]


def _written(path: Path, records: list[AnswerRecord]) -> Path:
    """The path, holding the records as an answer file."""

    path.write_text(answer_file_text(records), encoding="utf-8")
    return path


def test_every_answer_class_has_a_score_here() -> None:
    assert set(SCORES) == set(AnswerClass)


@pytest.mark.parametrize("answer_class", list(AnswerClass), ids=str)
def test_a_record_of_each_answer_class_reads_back_equal(
    tmp_path: Path, answer_class: AnswerClass
) -> None:
    records = _records()
    records[2] = _record(Condition.DIALOGUE_ORACLE, SCORES[answer_class])

    read = read_answer_file(_written(tmp_path / "s.jsonl", records))

    assert list(read) == records


def test_a_record_holds_its_fields_on_one_line() -> None:
    text = answer_file_text(_records())

    lines = text.splitlines(keepends=True)
    first = json.loads(lines[0])

    assert len(lines) == 5
    assert all(line.endswith("}\n") for line in lines)
    assert list(first) == [
        "condition",
        "text",
        "model",
        "provider",
        "usage",
        "constrained",
        "score",
    ]
    assert first["condition"] == "closed_book"
    assert first["usage"] == {
        "input_tokens": 1200,
        "output_tokens": 40,
        "cost": 0.000123456789,
        "reasoning_tokens": 12,
        "cached_input_tokens": 1024,
    }
    assert list(first["score"]) == [
        "answer_class",
        "invalid_reason",
        "captures",
        "entities",
        "latest_given",
        "right_for_wrong_reason",
        "labels",
        "cited",
        "support",
        "precision",
    ]


def test_a_precision_of_a_third_survives_the_round_trip_exactly(
    tmp_path: Path,
) -> None:
    records = [
        _record(condition, SCORES[AnswerClass.WRONG_VERSION])
        for condition in Condition
    ]

    path = _written(tmp_path / "s.jsonl", records)
    read = read_answer_file(path)

    assert json.loads(path.read_text().splitlines()[0])["score"][
        "precision"
    ] == {"numerator": 1, "denominator": 3}
    assert {record.score.precision for record in read} == {Fraction(1, 3)}


def test_an_unreported_usage_reads_back_unreported(tmp_path: Path) -> None:
    unreported = Usage(input_tokens=0, output_tokens=0, cost=None)
    records = [
        replace(record, response=replace(record.response, usage=unreported))
        for record in _records()
    ]

    read = read_answer_file(_written(tmp_path / "s.jsonl", records))

    assert {record.response.usage for record in read} == {unreported}


@pytest.mark.parametrize(
    "breaking", ["\u2028", "\u2029", "\x85", "\r", "\x0b"], ids=repr
)
def test_an_output_holding_what_python_breaks_lines_at_reads_back(
    tmp_path: Path, breaking: str
) -> None:
    records = [
        replace(
            record,
            response=replace(record.response, text=f"one{breaking}two"),
        )
        for record in _records()
    ]

    read = read_answer_file(_written(tmp_path / "s.jsonl", records))

    assert list(read) == records


def _file_of_lines(path: Path, conditions: list[Condition]) -> Path:
    """The path holding the conditions' lines, whatever their count or order."""

    lines = answer_file_text(_records()).splitlines(keepends=True)
    by_condition = dict(zip(Condition, lines, strict=True))
    path.write_text(
        "".join(by_condition[condition] for condition in conditions),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("conditions", "problem"),
    [
        (list(Condition)[:4], "holds 4 records, not 5"),
        ([*Condition, Condition.CLOSED_BOOK], "holds 6 records, not 5"),
        ([], "holds 0 records, not 5"),
        (
            [
                Condition.CLOSED_BOOK,
                Condition.GRAPH_FULL,
                Condition.DIALOGUE_ORACLE,
                Condition.GRAPH_ORACLE,
                Condition.DIALOGUE_FULL,
            ],
            "line 2 is graph_full, not graph_oracle",
        ),
    ],
    ids=["four", "six", "none", "out of order"],
)
def test_a_file_of_another_count_or_order_is_refused_naming_it(
    tmp_path: Path, conditions: list[Condition], problem: str
) -> None:
    path = _file_of_lines(tmp_path / "s.jsonl", conditions)

    with pytest.raises(AnswerFileError) as refused:
        read_answer_file(path)

    assert str(refused.value) == f"{path}: {problem}"


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("not json\n", "line 1 is not JSON"),
        ('{"condition": "closed_book"}\n', "line 1 text is missing"),
        ("[]\n", "line 1 needs an object"),
    ],
    ids=["not json", "missing field", "not an object"],
)
def test_a_line_that_is_no_record_is_refused_naming_file_and_line(
    tmp_path: Path, line: str, problem: str
) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(line, encoding="utf-8")

    with pytest.raises(AnswerFileError) as refused:
        read_answer_file(path)

    assert str(refused.value).startswith(f"{path}: {problem}")


def test_a_missing_file_is_refused_naming_it(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"

    with pytest.raises(AnswerFileError, match=rf"^{path}: "):
        read_answer_file(path)


@pytest.mark.parametrize(
    "records",
    [_records()[:4], list(reversed(_records()))],
    ids=["four", "reversed"],
)
def test_records_of_another_count_or_order_are_never_written(
    records: list[AnswerRecord],
) -> None:
    with pytest.raises(ValueError, match="conditions"):
        answer_file_text(records)
