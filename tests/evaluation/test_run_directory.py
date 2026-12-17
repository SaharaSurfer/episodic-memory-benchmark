import json
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.config import Cell
from mbench.core.answer_schema import InvalidReason
from mbench.core.llm_client.batch_transport import BatchStatus, BilledCost
from mbench.core.llm_client.client import Blocked, LlmResponse, Usage
from mbench.core.records.ids import NodeId
from mbench.evaluation.conditions import Condition
from mbench.evaluation.run_directory import (
    AnswerRecord,
    BlockedRecord,
    EndedBatch,
    LeftOut,
    PendingBatch,
    RunFileError,
    WalkedTask,
    check_run_of,
    read_answers,
    read_ended_batches,
    read_pending_batch,
    remove_pending,
    remove_temporary_files,
    walk,
    write_answers,
    write_ended,
    write_pending,
    write_report,
    write_run_file,
)
from mbench.evaluation.scoring import AnswerClass, ElementLabel, Score
from mbench.evaluation.units import Unit
from mbench.pass_run import BatchRefusedError
from mbench.task import BatchParameters, TaskPlace
from tests.batches import SIMPLEST, metadata_batch
from tests.directory import files

# A cell of its own level, so the paths below name it whatever the tests'
# level is.
CELL = Cell(8, SIMPLEST.spec)
BATCH = BatchParameters(7, (CELL,), 4)
UNIT = Unit(TaskPlace(CELL, 0), "small-1")
ANSWER_FILE = "answers/8-1-latest-0-answerable-0/0/small-1.jsonl"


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


def _written(
    run: Path, records: Sequence[AnswerRecord | BlockedRecord]
) -> Path:
    """The unit's answer file in the run, written with the records."""

    write_answers(run, UNIT, records)
    return run / ANSWER_FILE


def test_every_answer_class_has_a_score_here() -> None:
    assert set(SCORES) == set(AnswerClass)


@pytest.mark.parametrize("answer_class", list(AnswerClass), ids=str)
def test_a_record_of_each_answer_class_reads_back_equal(
    tmp_path: Path, answer_class: AnswerClass
) -> None:
    records = _records()
    records[2] = _record(Condition.DIALOGUE_ORACLE, SCORES[answer_class])

    _written(tmp_path, records)

    assert read_answers(tmp_path, UNIT) == tuple(records)


def test_a_record_holds_its_fields_on_one_line(tmp_path: Path) -> None:
    text = _written(tmp_path, _records()).read_text(encoding="utf-8")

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


def test_a_blocked_record_holds_the_block_alone_and_reads_back_equal(
    tmp_path: Path,
) -> None:
    records: list[AnswerRecord | BlockedRecord] = list(_records())
    records[3] = BlockedRecord(
        Condition.GRAPH_FULL, Blocked(400, '{"error":"data_inspection_failed"}')
    )

    path = _written(tmp_path, records)

    assert json.loads(path.read_text().splitlines()[3]) == {
        "condition": "graph_full",
        "blocked": {
            "status": 400,
            "body": '{"error":"data_inspection_failed"}',
        },
    }
    assert read_answers(tmp_path, UNIT) == tuple(records)


def test_a_precision_of_a_third_is_written_as_its_exact_fraction(
    tmp_path: Path,
) -> None:
    records = [
        _record(condition, SCORES[AnswerClass.WRONG_VERSION])
        for condition in Condition
    ]

    path = _written(tmp_path, records)

    assert json.loads(path.read_text().splitlines()[0])["score"][
        "precision"
    ] == {"numerator": 1, "denominator": 3}


def test_an_unreported_usage_reads_back_unreported(tmp_path: Path) -> None:
    unreported = Usage(input_tokens=0, output_tokens=0, cost=None)
    records = [
        replace(record, response=replace(record.response, usage=unreported))
        for record in _records()
    ]

    _written(tmp_path, records)

    assert read_answers(tmp_path, UNIT) == tuple(records)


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

    _written(tmp_path, records)

    assert read_answers(tmp_path, UNIT) == tuple(records)


def _file_of_lines(run: Path, conditions: list[Condition]) -> Path:
    """The unit's answer file holding the conditions' lines, as given."""

    path = _written(run, _records())
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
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
    path = _file_of_lines(tmp_path, conditions)

    with pytest.raises(RunFileError) as refused:
        read_answers(tmp_path, UNIT)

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
    path = _written(tmp_path, _records())
    path.write_text(line, encoding="utf-8")

    with pytest.raises(RunFileError) as refused:
        read_answers(tmp_path, UNIT)

    assert str(refused.value).startswith(f"{path}: {problem}")


def test_a_missing_answer_file_is_refused_naming_it(tmp_path: Path) -> None:
    path = tmp_path / ANSWER_FILE

    with pytest.raises(RunFileError, match=rf"^{path}: "):
        read_answers(tmp_path, UNIT)


@pytest.mark.parametrize(
    "records",
    [_records()[:4], list(reversed(_records()))],
    ids=["four", "reversed"],
)
def test_records_of_another_count_or_order_are_never_written(
    tmp_path: Path, records: list[AnswerRecord]
) -> None:
    with pytest.raises(ValueError, match="conditions"):
        write_answers(tmp_path, UNIT, records)

    assert files(tmp_path) == {}


def test_each_file_of_a_run_sits_where_the_layout_puts_it(
    tmp_path: Path,
) -> None:
    write_run_file(tmp_path, BATCH)
    write_answers(tmp_path, Unit(TaskPlace(CELL, 3), "big"), _records())
    write_pending(tmp_path, PendingBatch("big", "batch-1", ("a/b",)))
    write_ended(
        tmp_path,
        EndedBatch("big", "batch-0", ("a/b",), BatchStatus.EXPIRED, None),
    )
    write_report(tmp_path, "{}\n")

    assert sorted(files(tmp_path)) == [
        "answers/8-1-latest-0-answerable-0/3/big.jsonl",
        "batches/big.json",
        "batches/ended/big/batch-0.json",
        "report.json",
        "run.json",
    ]


def test_run_json_holds_the_batch_seed_cells_and_tasks_per_cell(
    tmp_path: Path,
) -> None:
    write_run_file(tmp_path, BATCH)

    assert json.loads((tmp_path / "run.json").read_text()) == {
        "batch_seed": 7,
        "cells": [
            {
                "num_sessions": 8,
                "versions": 1,
                "mode": "latest",
                "lures": 0,
                "status": "answerable",
                "hops": 0,
            }
        ],
        "tasks_per_cell": 4,
    }


def test_an_earlier_runs_file_is_never_written_over(tmp_path: Path) -> None:
    write_run_file(tmp_path, BATCH)

    write_run_file(tmp_path, replace(BATCH, batch_seed=8))

    check_run_of(tmp_path, BATCH)


def test_a_directory_without_run_json_holds_no_run(tmp_path: Path) -> None:
    with pytest.raises(BatchRefusedError) as refused:
        check_run_of(tmp_path, BATCH)

    assert str(refused.value) == f"{tmp_path}: holds no run; evaluate the batch"


@pytest.mark.parametrize(
    ("text", "problem"),
    [("{", "not JSON: "), ("{}", "batch_seed is missing")],
    ids=["not json", "no batch"],
)
def test_a_run_json_that_is_no_batch_is_refused_naming_it(
    tmp_path: Path, text: str, problem: str
) -> None:
    (tmp_path / "run.json").write_text(text)

    with pytest.raises(RunFileError) as refused:
        check_run_of(tmp_path, BATCH)

    assert str(refused.value).startswith(f"{tmp_path / 'run.json'}: {problem}")


def test_a_pending_batch_reads_back_as_written_until_removed(
    tmp_path: Path,
) -> None:
    pending = PendingBatch("big", "batch-1", ("a/0/big/x", "a/0/big/y"))
    before = read_pending_batch(tmp_path, "big")

    write_pending(tmp_path, pending)
    read = read_pending_batch(tmp_path, "big")
    remove_pending(tmp_path, "big")

    assert before is None
    assert read == pending
    assert read_pending_batch(tmp_path, "big") is None
    assert read_pending_batch(tmp_path, "small-1") is None


def test_a_pending_file_holds_the_batch_id_and_custom_ids(
    tmp_path: Path,
) -> None:
    write_pending(tmp_path, PendingBatch("big", "batch-1", ("a/0", "a/1")))

    assert json.loads((tmp_path / "batches/big.json").read_text()) == {
        "batch_id": "batch-1",
        "custom_ids": ["a/0", "a/1"],
    }


@pytest.mark.parametrize(
    ("text", "problem"),
    [("{", "not JSON: "), ('{"batch_id": "b"}', "custom_ids is missing")],
    ids=["not json", "no batch"],
)
def test_a_pending_file_that_is_no_batch_is_refused_naming_it(
    tmp_path: Path, text: str, problem: str
) -> None:
    (tmp_path / "batches").mkdir()
    (tmp_path / "batches/big.json").write_text(text)

    with pytest.raises(RunFileError) as refused:
        read_pending_batch(tmp_path, "big")

    assert str(refused.value).startswith(
        f"{tmp_path / 'batches/big.json'}: {problem}"
    )


def test_a_missing_pending_file_cannot_be_removed_and_is_named(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        RunFileError, match=rf"^{tmp_path / 'batches/big.json'}: "
    ):
        remove_pending(tmp_path, "big")


def test_ended_batches_read_back_as_written_in_the_order_of_their_ids(
    tmp_path: Path,
) -> None:
    later = EndedBatch(
        "big",
        "batch-2",
        ("a/0/big/x",),
        BatchStatus.FINISHED,
        BilledCost(0.000617, 1200, 34, is_byok=False),
    )
    earlier = EndedBatch(
        "big", "batch-1", ("a/0/big/x", "a/0/big/y"), BatchStatus.FAILED, None
    )
    other = EndedBatch("small", "batch-3", ("b",), BatchStatus.EXPIRED, None)
    before = read_ended_batches(tmp_path, "big")

    for ended in (later, earlier, other):
        write_ended(tmp_path, ended)

    assert before == ()
    assert read_ended_batches(tmp_path, "big") == (earlier, later)
    assert read_ended_batches(tmp_path, "small") == (other,)


def test_an_ended_file_holds_the_ids_how_it_ended_and_the_billed_cost(
    tmp_path: Path,
) -> None:
    write_ended(
        tmp_path,
        EndedBatch(
            "big",
            "batch-1",
            ("a/0", "a/1"),
            BatchStatus.FINISHED,
            BilledCost(0.25, 30, 4, is_byok=None),
        ),
    )
    write_ended(
        tmp_path,
        EndedBatch("big", "batch-2", ("a/0",), BatchStatus.CANCELLED, None),
    )

    assert json.loads(
        (tmp_path / "batches/ended/big/batch-1.json").read_text()
    ) == {
        "batch_id": "batch-1",
        "custom_ids": ["a/0", "a/1"],
        "ended": "finished",
        "billed": {
            "cost": 0.25,
            "input_tokens": 30,
            "output_tokens": 4,
            "is_byok": None,
        },
    }
    assert json.loads(
        (tmp_path / "batches/ended/big/batch-2.json").read_text()
    ) == {
        "batch_id": "batch-2",
        "custom_ids": ["a/0"],
        "ended": "cancelled",
        "billed": None,
    }


def test_a_batch_in_progress_has_no_ended_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="in_progress"):
        write_ended(
            tmp_path,
            EndedBatch("big", "b", ("a",), BatchStatus.IN_PROGRESS, None),
        )

    assert files(tmp_path) == {}


def test_an_ended_file_that_is_no_batch_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "batches/ended/big/batch-1.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"batch_id": "batch-1"}')

    with pytest.raises(RunFileError, match=rf"^{path}: custom_ids is missing"):
        read_ended_batches(tmp_path, "big")


def test_only_the_runs_temporary_names_are_removed(tmp_path: Path) -> None:
    held = [
        "run.json.tmp",
        "answers/8-1-latest-0-answerable-0/0/big.jsonl.tmp",
        "batches/big.json.tmp",
        "batches/ended/big/batch-1.json.tmp",
        "report.json.tmp",
        # Not names the run writes, so they stay.
        "notes.tmp",
        "answers/notes.jsonl.tmp",
        "batches/big.jsonl.tmp",
    ]
    for name in held:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{")

    remove_temporary_files(tmp_path)

    assert sorted(files(tmp_path)) == [
        "answers/notes.jsonl.tmp",
        "batches/big.jsonl.tmp",
        "notes.tmp",
    ]


def test_the_walk_gives_each_task_why_it_is_left_out_or_its_units(
    tmp_path: Path,
) -> None:
    unfilled, failed, unrendered, answerable = (
        TaskPlace(CELL, index) for index in range(4)
    )
    batch = metadata_batch(
        tmp_path / "batch",
        BATCH,
        unfilled=[unfilled],
        render_failed=[failed],
        unrendered=[unrendered],
    )
    run = tmp_path / "run"
    # Any task's answer file counts only for a task answerable.
    for place in (failed, unrendered, answerable):
        write_answers(run, Unit(place, "big"), _records())

    walked = walk(batch, BATCH, run, ["small-1", "big", "mid"])

    tasks = dict(BATCH.tasks())
    assert walked == (
        WalkedTask(unfilled, tasks[unfilled], LeftOut.UNFILLED, ()),
        WalkedTask(failed, tasks[failed], LeftOut.RENDER_FAILED, ()),
        WalkedTask(unrendered, tasks[unrendered], LeftOut.UNRENDERED, ()),
        WalkedTask(
            answerable,
            tasks[answerable],
            None,
            (
                (Unit(answerable, "small-1"), False),
                (Unit(answerable, "big"), True),
                (Unit(answerable, "mid"), False),
            ),
        ),
    )
