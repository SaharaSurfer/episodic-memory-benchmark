from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from mbench.challenge.spec import Status
from mbench.config import Cell
from mbench.core.llm_client.batch_transport import BatchStatus
from mbench.core.llm_client.client import Blocked, LlmResponse, Usage
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.pooled_runs import (
    BatchRun,
    LeftOutTask,
    PooledAnswer,
    PooledBatch,
    PooledBlock,
    RenderedTask,
    RunUnit,
    read_ended,
    read_runs,
)
from mbench.evaluation.run_directory import (
    AnswerRecord,
    BlockedRecord,
    EndedBatch,
    LeftOut,
    write_answers,
    write_ended,
    write_run_file,
)
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.evaluation.units import Unit
from mbench.pass_run import BatchRefusedError
from mbench.task import BatchParameters, TaskPlace
from tests.batches import SIMPLEST, metadata_batch

BATCH_SEED = 7


def _subject(name: str, path: CallPath = CallPath.SYNC) -> SubjectSettings:
    """A Subject of that name and path, on a model of the same name."""

    return SubjectSettings(
        name=name,
        model=f"maker/{name}",
        provider="maker",
        card={},
        sampling={},
        path=path,
        request_bytes=400_000,
        input_price=0.05,
        output_price=0.16,
    )


# Listed small before big, so the Subjects' order is the config's, not the
# names'.
CONFIG = EvaluationConfig(
    subjects=(_subject("small-1"), _subject("big")),
    stopping_rule=StoppingRule(
        big="big",
        small=("small-1",),
        floor=0.1,
        ceiling=0.9,
        alpha=0.05,
        gap=10,
    ),
)

# A batch of an answerable cell and an absent one at the smallest level, and
# the answerable cell again at a larger one, two tasks each. Their levels are
# their own: the batch is metadata alone, so nothing is built at them.
ANSWERABLE_8 = Cell(8, SIMPLEST.spec)
ABSENT_8 = replace(
    ANSWERABLE_8, spec=replace(ANSWERABLE_8.spec, status=Status.ABSENT)
)
ANSWERABLE_20 = Cell(20, SIMPLEST.spec)
MIXED = BatchParameters(BATCH_SEED, (ANSWERABLE_8, ABSENT_8, ANSWERABLE_20), 2)
# One cell's three tasks.
ONE_CELL = BatchParameters(BATCH_SEED, (SIMPLEST,), 3)


@pytest.fixture
def mixed_batch(tmp_path: Path) -> Path:
    """A complete batch of the mixed cells, with no task file written."""

    return metadata_batch(tmp_path / "mixed", MIXED)


def _records(answer_class: AnswerClass) -> tuple[AnswerRecord, ...]:
    """A unit's five records, one per condition, each scored in the class."""

    return tuple(
        AnswerRecord(
            condition=condition,
            response=LlmResponse(
                text='{"answer": "$5.00", "sessions": ["S-03"]}',
                model="maker/model-1",
                provider="maker",
                usage=Usage(input_tokens=1200, output_tokens=40, cost=None),
            ),
            constrained=True,
            score=Score(answer_class),
        )
        for condition in Condition
    )


RIGHT = _records(AnswerClass.CORRECT)
WRONG = _records(AnswerClass.OTHER)


def _run(
    path: Path,
    answered: Mapping[
        tuple[Cell, int, str], Sequence[AnswerRecord | BlockedRecord]
    ],
    parameters: BatchParameters = MIXED,
) -> Path:
    """A run of the batch holding each unit's records."""

    write_run_file(path, parameters)

    for (cell, index, subject), records in answered.items():
        write_answers(path, Unit(TaskPlace(cell, index), subject), records)

    return path


def test_a_directory_holding_no_run_is_refused_naming_it(
    mixed_batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()

    with pytest.raises(BatchRefusedError, match=f"^{run}: holds no run"):
        read_runs(CONFIG, [BatchRun(mixed_batch, run)])


def test_a_run_of_another_batch_is_refused_naming_it(
    mixed_batch: Path, tmp_path: Path
) -> None:
    run = _run(tmp_path / "run", {}, replace(MIXED, batch_seed=8))

    with pytest.raises(
        BatchRefusedError, match=f"^{run}: answers another batch: "
    ):
        read_runs(CONFIG, [BatchRun(mixed_batch, run)])


def test_a_copy_of_a_batch_is_refused_naming_both(
    mixed_batch: Path, tmp_path: Path
) -> None:
    run = _run(tmp_path / "run", {})
    copy = metadata_batch(tmp_path / "copy", MIXED)

    with pytest.raises(
        BatchRefusedError,
        match=f"^{copy}: is the batch {mixed_batch} again; its answers"
        " would count twice$",
    ):
        read_runs(CONFIG, [BatchRun(mixed_batch, run), BatchRun(copy, run)])


def test_one_batch_given_with_two_runs_is_read_its_tasks_rendered_twice(
    mixed_batch: Path, tmp_path: Path
) -> None:
    first = _run(tmp_path / "first", {(ANSWERABLE_8, 0, "big"): RIGHT})
    second = _run(tmp_path / "second", {(ANSWERABLE_8, 0, "big"): WRONG})
    pairs = (BatchRun(mixed_batch, first), BatchRun(mixed_batch, second))

    read = read_runs(CONFIG, pairs)

    tasks = tuple(
        RenderedTask(mixed_batch, place, task) for place, task in MIXED.tasks()
    )
    assert read.pairs == pairs
    assert read.rendered == (*tasks, *tasks)
    assert [answer.batch_at for answer in read.answers] == [0] * 5 + [1] * 5
    assert read.units == 24


def test_a_run_missing_a_unit_gives_it_as_not_yet_answered(
    tmp_path: Path,
) -> None:
    batch = metadata_batch(tmp_path / "batch", ONE_CELL)
    run = _run(
        tmp_path / "run",
        {
            (SIMPLEST, index, subject): RIGHT
            for index in range(3)
            for subject in ("small-1", "big")
            if (index, subject) != (2, "big")
        },
        ONE_CELL,
    )

    read = read_runs(CONFIG, [BatchRun(batch, run)])

    assert read.not_answered == (
        RunUnit(run, Unit(TaskPlace(SIMPLEST, 2), "big")),
    )
    assert read.units == 6
    assert len(read.answers) == 25


def test_tasks_left_out_are_listed_with_their_reason_and_owe_no_units(
    tmp_path: Path,
) -> None:
    unrendered = TaskPlace(ANSWERABLE_8, 1)
    unfilled = [TaskPlace(ABSENT_8, 0), TaskPlace(ABSENT_8, 1)]
    failed = TaskPlace(ANSWERABLE_20, 1)
    batch = metadata_batch(
        tmp_path / "batch", MIXED, unfilled, [failed], [unrendered]
    )
    answered = [TaskPlace(ANSWERABLE_8, 0), TaskPlace(ANSWERABLE_20, 0)]
    run = _run(
        tmp_path / "run",
        {
            (place.cell, place.index, subject): RIGHT
            for place in answered
            for subject in ("small-1", "big")
        },
    )

    read = read_runs(CONFIG, [BatchRun(batch, run)])

    assert read.left_out == (
        LeftOutTask(batch, unrendered, LeftOut.UNRENDERED),
        LeftOutTask(batch, unfilled[0], LeftOut.UNFILLED),
        LeftOutTask(batch, unfilled[1], LeftOut.UNFILLED),
        LeftOutTask(batch, failed, LeftOut.RENDER_FAILED),
    )
    assert [task.place for task in read.rendered] == answered
    # The answered tasks' units alone: one left out owes none.
    assert read.units == 4
    assert read.not_answered == ()


def test_two_pairs_give_the_answers_of_both_each_with_its_batchs_place(
    tmp_path: Path,
) -> None:
    # Two batches of the same cells: their places coincide, their tasks
    # don't.
    extension = replace(MIXED, batch_seed=BATCH_SEED + 1)
    first = metadata_batch(tmp_path / "first", MIXED)
    second = metadata_batch(tmp_path / "second", extension)
    first_run = _run(
        tmp_path / "first-run",
        {
            (ANSWERABLE_8, 0, "big"): WRONG,
            (ANSWERABLE_8, 0, "small-1"): RIGHT,
        },
    )
    second_run = _run(
        tmp_path / "second-run",
        {
            (ANSWERABLE_20, 1, "big"): RIGHT,
            (ANSWERABLE_8, 0, "small-1"): WRONG,
            (ANSWERABLE_8, 0, "big"): RIGHT,
        },
        extension,
    )

    read = read_runs(
        CONFIG, [BatchRun(first, first_run), BatchRun(second, second_run)]
    )

    # In the pairs' order, then batch order, then the config's Subject order.
    at_8, at_20 = TaskPlace(ANSWERABLE_8, 0), TaskPlace(ANSWERABLE_20, 1)
    assert read.answers == tuple(
        PooledAnswer(batch_at, place, subject, record)
        for batch_at, place, subject, records in (
            (0, at_8, "small-1", RIGHT),
            (0, at_8, "big", WRONG),
            (1, at_8, "small-1", WRONG),
            (1, at_8, "big", RIGHT),
            (1, at_20, "big", RIGHT),
        )
        for record in records
    )
    assert read.levels == (8, 20)


def test_a_blocked_record_is_read_apart_from_the_answers_and_owes_nothing(
    mixed_batch: Path, tmp_path: Path
) -> None:
    blocked = BlockedRecord(Condition.GRAPH_FULL, Blocked(400, "blocked"))
    with_block: tuple[AnswerRecord | BlockedRecord, ...] = (
        *RIGHT[:3],
        blocked,
        RIGHT[4],
    )
    run = _run(
        tmp_path / "run",
        {
            (cell, index, subject): with_block
            if (cell, index, subject) == (ANSWERABLE_20, 1, "big")
            else RIGHT
            for cell in MIXED.cells
            for index in range(2)
            for subject in ("small-1", "big")
        },
    )

    read = read_runs(CONFIG, [BatchRun(mixed_batch, run)])

    place = TaskPlace(ANSWERABLE_20, 1)
    assert read.blocked == (PooledBlock(0, place, "big", blocked),)
    assert [
        answer.record.condition
        for answer in read.answers
        if (answer.place, answer.subject) == (place, "big")
    ] == [
        Condition.CLOSED_BOOK,
        Condition.GRAPH_ORACLE,
        Condition.DIALOGUE_ORACLE,
        Condition.DIALOGUE_FULL,
    ]
    assert len(read.answers) == 59
    assert read.not_answered == ()


def test_ended_batches_are_read_for_each_batch_path_subject_of_each_pair(
    tmp_path: Path,
) -> None:
    config = replace(
        CONFIG,
        subjects=(*CONFIG.subjects, _subject("bulk", CallPath.BATCH)),
    )
    extension = replace(MIXED, batch_seed=BATCH_SEED + 1)
    first = metadata_batch(tmp_path / "first", MIXED)
    second = metadata_batch(tmp_path / "second", extension)
    first_run = _run(tmp_path / "first-run", {})
    second_run = _run(tmp_path / "second-run", {}, extension)
    expired = EndedBatch("bulk", "b-1", ("x",), BatchStatus.EXPIRED, None)
    finished = EndedBatch("bulk", "b-2", ("y",), BatchStatus.FINISHED, None)
    later = EndedBatch("bulk", "b-3", ("z",), BatchStatus.FINISHED, None)
    for run, ended in (
        (first_run, expired),
        (second_run, finished),
        (second_run, later),
        # A sync Subject has no batches; were a file there, it is not read.
        (second_run, replace(finished, subject="big")),
    ):
        write_ended(run, ended)

    read = read_ended(
        config, [BatchRun(first, first_run), BatchRun(second, second_run)]
    )

    assert read == (
        PooledBatch(0, expired),
        PooledBatch(1, finished),
        PooledBatch(1, later),
    )
