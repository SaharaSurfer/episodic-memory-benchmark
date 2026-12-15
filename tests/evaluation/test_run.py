import json
import shutil
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.batch_directory import (
    metadata,
    read_dialogue_twin,
    read_evaluation_key,
    read_graph_twin,
    read_question,
)
from mbench.build_pass import write_batch
from mbench.core.answer_schema import InvalidReason
from mbench.core.llm_client.batch_transport import (
    BatchRow,
    BatchStatus,
    RowError,
)
from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Usage,
)
from mbench.core.llm_client.recording import RecordingClient, cassette_file
from mbench.core.records.ids import NodeId
from mbench.evaluation.conditions import Condition, user_message
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.run import (
    AnswerFileError,
    AnswerRecord,
    EndedBatch,
    EvaluationSummary,
    PendingBatch,
    PendingBatchError,
    Unit,
    UnknownSubjectError,
    answer_file_text,
    evaluate_batch,
    read_answer_file,
)
from mbench.evaluation.scoring import AnswerClass, ElementLabel, Score
from mbench.evaluation.subject_texts import SubjectTexts, load_subject_texts
from mbench.pass_run import (
    BatchRefusedError,
    TaskFailedError,
    TaskInterruptedError,
    Workers,
)
from mbench.render_pass import render_batch
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, CellsAndCount, TaskPlace
from mbench.written_form import written_form
from tests.batches import (
    REFUSED,
    REFUSED_NAME,
    SIMPLEST,
    SIMPLEST_NAME,
    SIMPLEST_PLACES,
    SIMPLEST_TASKS,
    write_mixed_batch,
)
from tests.core.llm_client.fake_batch_transport import (
    FakeBatchTransport,
    rows_answering,
)
from tests.core.llm_client.fake_client import (
    FakeClient,
    Responder,
    answered,
    echo,
    no_call,
)
from tests.directory import files
from tests.renderers import FailingStubRenderer, StubRenderer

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


BATCH_SEED = 7


def _subject(name: str) -> SubjectSettings:
    """A Subject of that name, on a model of the same name."""

    return SubjectSettings(
        name=name,
        model=f"maker/{name}",
        provider="maker",
        card={},
        sampling={"temperature": 0.6},
        path=CallPath.SYNC,
        request_bytes=400_000,
        input_price=0.05,
        output_price=0.16,
    )


# The Subjects' names, in the config's order.
SUBJECTS = ("small-1", "big")
# Listed small before big, so the Subjects' order is the config's, not the
# names'.
CONFIG = EvaluationConfig(
    subjects=tuple(map(_subject, SUBJECTS)),
    stopping_rule=StoppingRule(
        big="big",
        small=("small-1",),
        floor=0.1,
        ceiling=0.9,
        alpha=0.05,
        gap=10,
    ),
)


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def texts() -> SubjectTexts:
    """The committed Subject-facing texts."""

    return load_subject_texts()


@pytest.fixture(scope="module")
def built(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A batch of one cell's two filled tasks, built and not rendered."""

    out = tmp_path_factory.mktemp("built") / "batch"
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 2), out)

    return out


@pytest.fixture(scope="module")
def rendered(
    benchmark: Benchmark, built: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The built batch, rendered."""

    out = Path(
        shutil.copytree(built, tmp_path_factory.mktemp("rendered") / "batch")
    )
    render_batch(
        benchmark,
        out,
        None,
        StubRenderer(benchmark.config.broker),
        RecordingClient(FakeClient(echo), out.parent / "render-store"),
    )

    return out


@pytest.fixture
def batch(rendered: Path, tmp_path: Path) -> Path:
    """A copy of the rendered batch, for the test to evaluate."""

    return Path(shutil.copytree(rendered, tmp_path / "batch"))


def _evaluate(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    store: Path,
    fake: FakeClient,
    config: EvaluationConfig = CONFIG,
    workers: Workers | None = None,
    *,
    places: CellsAndCount | None = None,
    subjects: Sequence[str] | None = None,
) -> EvaluationSummary:
    """Evaluate the batch on the test's Subjects into the run, via the fake."""

    return evaluate_batch(
        benchmark,
        config,
        texts,
        batch,
        run,
        RecordingClient(fake, store),
        workers,
        places=places,
        subjects=subjects,
    )


def _task_seed(batch: Path, task: str) -> int:
    """The task seed the saved task's metadata holds, read from its file."""

    document = json.loads((batch / "tasks" / task / "task.json").read_text())
    seed: int = document["metadata"]["task_seed"]

    return seed


def _messages(
    texts: SubjectTexts, batch: Path, benchmark: Benchmark, place: TaskPlace
) -> list[str]:
    """The user message of each condition for the task, in condition order."""

    key = read_evaluation_key(benchmark, batch, place)
    question = read_question(batch, place)
    graph = read_graph_twin(batch, place)
    dialogue = read_dialogue_twin(batch, place)

    return [
        user_message(
            condition.material(texts, graph, dialogue, key.oracle_sessions),
            question.question,
            texts.answer_instruction,
        )
        for condition in Condition
    ]


def test_each_task_and_subject_has_an_answer_file_of_five_records(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    summary = _evaluate(
        benchmark, texts, batch, run, tmp_path / "store", FakeClient(echo)
    )

    # In batch order, and within a task in the config's order.
    units = [
        Unit(place, subject)
        for place in SIMPLEST_PLACES
        for subject in SUBJECTS
    ]
    assert summary == EvaluationSummary(
        answered=tuple(units), skipped=(), unfilled=(), render_failed=()
    )
    assert sorted(files(run)) == [
        f"answers/{task}/{subject}.jsonl"
        for task in SIMPLEST_TASKS
        for subject in sorted(SUBJECTS)
    ] + ["run.json"]
    for task in SIMPLEST_TASKS:
        for subject in SUBJECTS:
            records = read_answer_file(run / f"answers/{task}/{subject}.jsonl")
            assert [record.condition for record in records] == list(Condition)
            assert {record.response.model for record in records} == {
                "fake/echo-model"
            }
            assert all(record.constrained for record in records)


def test_run_json_holds_the_batch_seed_cells_and_tasks_per_cell(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    _evaluate(
        benchmark, texts, batch, run, tmp_path / "store", FakeClient(echo)
    )

    written = json.loads((run / "run.json").read_text())
    assert written["batch_seed"] == BATCH_SEED
    assert written["tasks_per_cell"] == 2
    assert (
        written["cells"]
        == json.loads((batch / "batch.json").read_text())["cells"]
    )


def test_each_unit_sends_its_five_requests_in_order_on_its_own_cassette(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    store = tmp_path / "store"
    fake = FakeClient(echo)

    _evaluate(benchmark, texts, batch, tmp_path / "run", store, fake)

    expected_calls: list[tuple[str, str]] = []
    cassettes: set[Path] = set()
    for task, place in zip(SIMPLEST_TASKS, SIMPLEST_PLACES, strict=True):
        messages = _messages(texts, batch, benchmark, place)
        for subject in SUBJECTS:
            label = f"{_task_seed(batch, task)}/evaluate/{subject}"
            path = cassette_file(store, label)
            cassettes.add(path)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            assert [
                line["request"]["messages"][0]["content"] for line in lines
            ] == messages
            assert {line["request"]["model"] for line in lines} == {
                f"maker/{subject}"
            }
            expected_calls.extend(
                (f"maker/{subject}", message) for message in messages
            )
    assert set(store.iterdir()) == cassettes
    assert [
        (call.model, call.messages[0].content) for call in fake.calls
    ] == expected_calls


def _null_closed_book(texts: SubjectTexts) -> FakeClient:
    """A fake answering closed book with no value, every other one echo's."""

    def respond(request: LlmRequest) -> LlmResponse:
        """No value where the message holds no history, else echo's text."""

        content = request.messages[0].content
        if texts.format_note in content or texts.intro in content:
            return echo(request)
        return answered(
            '{"answer": null, "sessions": ["S-01", "S-02", "S-03", "S-04"]}'
        )

    return FakeClient(respond)


def test_each_record_is_scored_against_its_tasks_key(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    _evaluate(
        benchmark,
        texts,
        batch,
        run,
        tmp_path / "store",
        _null_closed_book(texts),
    )

    # Both tasks are answerable, so no value is a false rejection; the
    # first's evidence is S-02, among those cited, the second's S-08.
    cited = frozenset({1, 2, 3, 4})
    closed_book = {
        SIMPLEST_TASKS[0]: Score(
            AnswerClass.FALSE_REJECTION,
            cited=cited,
            support=1,
            precision=Fraction(1, 4),
        ),
        SIMPLEST_TASKS[1]: Score(
            AnswerClass.FALSE_REJECTION,
            cited=cited,
            support=0,
            precision=Fraction(0),
        ),
    }
    for task in SIMPLEST_TASKS:
        for subject in SUBJECTS:
            records = read_answer_file(run / f"answers/{task}/{subject}.jsonl")
            assert [record.score for record in records] == [
                closed_book[task],
                *[Score(AnswerClass.INVALID, InvalidReason.NOT_JSON)] * 4,
            ]


def test_a_recorded_rerun_into_a_fresh_run_makes_no_call_and_the_same_bytes(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    store = tmp_path / "store"
    _evaluate(
        benchmark, texts, batch, tmp_path / "first", store, FakeClient(echo)
    )

    _evaluate(
        benchmark, texts, batch, tmp_path / "second", store, FakeClient(no_call)
    )

    assert files(tmp_path / "second") == files(tmp_path / "first")


@pytest.mark.parametrize("inside", [".", "evaluation", "tasks/run"])
def test_a_run_directory_inside_the_batch_is_refused(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    tmp_path: Path,
    inside: str,
) -> None:
    fake = FakeClient(echo)
    before = files(batch)

    with pytest.raises(BatchRefusedError, match="inside the batch"):
        _evaluate(benchmark, texts, batch, batch / inside, tmp_path / "s", fake)

    assert fake.calls == []
    assert files(batch) == before


def _failing_from(count: int) -> Responder:
    """Echo for the first requests, then a client error for every later one."""

    calls = 0

    def respond(request: LlmRequest) -> LlmResponse | Exception:
        """Echo's response until the count is reached, then an error."""

        nonlocal calls
        calls += 1
        if calls > count:
            return LlmClientError(503, "upstream overloaded")
        return echo(request)

    return respond


def test_a_rerun_after_a_failure_calls_only_for_the_units_without_a_file(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    # The first task's two units answer; the second task's first one fails
    # at its first request.
    with pytest.raises(TaskFailedError):
        _evaluate(
            benchmark, texts, batch, run, store, FakeClient(_failing_from(10))
        )
    fake = FakeClient(echo)

    summary = _evaluate(benchmark, texts, batch, run, store, fake)

    assert summary == EvaluationSummary(
        answered=(
            Unit(SIMPLEST_PLACES[1], "small-1"),
            Unit(SIMPLEST_PLACES[1], "big"),
        ),
        skipped=(
            Unit(SIMPLEST_PLACES[0], "small-1"),
            Unit(SIMPLEST_PLACES[0], "big"),
        ),
        unfilled=(),
        render_failed=(),
    )
    messages = _messages(texts, batch, benchmark, SIMPLEST_PLACES[1])
    assert [(call.model, call.messages[0].content) for call in fake.calls] == [
        (f"maker/{subject}", message)
        for subject in SUBJECTS
        for message in messages
    ]
    assert sorted(files(run / "answers")) == [
        f"{task}/{subject}.jsonl"
        for task in SIMPLEST_TASKS
        for subject in sorted(SUBJECTS)
    ]


def _times(directory: Path) -> dict[str, int]:
    """Every file under the directory by its relative path, with its mtime."""

    return {
        str(path.relative_to(directory)): path.stat().st_mtime_ns
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_a_second_full_run_makes_no_call_and_changes_no_file(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    before, times = files(run), _times(run)
    fake = FakeClient(no_call)

    summary = _evaluate(benchmark, texts, batch, run, store, fake)

    assert summary == EvaluationSummary(
        answered=(),
        skipped=tuple(
            Unit(place, subject)
            for place in SIMPLEST_PLACES
            for subject in SUBJECTS
        ),
        unfilled=(),
        render_failed=(),
    )
    assert fake.calls == []
    assert files(run) == before
    assert _times(run) == times


def test_a_deleted_answer_file_is_rewritten_the_same_with_no_call(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    before = files(run)
    (run / f"answers/{SIMPLEST_TASKS[1]}/big.jsonl").unlink()
    fake = FakeClient(no_call)

    summary = _evaluate(benchmark, texts, batch, run, store, fake)

    assert summary.answered == (Unit(SIMPLEST_PLACES[1], "big"),)
    assert fake.calls == []
    assert files(run) == before


def test_what_a_stopped_run_left_under_temporary_names_is_removed(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    before = files(run)
    (run / "run.json.tmp").write_text("{")
    (run / f"answers/{SIMPLEST_TASKS[0]}/big.jsonl.tmp").write_text("{")
    # Not a name the run writes, so it stays.
    (run / "notes.tmp").write_text("mine")

    _evaluate(benchmark, texts, batch, run, store, FakeClient(no_call))

    assert files(run) == {**before, "notes.tmp": b"mine"}


# REFUSED is a cell the rendered batch doesn't hold.
@pytest.mark.parametrize(
    ("answered", "differs"),
    [
        (BatchParameters(8, (SIMPLEST,), 2), "its seed is 8, not 7"),
        (
            BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
            f"its cells are {SIMPLEST_NAME},"
            f" {REFUSED_NAME}, not {SIMPLEST_NAME}",
        ),
        (
            BatchParameters(BATCH_SEED, (SIMPLEST,), 3),
            "its tasks per cell are 3, not 2",
        ),
        (
            BatchParameters(9, (REFUSED,), 1),
            f"its seed is 9, not 7; its cells are {REFUSED_NAME},"
            f" not {SIMPLEST_NAME}; its tasks per cell are 1, not 2",
        ),
    ],
    ids=["seed", "cells", "tasks", "all"],
)
def test_a_run_of_another_batch_is_refused_saying_what_differs(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    tmp_path: Path,
    answered: BatchParameters,
    differs: str,
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    (run / f"answers/{SIMPLEST_TASKS[1]}/big.jsonl").unlink()
    (run / "run.json").write_text(json.dumps(written_form(answered)))
    (run / "run.json.tmp").write_text("{")
    before = files(run)
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake)

    assert str(refused.value) == f"{run}: answers another batch: {differs}"
    assert fake.calls == []
    assert files(run) == before


def test_a_run_json_that_is_no_batch_is_refused_naming_it(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text("{")
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError, match=rf"^{run / 'run.json'}: "):
        _evaluate(benchmark, texts, batch, run, tmp_path / "store", fake)

    assert fake.calls == []
    assert files(run) == {"run.json": b"{"}


def test_a_batch_whose_build_stopped_part_way_is_refused(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    (batch / "batch.json").rename(batch / "batch.partial.json")
    run, store = tmp_path / "run", tmp_path / "store"
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake)

    assert str(refused.value) == (
        f"{batch}: holds a batch whose build is not complete;"
        " resume the build first"
    )
    assert fake.calls == []
    assert not run.exists()
    assert not store.exists()


def test_a_built_but_unrendered_batch_is_refused_naming_its_tasks(
    benchmark: Benchmark, texts: SubjectTexts, built: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, built, run, store, fake)

    assert str(refused.value) == (
        f"{built}: holds filled tasks without a render marker:"
        f" task {SIMPLEST_NAME} index 0,"
        f" task {SIMPLEST_NAME} index 1;"
        " render the batch first"
    )
    assert fake.calls == []
    assert not run.exists()
    assert not store.exists()


def test_one_unrendered_task_refuses_the_run_before_any_call(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    (batch / "tasks" / SIMPLEST_TASKS[1] / ".render.done").unlink()
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake)

    assert str(refused.value) == (
        f"{batch}: holds filled tasks without a render marker:"
        f" task {SIMPLEST_NAME} index 1;"
        " render the batch first"
    )
    # Not even the rendered first task was answered.
    assert fake.calls == []
    assert not run.exists()
    assert not store.exists()


@pytest.fixture(scope="module")
def mixed(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A filled cell and an unfilled one, its second filled task failed."""

    out = tmp_path_factory.mktemp("mixed") / "batch"
    write_mixed_batch(benchmark, out, BATCH_SEED)
    failing = metadata(out, SIMPLEST_PLACES[1]).ended_on_scenario_seed
    assert failing is not None
    render_batch(
        benchmark,
        out,
        None,
        FailingStubRenderer(benchmark.config.broker, frozenset({failing})),
        RecordingClient(FakeClient(echo), out.parent / "render-store"),
    )

    return out


def test_unfilled_and_render_failed_tasks_are_left_out_and_named(
    benchmark: Benchmark, texts: SubjectTexts, mixed: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    fake = FakeClient(echo)

    summary = _evaluate(benchmark, texts, mixed, run, tmp_path / "s", fake)

    assert summary == EvaluationSummary(
        answered=(
            Unit(SIMPLEST_PLACES[0], "small-1"),
            Unit(SIMPLEST_PLACES[0], "big"),
        ),
        skipped=(),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
        render_failed=(SIMPLEST_PLACES[1],),
    )
    assert sorted(files(run)) == [
        f"answers/{SIMPLEST_NAME}/0/big.jsonl",
        f"answers/{SIMPLEST_NAME}/0/small-1.jsonl",
        "run.json",
    ]
    assert len(fake.calls) == 10


def test_a_count_answers_the_first_tasks_and_a_rerun_without_it_the_rest(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = CellsAndCount(cells=None, tasks_per_cell=1)

    chosen = _evaluate(
        benchmark, texts, batch, run, store, FakeClient(echo), places=first
    )
    rest = _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))

    assert chosen.answered == (
        Unit(SIMPLEST_PLACES[0], "small-1"),
        Unit(SIMPLEST_PLACES[0], "big"),
    )
    assert rest.answered == (
        Unit(SIMPLEST_PLACES[1], "small-1"),
        Unit(SIMPLEST_PLACES[1], "big"),
    )
    assert rest.skipped == chosen.answered


def test_a_task_not_chosen_needs_no_render(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    (batch / "tasks" / SIMPLEST_TASKS[1] / ".render.done").unlink()
    first = CellsAndCount(cells=None, tasks_per_cell=1)

    summary = _evaluate(
        benchmark,
        texts,
        batch,
        tmp_path / "run",
        tmp_path / "store",
        FakeClient(echo),
        places=first,
    )

    assert {unit.place for unit in summary.answered} == {SIMPLEST_PLACES[0]}


def test_places_not_of_the_batch_are_refused_naming_each(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    fake = FakeClient(echo)
    beyond = CellsAndCount(cells=(REFUSED, SIMPLEST), tasks_per_cell=3)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake, places=beyond)

    assert str(refused.value) == (
        f"{batch}: can't evaluate"
        f" task {REFUSED_NAME} index 0, which is not of the batch;"
        f" task {REFUSED_NAME} index 1, which is not of the batch;"
        f" task {REFUSED_NAME} index 2, which is not of the batch;"
        f" task {SIMPLEST_NAME} index 2, which is not of the batch"
    )
    assert fake.calls == []
    assert not run.exists()


def test_the_subjects_named_answer_alone_in_the_configs_order(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    fake = FakeClient(echo)

    summary = _evaluate(
        benchmark,
        texts,
        batch,
        run,
        tmp_path / "store",
        fake,
        subjects=["big"],
    )

    assert summary.answered == (
        Unit(SIMPLEST_PLACES[0], "big"),
        Unit(SIMPLEST_PLACES[1], "big"),
    )
    assert sorted(files(run)) == [
        f"answers/{task}/big.jsonl" for task in SIMPLEST_TASKS
    ] + ["run.json"]
    assert {request.model for request in fake.calls} == {"maker/big"}


def test_a_subject_the_config_does_not_list_is_refused_naming_the_listed(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    with pytest.raises(UnknownSubjectError) as refused:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(no_call),
            subjects=["big", "medium"],
        )

    assert str(refused.value) == (
        "no Subject 'medium'; the evaluation config lists small-1, big"
    )
    assert not run.exists()


# Below each task's full graph context and the second task's graph oracle
# one, above every other request.
SMALL_LIMIT = 4_000
BIG_CAPPED = replace(
    CONFIG,
    subjects=(
        CONFIG.subjects[0],
        replace(CONFIG.subjects[1], request_bytes=SMALL_LIMIT),
    ),
)


def test_requests_over_a_subjects_limit_are_refused_naming_each(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake, BIG_CAPPED)

    assert str(refused.value) == (
        f"{batch}: holds requests over their Subject's byte limit:"
        f" task {SIMPLEST_NAME} index 0 subject big graph_full"
        " is 15,329 bytes, over 4,000;"
        f" task {SIMPLEST_NAME} index 1 subject big graph_oracle"
        " is 4,213 bytes, over 4,000;"
        f" task {SIMPLEST_NAME} index 1 subject big graph_full"
        " is 17,944 bytes, over 4,000"
    )
    assert fake.calls == []
    assert not run.exists()
    assert not store.exists()


def test_a_resumed_run_refused_for_size_changes_no_file(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    (run / f"answers/{SIMPLEST_TASKS[1]}/big.jsonl").unlink()
    (run / f"answers/{SIMPLEST_TASKS[1]}/big.jsonl.tmp").write_text("{")
    before = files(run)
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake, BIG_CAPPED)

    # Only the pending unit is named; the first task's are answered.
    assert str(refused.value) == (
        f"{batch}: holds requests over their Subject's byte limit:"
        f" task {SIMPLEST_NAME} index 1 subject big graph_oracle"
        " is 4,213 bytes, over 4,000;"
        f" task {SIMPLEST_NAME} index 1 subject big graph_full"
        " is 17,944 bytes, over 4,000"
    )
    assert fake.calls == []
    assert files(run) == before


def test_a_unit_already_answered_is_not_measured(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    (run / f"answers/{SIMPLEST_TASKS[1]}/small-1.jsonl").unlink()

    summary = _evaluate(
        benchmark, texts, batch, run, store, FakeClient(no_call), BIG_CAPPED
    )

    assert summary.answered == (Unit(SIMPLEST_PLACES[1], "small-1"),)


# How long a unit waits on the others before its test fails.
GATE_TIMEOUT = 10
# The batch's units, in batch order and the config's within a task, and
# each one's answer file below the run's answers.
UNITS = tuple(
    Unit(place, subject) for place in SIMPLEST_PLACES for subject in SUBJECTS
)
UNIT_FILES = tuple(
    f"{task}/{subject}.jsonl" for task in SIMPLEST_TASKS for subject in SUBJECTS
)


@pytest.fixture
def four_threads() -> Iterator[Workers]:
    """A pool of four threads, each a slot: one for each of the units."""

    with ThreadPoolExecutor(4) as pool:
        yield Workers(pool, 4)


def _unit_and_condition_by_request(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path
) -> dict[tuple[str, str], tuple[Unit, Condition]]:
    """Each request's unit and condition, by its model and its message."""

    # No two of the batch's messages are the same, so a request is told
    # apart by its model and its message alone.
    return {
        (f"maker/{subject}", message): (Unit(place, subject), condition)
        for place in SIMPLEST_PLACES
        for subject in SUBJECTS
        for condition, message in zip(
            Condition,
            _messages(texts, batch, benchmark, place),
            strict=True,
        )
    }


def _answer_files(run: Path) -> list[str]:
    """Each file under the run's answers, by its path below them."""

    return sorted(files(run / "answers"))


def _all_running_first(
    by_request: dict[tuple[str, str], tuple[Unit, Condition]],
    respond: Responder,
) -> Responder:
    """The responder, once every unit has made its first request.

    So every unit is running at once; one thread at a time would break it on
    its timeout.
    """

    all_running = threading.Barrier(len(UNITS), timeout=GATE_TIMEOUT)

    def waiting(request: LlmRequest) -> LlmResponse | Exception:
        """The responder's outcome, after the others at a unit's first."""

        _, condition = by_request[request.model, request.messages[0].content]
        if condition is Condition.CLOSED_BOOK:
            all_running.wait()
        return respond(request)

    return waiting


def test_four_threads_write_the_same_run_and_store_as_one(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    tmp_path: Path,
    four_threads: Workers,
) -> None:
    _evaluate(
        benchmark,
        texts,
        batch,
        tmp_path / "one-run",
        tmp_path / "one-store",
        FakeClient(echo),
    )
    by_request = _unit_and_condition_by_request(benchmark, texts, batch)

    summary = _evaluate(
        benchmark,
        texts,
        batch,
        tmp_path / "four-run",
        tmp_path / "four-store",
        FakeClient(_all_running_first(by_request, echo)),
        workers=four_threads,
    )

    assert summary.answered == UNITS
    assert files(tmp_path / "four-run") == files(tmp_path / "one-run")
    # Each cassette's lines in the same order, as each unit has its own.
    assert files(tmp_path / "four-store") == files(tmp_path / "one-store")


def test_a_unit_whose_call_fails_stops_the_run_naming_it_and_its_cassette(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    by_request = _unit_and_condition_by_request(benchmark, texts, batch)
    failing = UNITS[1]

    def failing_the_second(request: LlmRequest) -> LlmResponse | Exception:
        """A client error for the second unit's requests, else echo's."""

        unit, _ = by_request[request.model, request.messages[0].content]
        if unit == failing:
            return LlmClientError(503, "upstream overloaded")
        return echo(request)

    with pytest.raises(TaskFailedError) as raised:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(failing_the_second),
        )

    label = f"{_task_seed(batch, SIMPLEST_TASKS[0])}/evaluate/big"
    assert str(raised.value) == (
        f"task {SIMPLEST_NAME} index 0 subject big: LlmClientError:"
        f" LLM call failed with status 503 on cassette {label!r}:"
        " upstream overloaded"
    )
    # The first unit keeps its file; the third and fourth never started.
    assert _answer_files(run) == [UNIT_FILES[0]]


def test_the_error_raised_is_the_first_failure_in_order_on_threads(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    tmp_path: Path,
    four_threads: Workers,
) -> None:
    run = tmp_path / "run"
    by_request = _unit_and_condition_by_request(benchmark, texts, batch)
    second, fourth = UNITS[1], UNITS[3]
    fourth_failed = threading.Event()

    def failing_the_fourth_then_the_second(
        request: LlmRequest,
    ) -> LlmResponse | Exception:
        """Echo's response, but the fourth unit fails, then the second."""

        unit, _ = by_request[request.model, request.messages[0].content]
        if unit == fourth:
            fourth_failed.set()
            return LlmClientError(503, "fourth broke")
        if unit == second:
            assert fourth_failed.wait(GATE_TIMEOUT)
            return LlmClientError(503, "second broke")
        return echo(request)

    with pytest.raises(TaskFailedError) as raised:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            # All four are running when the failures come.
            FakeClient(
                _all_running_first(
                    by_request, failing_the_fourth_then_the_second
                )
            ),
            workers=four_threads,
        )

    assert raised.value.item == second
    assert str(raised.value).endswith(": second broke")
    # Running beside the failures, so finished and written.
    assert _answer_files(run) == sorted([UNIT_FILES[0], UNIT_FILES[2]])


@pytest.mark.parametrize(
    ("threads", "written"),
    [(False, (0, 1)), (True, (0, 1, 3))],
    ids=["one thread", "four threads"],
)
def test_an_interrupt_leaves_no_partial_file_and_the_rerun_resumes(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    tmp_path: Path,
    four_threads: Workers,
    threads: bool,
    written: tuple[int, ...],
) -> None:
    _evaluate(
        benchmark,
        texts,
        batch,
        tmp_path / "whole",
        tmp_path / "whole-store",
        FakeClient(echo),
    )
    run, store = tmp_path / "run", tmp_path / "store"
    workers = four_threads if threads else None
    by_request = _unit_and_condition_by_request(benchmark, texts, batch)
    interrupted = UNITS[2]

    def interrupting_the_third(request: LlmRequest) -> LlmResponse:
        """Echo's response, but the third unit is interrupted part-way."""

        unit, condition = by_request[request.model, request.messages[0].content]
        if unit == interrupted and condition is Condition.DIALOGUE_ORACLE:
            raise KeyboardInterrupt
        return echo(request)

    with pytest.raises(TaskInterruptedError) as raised:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            store,
            # On threads, the other three are running when the interrupt comes.
            FakeClient(
                _all_running_first(by_request, interrupting_the_third)
                if threads
                else interrupting_the_third
            ),
            workers=workers,
        )

    assert str(raised.value) == (
        f"task {SIMPLEST_NAME} index 1 subject small-1: interrupted"
    )
    # Every file there is whole: none of the third unit's, not even a
    # temporary one.
    assert _answer_files(run) == sorted(UNIT_FILES[index] for index in written)
    for path in (run / "answers").rglob("*.jsonl"):
        read_answer_file(path)

    summary = _evaluate(
        benchmark, texts, batch, run, store, FakeClient(echo), workers=workers
    )

    assert summary.answered == tuple(
        unit for index, unit in enumerate(UNITS) if index not in written
    )
    assert files(run) == files(tmp_path / "whole")


# The big Subject takes the batch path, the small one stays sync.
BIG_BATCHED = replace(
    CONFIG,
    subjects=(
        CONFIG.subjects[0],
        replace(CONFIG.subjects[1], path=CallPath.BATCH),
    ),
)
# Each condition's custom id suffix, in condition order.
CONDITION_IDS = (
    "closed_book",
    "graph_oracle",
    "dialogue_oracle",
    "graph_full",
    "dialogue_full",
)


def _custom_ids(
    task: str, subject: str, conditions: Sequence[str]
) -> list[str]:
    """The custom ids of the task's requests under those conditions."""

    return [f"{task}/{subject}/{condition}" for condition in conditions]


def _evaluate_batched(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    store: Path,
    fake: FakeClient,
    transport: FakeBatchTransport,
    config: EvaluationConfig = BIG_BATCHED,
    between_polls: Callable[[PendingBatch], None] | None = None,
) -> EvaluationSummary:
    """Evaluate the batch with a transport for the batch-path Subjects."""

    return evaluate_batch(
        benchmark,
        config,
        texts,
        batch,
        run,
        RecordingClient(fake, store),
        transport=transport,
        between_polls=between_polls,
    )


def test_a_batch_subjects_requests_go_out_as_one_batch_and_sync_ones_answer(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    fake, transport = FakeClient(echo), FakeBatchTransport()

    summary = _evaluate_batched(
        benchmark, texts, batch, run, tmp_path / "store", fake, transport
    )

    expected_ids = [
        custom_id
        for task in SIMPLEST_TASKS
        for custom_id in _custom_ids(task, "big", CONDITION_IDS)
    ]
    [(batch_id, items)] = transport.batches.items()
    assert [custom_id for custom_id, _ in items] == expected_ids
    assert [request.messages[0].content for _, request in items] == [
        message
        for place in SIMPLEST_PLACES
        for message in _messages(texts, batch, benchmark, place)
    ]
    # The very requests the sync path sends, so a row kept is what it reads.
    sync = FakeClient(echo)
    _evaluate(
        benchmark,
        texts,
        batch,
        tmp_path / "sync-run",
        tmp_path / "sync-store",
        sync,
        subjects=["big"],
    )
    assert [request for _, request in items] == sync.calls
    assert json.loads((run / "batches/big.json").read_text()) == {
        "batch_id": batch_id,
        "custom_ids": expected_ids,
    }
    assert sorted(files(run)) == [
        f"answers/{task}/small-1.jsonl" for task in SIMPLEST_TASKS
    ] + ["batches/big.json", "run.json"]
    assert {call.model for call in fake.calls} == {"maker/small-1"}
    assert summary == EvaluationSummary(
        answered=(
            Unit(SIMPLEST_PLACES[0], "small-1"),
            Unit(SIMPLEST_PLACES[1], "small-1"),
        ),
        skipped=(),
        unfilled=(),
        render_failed=(),
        submitted=(PendingBatch("big", batch_id, tuple(expected_ids)),),
        waiting=(PendingBatch("big", batch_id, tuple(expected_ids)),),
    )


def test_only_the_requests_without_a_recording_are_submitted(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    for task in SIMPLEST_TASKS:
        (run / f"answers/{task}/big.jsonl").unlink()
    # The first task's big cassette keeps its first two recordings, the
    # second's none.
    first = cassette_file(
        store, f"{_task_seed(batch, SIMPLEST_TASKS[0])}/evaluate/big"
    )
    first.write_text("".join(first.read_text().splitlines(True)[:2]))
    cassette_file(
        store, f"{_task_seed(batch, SIMPLEST_TASKS[1])}/evaluate/big"
    ).unlink()
    transport = FakeBatchTransport()

    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    [items] = transport.batches.values()
    assert [custom_id for custom_id, _ in items] == [
        *_custom_ids(SIMPLEST_TASKS[0], "big", CONDITION_IDS[2:]),
        *_custom_ids(SIMPLEST_TASKS[1], "big", CONDITION_IDS),
    ]


def test_a_batch_subject_with_nothing_missing_is_answered_from_its_store(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    before = files(run)
    (run / f"answers/{SIMPLEST_TASKS[0]}/big.jsonl").unlink()
    transport = FakeBatchTransport()

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    assert transport.batches == {}
    assert summary.answered == (Unit(SIMPLEST_PLACES[0], "big"),)
    assert files(run) == before


def test_a_rerun_with_a_batch_pending_submits_nothing_more(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    first = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    before_run, before_store = files(run), files(store)

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    assert list(transport.batches) == ["batch-1"]
    assert summary.answered == ()
    assert summary.submitted == summary.collected == ()
    assert summary.waiting == first.submitted
    assert (files(run), files(store)) == (before_run, before_store)


def test_a_run_refused_for_size_submits_nothing(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    capped = replace(
        BIG_CAPPED,
        subjects=(
            BIG_CAPPED.subjects[0],
            replace(BIG_CAPPED.subjects[1], path=CallPath.BATCH),
        ),
    )

    with pytest.raises(BatchRefusedError):
        _evaluate_batched(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(echo),
            transport,
            capped,
        )

    assert transport.batches == {}
    assert not run.exists()


def test_a_refused_pending_file_stops_the_run_before_any_submission(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    (run / "batches").mkdir(parents=True)
    (run / "batches/big.json").write_text("{")
    transport = FakeBatchTransport()
    both_batched = replace(
        CONFIG,
        subjects=tuple(
            replace(subject, path=CallPath.BATCH) for subject in CONFIG.subjects
        ),
    )

    with pytest.raises(PendingBatchError) as refused:
        _evaluate_batched(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(no_call),
            transport,
            both_batched,
        )

    assert str(refused.value).startswith(
        f"{run / 'batches/big.json'}: not JSON:"
    )
    assert transport.batches == {}


def _finish(transport: FakeBatchTransport, batch_id: str) -> None:
    """Finish the batch with echo's rows, in the reverse of submitted order."""

    rows = rows_answering(transport.batches[batch_id], echo)
    transport.finish(batch_id, reversed(rows))


def _sync_run(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> tuple[Path, Path]:
    """The run and store every Subject's sync answers give, under echo."""

    run, store = tmp_path / "sync-run", tmp_path / "sync-store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))

    return run, store


def test_a_finished_batch_ends_in_the_files_the_sync_path_writes(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    first = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    _finish(transport, "batch-1")

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    sync_run, sync_store = _sync_run(benchmark, texts, batch, tmp_path)
    # The rows came back reversed and were kept in condition order, so even
    # the cassettes are the sync path's, byte for byte.
    assert files(run) == files(sync_run)
    assert files(store) == files(sync_store)
    assert not (run / "batches/big.json").exists()
    assert summary == EvaluationSummary(
        answered=(
            Unit(SIMPLEST_PLACES[0], "big"),
            Unit(SIMPLEST_PLACES[1], "big"),
        ),
        skipped=(
            Unit(SIMPLEST_PLACES[0], "small-1"),
            Unit(SIMPLEST_PLACES[1], "small-1"),
        ),
        unfilled=(),
        render_failed=(),
        collected=first.submitted,
    )


def test_after_collection_a_rerun_makes_no_call_and_no_submission(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    _finish(transport, "batch-1")
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )
    before_run, before_store = files(run), files(store)

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    assert list(transport.batches) == ["batch-1"]
    assert summary.answered == ()
    assert summary.submitted == summary.collected == summary.waiting == ()
    assert (files(run), files(store)) == (before_run, before_store)


def test_a_deleted_answer_file_after_collection_is_rewritten_from_the_store(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    _finish(transport, "batch-1")
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )
    before = files(run)
    (run / f"answers/{SIMPLEST_TASKS[1]}/big.jsonl").unlink()

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    assert list(transport.batches) == ["batch-1"]
    assert summary.answered == (Unit(SIMPLEST_PLACES[1], "big"),)
    assert files(run) == before


def test_a_collect_stopped_part_way_keeps_each_row_once_when_run_again(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    _finish(transport, "batch-1")
    pending = (run / "batches/big.json").read_bytes()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )
    # As if the run stopped after keeping the rows, before the pending file
    # went, and before any answer file was written.
    (run / "batches/big.json").write_bytes(pending)
    for task in SIMPLEST_TASKS:
        (run / f"answers/{task}/big.jsonl").unlink()

    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    sync_run, sync_store = _sync_run(benchmark, texts, batch, tmp_path)
    assert files(run) == files(sync_run)
    assert files(store) == files(sync_store)


def test_a_row_the_pending_file_does_not_hold_is_refused_naming_it(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    before_store = files(store)
    rows = rows_answering(transport.batches["batch-1"], echo)
    stranger = BatchRow(f"{SIMPLEST_TASKS[0]}/big/elsewhere", rows[0].outcome)
    transport.finish("batch-1", (*rows, stranger))

    with pytest.raises(PendingBatchError) as refused:
        _evaluate_batched(
            benchmark, texts, batch, run, store, FakeClient(no_call), transport
        )

    assert str(refused.value) == (
        f"{run / 'batches/big.json'}: batch batch-1 returned a row the file"
        f" doesn't hold: {SIMPLEST_TASKS[0]}/big/elsewhere"
    )
    # Nothing is kept from a batch whose rows can't all be placed.
    assert files(store) == before_store
    assert (run / "batches/big.json").exists()


def test_waiting_polls_until_the_batch_finishes_then_collects(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    polls: list[PendingBatch] = []

    def between_polls(pending: PendingBatch) -> None:
        polls.append(pending)
        # Still running at the first look, finished by the second.
        if len(polls) == 2:
            _finish(transport, pending.batch_id)

    summary = _evaluate_batched(
        benchmark,
        texts,
        batch,
        run,
        store,
        FakeClient(echo),
        transport,
        between_polls=between_polls,
    )

    [submitted] = summary.submitted
    assert polls == [submitted, submitted]
    assert summary.collected == (submitted,)
    assert summary.waiting == ()
    assert summary.answered == (
        Unit(SIMPLEST_PLACES[0], "small-1"),
        Unit(SIMPLEST_PLACES[1], "small-1"),
        Unit(SIMPLEST_PLACES[0], "big"),
        Unit(SIMPLEST_PLACES[1], "big"),
    )
    sync_run, sync_store = _sync_run(benchmark, texts, batch, tmp_path)
    assert files(run) == files(sync_run)
    assert files(store) == files(sync_store)


def test_waiting_on_an_earlier_runs_batch_collects_it(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    first = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )

    summary = _evaluate_batched(
        benchmark,
        texts,
        batch,
        run,
        store,
        FakeClient(no_call),
        transport,
        between_polls=lambda pending: _finish(transport, pending.batch_id),
    )

    assert list(transport.batches) == ["batch-1"]
    assert summary.collected == first.submitted
    assert summary.waiting == ()
    assert summary.answered == (
        Unit(SIMPLEST_PLACES[0], "big"),
        Unit(SIMPLEST_PLACES[1], "big"),
    )


@pytest.mark.parametrize(
    "status", [BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED]
)
def test_a_batch_that_ended_without_rows_is_dropped_and_submitted_again(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    tmp_path: Path,
    status: BatchStatus,
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    first = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    transport.end("batch-1", status)
    before_store = files(store)
    # A sync unit still to answer is answered all the same.
    (run / f"answers/{SIMPLEST_TASKS[0]}/small-1.jsonl").unlink()

    dropped = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    after_store = files(store)
    again = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    [pending] = first.submitted
    assert dropped == EvaluationSummary(
        answered=(Unit(SIMPLEST_PLACES[0], "small-1"),),
        skipped=(Unit(SIMPLEST_PLACES[1], "small-1"),),
        unfilled=(),
        render_failed=(),
        ended=(EndedBatch(pending, status),),
    )
    # No recording is lost, and nothing goes out again until the next run.
    assert after_store == before_store
    assert again.submitted == (
        PendingBatch(
            "big",
            "batch-2",
            tuple(
                custom_id
                for task in SIMPLEST_TASKS
                for custom_id in _custom_ids(task, "big", CONDITION_IDS)
            ),
        ),
    )
    assert list(transport.batches) == ["batch-1", "batch-2"]


def test_a_batch_that_ends_while_waited_on_is_not_submitted_again(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()

    summary = _evaluate_batched(
        benchmark,
        texts,
        batch,
        run,
        store,
        FakeClient(echo),
        transport,
        between_polls=lambda pending: transport.end(
            pending.batch_id, BatchStatus.EXPIRED
        ),
    )

    [pending] = summary.submitted
    assert summary.ended == (EndedBatch(pending, BatchStatus.EXPIRED),)
    assert summary.waiting == summary.collected == ()
    assert list(transport.batches) == ["batch-1"]
    assert not (run / "batches/big.json").exists()


def test_an_error_row_keeps_the_good_rows_and_stops_the_run_naming_it(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    bad = f"{SIMPLEST_TASKS[1]}/big/graph_oracle"
    transport.finish(
        "batch-1",
        (
            BatchRow(row.custom_id, RowError(500, "upstream overloaded"))
            if row.custom_id == bad
            else row
            for row in rows_answering(transport.batches["batch-1"], echo)
        ),
    )
    # A sync unit still to answer is answered before the run stops.
    (run / f"answers/{SIMPLEST_TASKS[0]}/small-1.jsonl").unlink()

    with pytest.raises(PendingBatchError) as stopped:
        _evaluate_batched(
            benchmark, texts, batch, run, store, FakeClient(echo), transport
        )
    resubmitted = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )
    _finish(transport, "batch-2")
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    assert str(stopped.value) == (
        "subject big's batch batch-1 returned rows that failed, and nothing"
        f" is kept for them: task {SIMPLEST_NAME} index 1 subject"
        " big condition graph_oracle: status 500: upstream overloaded; its"
        " good rows are kept, and a rerun submits the failed ones again"
    )
    assert (run / f"answers/{SIMPLEST_TASKS[0]}/small-1.jsonl").exists()
    # The good rows were kept, so only the failed request goes out again.
    [pending] = resubmitted.submitted
    assert pending.custom_ids == (bad,)
    sync_run, sync_store = _sync_run(benchmark, texts, batch, tmp_path)
    assert files(run) == files(sync_run)
    # The failed row's recording was kept last, so only its place differs.
    assert {
        name: sorted(data.splitlines()) for name, data in files(store).items()
    } == {
        name: sorted(data.splitlines())
        for name, data in files(sync_store).items()
    }


def test_a_stop_for_a_failed_row_also_names_a_batch_that_ended(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    both_batched = replace(
        CONFIG,
        subjects=tuple(
            replace(subject, path=CallPath.BATCH) for subject in CONFIG.subjects
        ),
    )
    _evaluate_batched(
        benchmark,
        texts,
        batch,
        run,
        store,
        FakeClient(no_call),
        transport,
        both_batched,
    )
    transport.end("batch-1", BatchStatus.EXPIRED)
    [first, *rest] = rows_answering(transport.batches["batch-2"], echo)
    transport.finish(
        "batch-2", (BatchRow(first.custom_id, RowError(None, "bad")), *rest)
    )

    with pytest.raises(PendingBatchError) as stopped:
        _evaluate_batched(
            benchmark,
            texts,
            batch,
            run,
            store,
            FakeClient(no_call),
            transport,
            both_batched,
        )

    assert str(stopped.value) == (
        "subject big's batch batch-2 returned rows that failed, and nothing"
        f" is kept for them: task {SIMPLEST_NAME} index 0 subject"
        " big condition closed_book: bad; its good rows are kept, and a rerun"
        " submits the failed ones again; subject small-1's batch batch-1"
        " ended expired with no rows, and a rerun submits its requests again"
    )
    assert list((run / "batches").iterdir()) == []
