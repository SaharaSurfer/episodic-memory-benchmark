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
)
from mbench.build_pass import write_batch
from mbench.core.answer_schema import InvalidReason
from mbench.core.llm_client.batch_transport import (
    BatchRow,
    BatchStatus,
    RowError,
)
from mbench.core.llm_client.client import (
    Blocked,
    LlmBlockedError,
    LlmClientError,
    LlmRequest,
    LlmResponse,
)
from mbench.core.llm_client.recording import RecordingClient, cassette_file
from mbench.evaluation.batch_path import (
    BatchOutcome,
    Collected,
    SeenBatch,
    Waiting,
)
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.run import (
    EvaluationSummary,
    RunInterruptedError,
    RunStoppedError,
    UnknownSubjectError,
    evaluate_batch,
)
from mbench.evaluation.run_directory import (
    AnswerRecord,
    BlockedRecord,
    PendingBatch,
    RunFileError,
    check_run_of,
    is_answered,
    pending_name,
    read_answers,
    read_pending_batch,
    remove_answers,
    write_pending,
    write_run_file,
)
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.evaluation.subject_texts import SubjectTexts, load_subject_texts
from mbench.evaluation.units import EvaluationInputs, Unit
from mbench.pass_run import (
    BatchRefusedError,
    TaskFailedError,
    Workers,
)
from mbench.render_pass import render_batch
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, CellsAndCount, TaskPlace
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
from tests.runs import answered_units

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


def _requests(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    place: TaskPlace,
    subject: str,
) -> list[LlmRequest]:
    """The Subject's request under each condition, in condition order."""

    inputs = EvaluationInputs(
        benchmark, texts, batch, BatchParameters(BATCH_SEED, (SIMPLEST,), 2)
    )

    return list(inputs.task(place).unit(_subject(subject)).requests.values())


def _answer_records(run: Path, unit: Unit) -> list[AnswerRecord]:
    """The unit's records, which hold no block."""

    records = read_answers(run, unit)
    answers = [record for record in records if isinstance(record, AnswerRecord)]
    assert len(answers) == len(records)

    return answers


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
    assert answered_units(batch, run, SUBJECTS) == units
    # The answer files and the run's own file, nothing more.
    assert len(files(run)) == len(units) + 1
    for unit in units:
        records = _answer_records(run, unit)
        assert {record.response.model for record in records} == {
            "fake/echo-model"
        }
        assert all(record.constrained for record in records)


def test_a_run_names_the_batch_it_answers(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    _evaluate(
        benchmark, texts, batch, run, tmp_path / "store", FakeClient(echo)
    )

    check_run_of(run, BatchParameters(BATCH_SEED, (SIMPLEST,), 2))
    with pytest.raises(BatchRefusedError, match="answers another batch"):
        check_run_of(run, BatchParameters(BATCH_SEED, (SIMPLEST,), 3))


def test_each_unit_sends_its_five_requests_in_order_on_its_own_cassette(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    store = tmp_path / "store"
    fake = FakeClient(echo)

    _evaluate(benchmark, texts, batch, tmp_path / "run", store, fake)

    expected_calls: list[LlmRequest] = []
    cassettes: set[Path] = set()
    for task, place in zip(SIMPLEST_TASKS, SIMPLEST_PLACES, strict=True):
        for subject in SUBJECTS:
            requests = _requests(benchmark, texts, batch, place, subject)
            label = f"{_task_seed(batch, task)}/evaluate/{subject}"
            path = cassette_file(store, label)
            cassettes.add(path)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            assert [
                line["request"]["messages"][0]["content"] for line in lines
            ] == [request.messages[0].content for request in requests]
            assert {line["request"]["model"] for line in lines} == {
                f"maker/{subject}"
            }
            expected_calls.extend(requests)
    assert set(store.iterdir()) == cassettes
    assert fake.calls == expected_calls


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
        SIMPLEST_PLACES[0]: Score(
            AnswerClass.FALSE_REJECTION,
            cited=cited,
            support=1,
            precision=Fraction(1, 4),
        ),
        SIMPLEST_PLACES[1]: Score(
            AnswerClass.FALSE_REJECTION,
            cited=cited,
            support=0,
            precision=Fraction(0),
        ),
    }
    for place in SIMPLEST_PLACES:
        for subject in SUBJECTS:
            records = _answer_records(run, Unit(place, subject))
            assert [record.score for record in records] == [
                closed_book[place],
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


BLOCK = Blocked(400, '{"error":{"code":"data_inspection_failed"}}')
BLOCKED_UNIT = Unit(SIMPLEST_PLACES[0], "small-1")


def _blocking_graph_full(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path
) -> FakeClient:
    """Echo, but block the first unit's `graph_full` call."""

    requests = _requests(
        benchmark, texts, batch, BLOCKED_UNIT.place, BLOCKED_UNIT.subject
    )
    graph_full = requests[3]

    def respond(request: LlmRequest) -> LlmResponse | Exception:
        """The block for the chosen request; echo's response for any other."""

        if request == graph_full:
            return LlmBlockedError(BLOCK)
        return echo(request)

    return FakeClient(respond)


def test_a_blocked_reading_is_written_unscored_and_the_run_answers_the_rest(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    summary = _evaluate(
        benchmark,
        texts,
        batch,
        run,
        tmp_path / "store",
        _blocking_graph_full(benchmark, texts, batch),
    )

    assert summary.answered == tuple(
        Unit(place, subject)
        for place in SIMPLEST_PLACES
        for subject in SUBJECTS
    )
    records = read_answers(run, BLOCKED_UNIT)
    assert records[3] == BlockedRecord(Condition.GRAPH_FULL, BLOCK)
    assert [
        record.condition
        for record in records
        if isinstance(record, AnswerRecord)
    ] == [
        Condition.CLOSED_BOOK,
        Condition.GRAPH_ORACLE,
        Condition.DIALOGUE_ORACLE,
        Condition.DIALOGUE_FULL,
    ]


def test_a_blocked_reading_is_never_sent_again_and_strict_replay_keeps_it(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(
        benchmark,
        texts,
        batch,
        run,
        store,
        _blocking_graph_full(benchmark, texts, batch),
    )
    before = files(run)
    remove_answers(run, BLOCKED_UNIT)
    fake = FakeClient(no_call)

    _evaluate(benchmark, texts, batch, run, store, fake)
    evaluate_batch(
        benchmark,
        CONFIG,
        texts,
        batch,
        tmp_path / "replayed",
        RecordingClient(None, store),
    )

    assert fake.calls == []
    assert files(run) == before
    assert files(tmp_path / "replayed") == before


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

    with pytest.raises(RunStoppedError, match="inside the batch"):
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
    with pytest.raises(RunStoppedError):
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
    assert fake.calls == [
        request
        for subject in SUBJECTS
        for request in _requests(
            benchmark, texts, batch, SIMPLEST_PLACES[1], subject
        )
    ]
    assert answered_units(batch, run, SUBJECTS) == [
        Unit(place, subject)
        for place in SIMPLEST_PLACES
        for subject in SUBJECTS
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
    remove_answers(run, Unit(SIMPLEST_PLACES[1], "big"))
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
    # Each file the run wrote, under its temporary name too.
    for name in before:
        (run / f"{name}.tmp").write_text("{")

    _evaluate(benchmark, texts, batch, run, store, FakeClient(no_call))

    assert files(run) == before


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
    write_run_file(run, answered)
    # Left in place: the run is refused before it removes anything.
    [run_file] = files(run)
    (run / f"{run_file}.tmp").write_text("{")
    before = files(run)
    fake = FakeClient(echo)

    with pytest.raises(RunStoppedError) as refused:
        _evaluate(benchmark, texts, batch, run, store, fake)

    assert str(refused.value) == f"{run}: answers another batch: {differs}"
    assert fake.calls == []
    assert files(run) == before


def test_a_run_json_that_is_no_batch_stops_the_run_before_any_call(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    write_run_file(run, BatchParameters(BATCH_SEED, (SIMPLEST,), 2))
    [run_file] = files(run)
    (run / run_file).write_text("{")
    fake = FakeClient(echo)

    with pytest.raises(RunStoppedError) as stopped:
        _evaluate(benchmark, texts, batch, run, tmp_path / "store", fake)

    assert isinstance(stopped.value.__cause__, RunFileError)

    assert fake.calls == []
    assert files(run) == {run_file: b"{"}


def test_a_batch_whose_build_stopped_part_way_is_refused(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    (batch / "batch.json").rename(batch / "batch.partial.json")
    run, store = tmp_path / "run", tmp_path / "store"
    fake = FakeClient(echo)

    with pytest.raises(RunStoppedError) as refused:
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

    with pytest.raises(RunStoppedError) as refused:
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

    with pytest.raises(RunStoppedError) as refused:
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
    assert answered_units(mixed, run, SUBJECTS) == [
        Unit(SIMPLEST_PLACES[0], "small-1"),
        Unit(SIMPLEST_PLACES[0], "big"),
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

    with pytest.raises(RunStoppedError) as refused:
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
    assert answered_units(batch, run, SUBJECTS) == [
        Unit(place, "big") for place in SIMPLEST_PLACES
    ]
    # Their files and the run's own, nothing more.
    assert len(files(run)) == len(SIMPLEST_PLACES) + 1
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

    with pytest.raises(RunStoppedError) as refused:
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
    # The second task's big unit pending, its file left as a stopped write
    # leaves it: under its temporary name alone.
    answered = set(files(run))
    remove_answers(run, Unit(SIMPLEST_PLACES[1], "big"))
    [answer_file] = answered - set(files(run))
    (run / f"{answer_file}.tmp").write_text("{")
    before = files(run)
    fake = FakeClient(echo)

    with pytest.raises(RunStoppedError) as refused:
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
    remove_answers(run, Unit(SIMPLEST_PLACES[1], "small-1"))

    summary = _evaluate(
        benchmark, texts, batch, run, store, FakeClient(no_call), BIG_CAPPED
    )

    assert summary.answered == (Unit(SIMPLEST_PLACES[1], "small-1"),)


# How long a unit waits on the others before its test fails.
GATE_TIMEOUT = 10
# The batch's units, in batch order and the config's within a task.
UNITS = tuple(
    Unit(place, subject) for place in SIMPLEST_PLACES for subject in SUBJECTS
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
        (request.model, request.messages[0].content): (
            Unit(place, subject),
            condition,
        )
        for place in SIMPLEST_PLACES
        for subject in SUBJECTS
        for condition, request in zip(
            Condition,
            _requests(benchmark, texts, batch, place, subject),
            strict=True,
        )
    }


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

    with pytest.raises(RunStoppedError) as raised:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(failing_the_second),
        )

    label = f"{_task_seed(batch, SIMPLEST_TASKS[0])}/evaluate/big"
    assert str(raised.value.__cause__) == (
        f"task {SIMPLEST_NAME} index 0 subject big: LlmClientError:"
        f" LLM call failed with status 503 on cassette {label!r}:"
        " upstream overloaded"
    )
    # The first unit keeps its file; the third and fourth never started.
    assert answered_units(batch, run, SUBJECTS) == [UNITS[0]]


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

    with pytest.raises(RunStoppedError) as raised:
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

    cause = raised.value.__cause__
    assert isinstance(cause, TaskFailedError)
    assert cause.item == second
    assert str(cause).endswith(": second broke")
    # Running beside the failures, so finished and written.
    assert answered_units(batch, run, SUBJECTS) == [UNITS[0], UNITS[2]]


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

    with pytest.raises(RunInterruptedError) as raised:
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
        f"task {SIMPLEST_NAME} index 1 subject small-1: interrupted; the units"
        f" answered stay in {run}, and a rerun answers the rest"
    )
    # Every file there is whole: none of the third unit's, not even a
    # temporary one.
    assert answered_units(batch, run, SUBJECTS) == [
        UNITS[index] for index in written
    ]
    # Their files and the run's own, nothing more.
    assert len(files(run)) == len(written) + 1
    for index in written:
        read_answers(run, UNITS[index])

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
    *,
    places: CellsAndCount | None = None,
) -> EvaluationSummary:
    """Evaluate the batch with a transport for the batch-path Subjects."""

    return evaluate_batch(
        benchmark,
        config,
        texts,
        batch,
        run,
        RecordingClient(fake, store),
        places=places,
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
    assert [request for _, request in items] == [
        request
        for place in SIMPLEST_PLACES
        for request in _requests(benchmark, texts, batch, place, "big")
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
    assert read_pending_batch(run, "big") == PendingBatch(
        "big", batch_id, tuple(expected_ids)
    )
    assert answered_units(batch, run, SUBJECTS) == [
        Unit(place, "small-1") for place in SIMPLEST_PLACES
    ]
    # Their files, the pending batch's and the run's own, nothing more.
    assert len(files(run)) == len(SIMPLEST_PLACES) + 2
    assert {call.model for call in fake.calls} == {"maker/small-1"}
    assert summary == EvaluationSummary(
        answered=(
            Unit(SIMPLEST_PLACES[0], "small-1"),
            Unit(SIMPLEST_PLACES[1], "small-1"),
        ),
        skipped=(),
        unfilled=(),
        render_failed=(),
        batches=BatchOutcome(
            (
                SeenBatch(
                    PendingBatch("big", batch_id, tuple(expected_ids)),
                    True,
                    Waiting(),
                ),
            )
        ),
    )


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

    with pytest.raises(RunStoppedError):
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
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    _finish(transport, "batch-1")

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    sync_run, sync_store = _sync_run(benchmark, texts, batch, tmp_path)
    # The rows came back reversed and were kept in condition order, so even
    # the cassettes are the sync path's, byte for byte; the run keeps the
    # ended batch's billed cost besides.
    held = files(run)
    assert held.pop("batches/ended/big/batch-1.json")
    assert held == files(sync_run)
    assert files(store) == files(sync_store)
    assert read_pending_batch(run, "big") is None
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
        batches=BatchOutcome(
            (
                SeenBatch(
                    PendingBatch(
                        "big",
                        "batch-1",
                        tuple(
                            custom_id
                            for task in SIMPLEST_TASKS
                            for custom_id in _custom_ids(
                                task, "big", CONDITION_IDS
                            )
                        ),
                    ),
                    False,
                    Collected(),
                ),
            )
        ),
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
    assert summary.batches == BatchOutcome()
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
    remove_answers(run, Unit(SIMPLEST_PLACES[1], "big"))

    summary = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )

    assert list(transport.batches) == ["batch-1"]
    assert summary.answered == (Unit(SIMPLEST_PLACES[1], "big"),)
    assert files(run) == before


def test_an_error_row_stops_the_run_after_the_sync_units_naming_it(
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
    remove_answers(run, Unit(SIMPLEST_PLACES[0], "small-1"))

    with pytest.raises(RunStoppedError) as stopped:
        _evaluate_batched(
            benchmark, texts, batch, run, store, FakeClient(echo), transport
        )

    assert str(stopped.value) == (
        "subject big's batch batch-1 returned rows that failed, and nothing"
        f" is kept for them: task {SIMPLEST_NAME} index 1 subject"
        " big condition graph_oracle: status 500: upstream overloaded; its"
        " good rows are kept, and a rerun submits the failed ones again"
    )
    assert is_answered(run, Unit(SIMPLEST_PLACES[0], "small-1"))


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

    with pytest.raises(RunStoppedError) as stopped:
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
    assert read_pending_batch(run, "big") is None
    assert read_pending_batch(run, "small-1") is None


def test_strict_replay_answers_a_batch_subject_from_the_store_alone(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    for place in SIMPLEST_PLACES:
        remove_answers(run, Unit(place, "big"))
    # A batch pending, which a calling run would ask the transport about.
    pending = PendingBatch("big", "batch-9", ())
    write_pending(run, pending)
    transport = FakeBatchTransport()

    summary = evaluate_batch(
        benchmark,
        BIG_BATCHED,
        texts,
        batch,
        run,
        RecordingClient(None, store),
        transport=transport,
        between_polls=lambda pending: None,
    )

    assert summary.answered == (
        Unit(SIMPLEST_PLACES[0], "big"),
        Unit(SIMPLEST_PLACES[1], "big"),
    )
    assert summary.batches == BatchOutcome()
    # Never asked about, as the fake refuses an id it never gave.
    assert transport.batches == {}
    assert read_pending_batch(run, "big") == pending


def test_a_calling_run_with_a_batch_subject_and_no_transport_is_refused(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    with pytest.raises(ValueError) as refused:
        evaluate_batch(
            benchmark,
            BIG_BATCHED,
            texts,
            batch,
            run,
            RecordingClient(FakeClient(no_call), tmp_path / "store"),
        )

    assert str(refused.value) == (
        "a run that calls needs a batch transport for its batch-path"
        " Subjects: big"
    )
    assert not run.exists()


def test_an_earlier_runs_batch_beyond_the_places_chosen_is_collected(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    transport = FakeBatchTransport()
    _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(echo), transport
    )
    _finish(transport, "batch-1")
    first = CellsAndCount(cells=None, tasks_per_cell=1)

    summary = _evaluate_batched(
        benchmark,
        texts,
        batch,
        run,
        store,
        FakeClient(no_call),
        transport,
        places=first,
    )

    assert summary.answered == (Unit(SIMPLEST_PLACES[0], "big"),)
    assert [seen.end for seen in summary.batches.seen] == [Collected()]
    # The task not chosen was kept too, so a run that chooses it calls
    # nothing and submits nothing.
    rest = _evaluate_batched(
        benchmark, texts, batch, run, store, FakeClient(no_call), transport
    )
    assert rest.answered == (Unit(SIMPLEST_PLACES[1], "big"),)
    assert list(transport.batches) == ["batch-1"]


def test_a_run_of_chosen_places_submits_nothing_for_the_others(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    transport = FakeBatchTransport()

    _evaluate_batched(
        benchmark,
        texts,
        batch,
        tmp_path / "run",
        tmp_path / "store",
        FakeClient(echo),
        transport,
        places=CellsAndCount(cells=None, tasks_per_cell=1),
    )

    [items] = transport.batches.values()
    assert [custom_id for custom_id, _ in items] == _custom_ids(
        SIMPLEST_TASKS[0], "big", CONDITION_IDS
    )


RESUME = "the units answered stay in {run}, and a rerun answers the rest"


def test_a_failed_sync_unit_gives_the_resume_hint_and_the_batch_submitted(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    down = LlmClientError(503, "upstream overloaded")

    with pytest.raises(RunStoppedError) as stopped:
        _evaluate_batched(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(lambda request: down),
            FakeBatchTransport(),
        )

    # Submitted before the sync units, so paid for when the first fails.
    assert stopped.value.pending == (
        PendingBatch(
            "big",
            "batch-1",
            tuple(
                custom_id
                for task in SIMPLEST_TASKS
                for custom_id in _custom_ids(task, "big", CONDITION_IDS)
            ),
        ),
    )
    label = f"{_task_seed(batch, SIMPLEST_TASKS[0])}/evaluate/small-1"
    assert str(stopped.value) == (
        f"task {SIMPLEST_NAME} index 0 subject small-1: LlmClientError:"
        f" LLM call failed with status 503 on cassette {label!r}: upstream"
        f" overloaded; {RESUME.format(run=run)}; batches pending: subject"
        " big's batch-1; once they finish, a rerun collects them"
    )


def _earlier_runs_batch(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    store: Path,
) -> PendingBatch:
    """Answer every unit, then leave the big ones to a batch saved pending."""

    _evaluate(benchmark, texts, batch, run, store, FakeClient(echo))
    for place in SIMPLEST_PLACES:
        remove_answers(run, Unit(place, "big"))
    pending = PendingBatch("big", "batch-9", ())
    write_pending(run, pending)

    return pending


def test_a_refused_run_gives_no_hint_and_names_an_earlier_runs_batch(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    pending = _earlier_runs_batch(benchmark, texts, batch, run, store)
    beyond = CellsAndCount(cells=(REFUSED,), tasks_per_cell=1)

    with pytest.raises(RunStoppedError) as stopped:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            store,
            FakeClient(no_call),
            places=beyond,
        )

    assert stopped.value.hint is None
    assert stopped.value.pending == (pending,)
    assert isinstance(stopped.value.__cause__, BatchRefusedError)
    assert str(stopped.value) == (
        f"{batch}: can't evaluate task {REFUSED_NAME} index 0, which is not of"
        " the batch; batches pending: subject big's batch-9; once they"
        " finish, a rerun collects them"
    )


def test_a_failed_batch_api_call_says_every_batch_submitted_is_saved(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _earlier_runs_batch(benchmark, texts, batch, run, store)

    # The fake never gave the earlier run's id, so asking about it fails.
    with pytest.raises(RunStoppedError) as stopped:
        _evaluate_batched(
            benchmark,
            texts,
            batch,
            run,
            store,
            FakeClient(no_call),
            FakeBatchTransport(),
        )

    assert isinstance(stopped.value.__cause__, LlmClientError)
    assert str(stopped.value) == (
        "the Batch API failed: LLM call failed with status 404: no batch"
        f" batch-9; every batch submitted is saved in {run}, and a rerun goes"
        " on from there; batches pending: subject big's batch-9; once they"
        " finish, a rerun collects them"
    )


def test_an_interrupt_while_waiting_on_a_batch_says_a_rerun_goes_on(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"

    def interrupting(pending: PendingBatch) -> None:
        """Ctrl-C, as the wait between looks takes it."""

        raise KeyboardInterrupt

    with pytest.raises(RunInterruptedError) as interrupted:
        _evaluate_batched(
            benchmark,
            texts,
            batch,
            run,
            tmp_path / "store",
            FakeClient(echo),
            FakeBatchTransport(),
            between_polls=interrupting,
        )

    assert str(interrupted.value) == (
        f"interrupted; {RESUME.format(run=run)}; batches pending: subject"
        " big's batch-1; once they finish, a rerun collects them"
    )
    # The sync Subject's units were answered before the wait.
    assert answered_units(batch, run, SUBJECTS) == [
        Unit(place, "small-1") for place in SIMPLEST_PLACES
    ]


def test_a_strict_replay_stop_names_no_pending_batch(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    _earlier_runs_batch(benchmark, texts, batch, run, tmp_path / "store")

    store = tmp_path / "empty-store"

    # A store with no recording, so the first big unit fails.
    with pytest.raises(RunStoppedError) as stopped:
        evaluate_batch(
            benchmark,
            BIG_BATCHED,
            texts,
            batch,
            run,
            RecordingClient(None, store),
        )

    label = f"{_task_seed(batch, SIMPLEST_TASKS[0])}/evaluate/big"
    assert stopped.value.pending == ()
    assert str(stopped.value) == (
        f"task {SIMPLEST_NAME} index 0 subject big: MissingRecordingError:"
        f" strict replay: cassette {label!r}"
        f" ({cassette_file(store, label).name}) holds no recording of this"
        f" request at attempt 0; {RESUME.format(run=run)}"
    )


def test_a_pending_file_that_cant_be_read_is_left_out_of_the_stop(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    pending = _earlier_runs_batch(benchmark, texts, batch, run, store)
    Path(pending_name(run, "small-1")).write_text("{")
    beyond = CellsAndCount(cells=(REFUSED,), tasks_per_cell=1)

    with pytest.raises(RunStoppedError) as stopped:
        _evaluate(
            benchmark,
            texts,
            batch,
            run,
            store,
            FakeClient(no_call),
            places=beyond,
        )

    assert stopped.value.pending == (pending,)
