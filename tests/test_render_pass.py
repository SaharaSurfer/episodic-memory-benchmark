import ast
import inspect
import json
import re
import shutil
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, TypeAliasType, get_args, get_type_hints

import pytest

from mbench import batch_directory, checked_rebuild, render_pass
from mbench.batch_directory import read_regeneration_log
from mbench.build_pass import write_batch
from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.config import BenchmarkConfig
from mbench.core.llm_client.client import LlmClient
from mbench.core.llm_client.recording import (
    MissingRecordingError,
    RecordingClient,
    cassette_file,
)
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.packs.spec import LoadedPack
from mbench.pass_run import (
    BatchRefusedError,
    PassStoppedError,
    TaskFailedError,
    Workers,
)
from mbench.render_pass import RenderSummary, cassette_label, render_batch
from mbench.rendering.checks import RenderingFailure, SoftFailure
from mbench.rendering.renderer import Rendered, RenderInput
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, CellsAndCount, TaskPlace
from mbench.task_builder import TaskBuilder
from tests.batches import (
    DATED_HOP_LURES,
    DATED_HOP_LURES_NAME,
    REFUSED,
    REFUSED_NAME,
    SESSION_LABELS,
    SIMPLEST,
    SIMPLEST_NAME,
    write_mixed_batch,
)
from tests.benchmark_config import LEVEL
from tests.core.llm_client.fake_client import (
    ECHO_MODEL,
    FakeClient,
    echo,
    failing_on,
    no_call,
)
from tests.directory import files
from tests.redone import REDONE_TASK, Redone, redo_build, render_files
from tests.renderers import (
    FailingStubRenderer,
    RetryingStubRenderer,
    StubRenderer,
    stub_request,
)

BATCH_SEED = 7
# The mixed batch's tasks: its first cell fills both, its second neither.
FILLED = (
    f"tasks/{SIMPLEST_NAME}/0",
    f"tasks/{SIMPLEST_NAME}/1",
)
UNFILLED = (
    f"tasks/{REFUSED_NAME}/0",
    f"tasks/{REFUSED_NAME}/1",
)
# The four-task batch's tasks, every one filled: one for each of four threads.
FOUR_FILLED = tuple(f"tasks/{SIMPLEST_NAME}/{index}" for index in range(4))
# Long enough for four rebuilds sharing the interpreter on a loaded machine
# to reach a gate, short enough that a broken gate fails instead of hanging.
GATE_TIMEOUT = 60


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def built(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A built batch of a filled cell and an unfilled one, two tasks each."""

    out = tmp_path_factory.mktemp("built") / "batch"
    write_mixed_batch(benchmark, out, BATCH_SEED)

    return out


@pytest.fixture
def batch(built: Path, tmp_path: Path) -> Path:
    """A copy of the built batch, for the test to render."""

    return Path(shutil.copytree(built, tmp_path / "batch"))


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """The recording store the test renders through."""

    return tmp_path / "store"


class Counting:
    """A renderer that counts its calls and keeps what it was handed."""

    def __init__(self, benchmark: Benchmark) -> None:
        """Render as the stub does, bound to the benchmark's broker."""

        self._stub = StubRenderer(benchmark.config.broker)
        self.inputs: list[RenderInput] = []

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendered:
        """The stub's rendering, the input kept first."""

        self.inputs.append(input)

        return self._stub(input, client)


def _metadata(batch: Path, task: str, name: str) -> int:
    """A seed the saved task's metadata holds, read from its file."""

    document = json.loads((batch / task / "task.json").read_text())
    seed: int = document["metadata"][name]

    return seed


def _render_with_stub(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    fake: FakeClient | None,
    workers: Workers | None = None,
) -> None:
    """Render the batch's filled tasks with the stub, through the fake.

    With no fake, the store alone answers, in strict replay.
    """

    render_batch(
        benchmark,
        batch,
        None,
        StubRenderer(benchmark.config.broker),
        RecordingClient(fake, store),
        workers,
    )


def _render_report(task: str) -> str:
    """The render report's path, under the batch, of the task's directory."""

    _, cell, index = task.split("/")

    return f"reports/{cell}/{index}.render.json"


def _render_files(batch: Path, task: str) -> list[Path]:
    """Every file a render writes for the task: report, dialogue, marker."""

    return [batch / name for name in sorted(render_files(task))]


def _label(benchmark: Benchmark, batch: Path, task: str) -> str:
    """The label of the cassette the filled task is rendered on."""

    place = TaskPlace(SIMPLEST, FILLED.index(task))
    rebuilt = checked_rebuild.checked_rebuild(benchmark, batch, place)

    return cassette_label(rebuilt.parameters)


def _cassette(
    benchmark: Benchmark, store: Path, batch: Path, task: str
) -> Path:
    """The file of the filled task's cassette in the store."""

    return cassette_file(store, _label(benchmark, batch, task))


def test_every_filled_task_is_rendered_and_no_unfilled_one(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    before = files(batch)

    _render_with_stub(benchmark, batch, store, FakeClient(echo))

    written = sorted(set(files(batch)) - set(before))
    assert written == sorted(
        [
            *(f"{task}/dialogue.jsonl" for task in FILLED),
            *(f"{task}/.render.done" for task in FILLED),
            *(_render_report(task) for task in FILLED),
        ]
    )
    # Every file the build wrote is left as it was.
    assert {name: files(batch)[name] for name in before} == before


def test_each_dialogue_line_is_a_sessions_header_and_the_stubs_text(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    broker = benchmark.config.broker

    render_batch(
        benchmark,
        batch,
        None,
        StubRenderer(broker),
        RecordingClient(FakeClient(echo), store),
    )

    for task in FILLED:
        lines = (batch / task / "dialogue.jsonl").read_text().splitlines()
        blocks = [
            json.loads(line)
            for line in (batch / task / "graph.jsonl").read_text().splitlines()
        ]
        seed = _metadata(batch, task, "ended_on_scenario_seed")
        labels = []
        for index, (line, block) in enumerate(
            zip(lines, blocks, strict=True), start=1
        ):
            said = json.loads(line)
            assert isinstance(said, str)
            header, text = said.split("\n", 1)
            dated = re.fullmatch(
                r"(S-\d\d) · \d{1,2} [A-Z][a-z]+ 20\d\d", header
            )
            assert dated is not None, header
            labels.append(dated.group(1))
            # The graph twin writes each session's label and date too.
            assert header == f"{block['id']} · {block['date']}"
            assert text == echo(stub_request(broker, seed, index)).text
        # A line per session, in the log's order.
        assert tuple(labels) == SESSION_LABELS


def test_the_render_report_says_rendered_and_names_the_models(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    _render_with_stub(benchmark, batch, store, FakeClient(echo))

    for task in FILLED:
        report = json.loads((batch / _render_report(task)).read_text())
        assert list(report) == ["render_failed", "models", "regeneration"]
        assert report == {
            "render_failed": False,
            "models": [ECHO_MODEL],
            "regeneration": [],
        }


def test_a_task_failing_after_its_report_has_neither_dialogue_nor_marker(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_text = Path.write_text

    def failing_on_the_dialogue(path: Path, data: str, **kwargs: Any) -> int:
        """Write a report as usual, and fail on the dialogue."""

        if path.name.startswith("dialogue.jsonl"):
            raise OSError("disk full")
        return write_text(path, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_on_the_dialogue)

    with pytest.raises(TaskFailedError, match="disk full"):
        _render_with_stub(benchmark, batch, store, FakeClient(echo))

    first = FILLED[0]
    assert (batch / _render_report(first)).is_file()
    assert not (batch / first / "dialogue.jsonl").exists()
    assert not (batch / first / ".render.done").exists()


def test_a_renderer_raising_stops_the_pass_naming_the_task(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    stub = StubRenderer(benchmark.config.broker)
    raising_on = _metadata(batch, FILLED[1], "ended_on_scenario_seed")

    def raising_on_the_second(
        input: RenderInput, client: LlmClient
    ) -> Rendered:
        """The stub's rendering, but for the second task, which raises."""

        if input.scenario_seed == raising_on:
            raise RuntimeError("renderer broke")
        return stub(input, client)

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            batch,
            None,
            raising_on_the_second,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        f"task {SIMPLEST_NAME} index 1: RuntimeError: renderer broke"
    )
    assert (batch / FILLED[0] / ".render.done").is_file()
    failed = FILLED[1]
    assert not (batch / _render_report(failed)).exists()
    assert not (batch / failed / "dialogue.jsonl").exists()
    assert not (batch / failed / ".render.done").exists()


def test_a_second_run_renders_no_task(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    client = RecordingClient(FakeClient(echo), store)
    render_batch(
        benchmark, batch, None, StubRenderer(benchmark.config.broker), client
    )
    counting = Counting(benchmark)

    summary = render_batch(benchmark, batch, None, counting, client)

    assert counting.inputs == []
    assert summary == RenderSummary(
        rendered=(),
        render_failed=(),
        skipped=(TaskPlace(SIMPLEST, 0), TaskPlace(SIMPLEST, 1)),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
    )


def test_each_task_records_its_calls_on_its_own_cassette(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    fake = FakeClient(echo)

    _render_with_stub(benchmark, batch, store, fake)

    assert sorted(store.iterdir()) == sorted(
        _cassette(benchmark, store, batch, task) for task in FILLED
    )
    # Two tasks of LEVEL sessions, a call each.
    assert len(fake.calls) == 2 * LEVEL


def test_the_renderer_gets_the_merged_log_the_pack_and_the_ended_on_seed(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    counting = Counting(benchmark)

    render_batch(
        benchmark,
        batch,
        None,
        counting,
        RecordingClient(FakeClient(echo), store),
    )

    assert [each.name for each in fields(RenderInput)] == [
        "merged_log",
        "pack",
        "scenario_seed",
    ]
    assert [each.scenario_seed for each in counting.inputs] == [
        _metadata(batch, task, "ended_on_scenario_seed") for task in FILLED
    ]
    for each in counting.inputs:
        assert each.pack is benchmark.pack
        assert isinstance(each.merged_log, Log)
        assert len(each.merged_log.sessions) == LEVEL


def test_a_rendering_short_of_a_session_stops_the_pass_writing_nothing(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    stub = StubRenderer(benchmark.config.broker)

    def one_short(input: RenderInput, client: LlmClient) -> Rendered:
        """The stub's rendering without its last session."""

        rendered = stub(input, client)

        return Rendered(
            rendered.sessions[:-1], rendered.retries, rendered.models
        )

    before = files(batch)

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            batch,
            None,
            one_short,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        f"task {SIMPLEST_NAME} index 0: ValueError:"
        f" {LEVEL - 1} sessions rendered for a log of {LEVEL}"
    )
    assert files(batch) == before


def _render_retrying(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    fake: FakeClient,
    places: list[TaskPlace] | None = None,
) -> None:
    """Render the batch's tasks with the retrying stub, through the fake."""

    render_batch(
        benchmark,
        batch,
        places,
        RetryingStubRenderer(benchmark.config.broker),
        RecordingClient(fake, store),
    )


def test_a_rendered_tasks_retries_are_saved_in_its_render_report(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    _render_retrying(benchmark, batch, store, FakeClient(echo))

    for index, task in enumerate(FILLED):
        report = json.loads((batch / _render_report(task)).read_text())
        assert report["regeneration"] == [
            {
                "cell": {
                    "num_sessions": LEVEL,
                    "versions": 1,
                    "mode": "latest",
                    "lures": 0,
                    "status": "answerable",
                    "hops": 0,
                },
                "index": index,
                "stage": "rendering",
                "level": "turn",
                "reason": {
                    "enumeration": "RenderingFailure",
                    "value": "malformed_turn",
                },
                "outcome": "succeeded",
                "changes_content": False,
            }
        ]


def test_a_soft_record_reads_back_from_its_render_report_as_a_soft_reason(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    soft = Retry(
        Stage.RENDERING,
        Level.TURN,
        SoftFailure.FACT_HEDGED,
        Outcome.SUCCEEDED,
        changes_content=False,
    )
    stub = StubRenderer(benchmark.config.broker)

    def soft_retrying(input: RenderInput, client: LlmClient) -> Rendered:
        """The stub's rendering, one of its turns asked for again softly."""

        return replace(stub(input, client), retries=(soft,))

    render_batch(
        benchmark,
        batch,
        [TaskPlace(SIMPLEST, 0)],
        soft_retrying,
        RecordingClient(FakeClient(echo), store),
    )

    report = json.loads((batch / _render_report(FILLED[0])).read_text())
    (written,) = report["regeneration"]
    assert written["reason"] == {
        "enumeration": "SoftFailure",
        "value": "fact_hedged",
    }
    (read,) = [
        record
        for record in read_regeneration_log(batch).records
        if record.retry.stage is Stage.RENDERING
    ]
    assert read == RegenerationRecord(TaskPlace(SIMPLEST, 0), soft)
    # A member of another enumeration sharing the value would pass the above.
    assert type(read.retry.reason) is SoftFailure


def test_the_retrying_stubs_repeat_is_a_second_attempt_on_the_cassette(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    fake = FakeClient(echo)

    _render_retrying(benchmark, batch, store, fake)

    # Two tasks of LEVEL sessions, a call each and one repeated.
    assert len(fake.calls) == 2 * (LEVEL + 1)
    for task in FILLED:
        cassette = _cassette(benchmark, store, batch, task)
        lines = [json.loads(line) for line in cassette.read_text().splitlines()]
        attempts: dict[str, list[int]] = {}
        for line in lines:
            attempts.setdefault(line["key"], []).append(line["attempt"])
        assert sorted(attempts.values()) == [[0]] * (LEVEL - 1) + [[0, 1]]


@pytest.mark.parametrize(
    "rendered",
    [
        (TaskPlace(SIMPLEST, 0), TaskPlace(SIMPLEST, 1)),
        (TaskPlace(SIMPLEST, 1),),
    ],
    ids=["both-filled", "one-given"],
)
def test_the_log_holds_each_tasks_build_records_then_its_render_records(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    rendered: tuple[TaskPlace, ...],
) -> None:
    built = read_regeneration_log(batch).records

    _render_retrying(benchmark, batch, store, FakeClient(echo), list(rendered))

    expected: list[RegenerationRecord[TaskPlace]] = []
    for place in (
        TaskPlace(SIMPLEST, 0),
        TaskPlace(SIMPLEST, 1),
        TaskPlace(REFUSED, 0),
        TaskPlace(REFUSED, 1),
    ):
        expected.extend(record for record in built if record.task == place)
        if place in rendered:
            expected.append(
                RegenerationRecord(
                    place,
                    Retry(
                        stage=Stage.RENDERING,
                        level=Level.TURN,
                        reason=RenderingFailure.MALFORMED_TURN,
                        outcome=Outcome.SUCCEEDED,
                        changes_content=False,
                    ),
                )
            )
    read = read_regeneration_log(batch).records
    assert read == tuple(expected)
    # Equal members of two enumerations sharing a value would pass the above.
    assert [type(record.retry.reason) for record in read] == [
        type(record.retry.reason) for record in expected
    ]


def test_a_missing_build_report_fails_the_logs_rebuild_after_a_render(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    # An unfilled task's, which the render never reads otherwise.
    missing = batch / "reports" / REFUSED_NAME / "0.json"
    missing.unlink()

    with pytest.raises(PassStoppedError) as raised:
        _render_retrying(benchmark, batch, store, FakeClient(echo))

    # Not a refusal: every task is rendered by then.
    assert type(raised.value) is PassStoppedError
    assert str(raised.value) == f"{missing}: No such file or directory"


def test_a_render_that_raises_leaves_the_built_log_as_it_was(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    log = batch / "reports" / "regeneration_log.jsonl"
    before = log.read_bytes()
    retrying = RetryingStubRenderer(benchmark.config.broker)
    raising_on = _metadata(batch, FILLED[1], "ended_on_scenario_seed")

    def raising_on_the_second(
        input: RenderInput, client: LlmClient
    ) -> Rendered:
        """The retrying stub's rendering, but the second task raises."""

        if input.scenario_seed == raising_on:
            raise RuntimeError("renderer broke")
        return retrying(input, client)

    with pytest.raises(TaskFailedError):
        render_batch(
            benchmark,
            batch,
            None,
            raising_on_the_second,
            RecordingClient(FakeClient(echo), store),
        )

    # The first task's render report holds its retry, but the log isn't
    # rebuilt from a stopped run.
    assert (batch / _render_report(FILLED[0])).is_file()
    assert log.read_bytes() == before


def _render_failing_second(
    benchmark: Benchmark, batch: Path, store: Path
) -> RenderSummary:
    """Render the batch with the failing stub, giving up on the second task."""

    failing = _metadata(batch, FILLED[1], "ended_on_scenario_seed")

    return render_batch(
        benchmark,
        batch,
        None,
        FailingStubRenderer(benchmark.config.broker, frozenset({failing})),
        RecordingClient(FakeClient(echo), store),
    )


def test_a_render_failed_task_has_a_failed_report_and_a_marker_only(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    before = files(batch)

    summary = _render_failing_second(benchmark, batch, store)

    assert summary == RenderSummary(
        rendered=(TaskPlace(SIMPLEST, 0),),
        render_failed=(TaskPlace(SIMPLEST, 1),),
        skipped=(),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
    )
    rendered, failed = FILLED
    written = sorted(set(files(batch)) - set(before))
    assert written == sorted(
        [
            f"{rendered}/dialogue.jsonl",
            f"{rendered}/.render.done",
            _render_report(rendered),
            f"{failed}/.render.done",
            _render_report(failed),
        ]
    )
    # Its task.json, graph.jsonl and question.json among them; the log is
    # rebuilt with its records.
    log = "reports/regeneration_log.jsonl"
    after = files(batch)
    assert {name: after[name] for name in before if name != log} == {
        name: data for name, data in before.items() if name != log
    }
    cell = {
        "num_sessions": LEVEL,
        "versions": 1,
        "mode": "latest",
        "lures": 0,
        "status": "answerable",
        "hops": 0,
    }
    reason = {"enumeration": "RenderingFailure", "value": "value_not_verbatim"}
    assert json.loads((batch / _render_report(failed)).read_text()) == {
        "render_failed": True,
        "models": [ECHO_MODEL],
        "regeneration": [
            {
                "cell": cell,
                "index": 1,
                "stage": "rendering",
                "level": "session",
                "reason": reason,
                "outcome": "failed",
                "changes_content": False,
            },
            {
                "cell": cell,
                "index": 1,
                "stage": "rendering",
                "level": "task",
                "reason": reason,
                "outcome": "failed",
                "changes_content": True,
            },
        ],
    }


def _left_unrendered(batch: Path, task: str) -> None:
    """The task has none of the files a render writes."""

    for path in _render_files(batch, task):
        assert not path.exists()


def test_a_saved_task_that_no_longer_builds_stops_the_pass_naming_it(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    refused = _metadata(batch, FILLED[1], "task_seed")

    def refusing_the_second(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, now finding no candidate for the second task."""

        outcome = construct_challenge(base, pack, config, spec, task_seed)
        if task_seed == refused:
            return NoCandidateLeft(outcome.report)

        return outcome

    counting = Counting(benchmark)

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            batch,
            None,
            counting,
            RecordingClient(FakeClient(echo), store),
            rebuild=partial(
                checked_rebuild.checked_rebuild,
                builder=TaskBuilder(construction=refusing_the_second),
            ),
        )

    assert str(raised.value) == (
        f"task {SIMPLEST_NAME} index 1: RebuildMismatchError:"
        " the saved task no longer builds"
    )
    _left_unrendered(batch, FILLED[1])
    assert len(counting.inputs) == 1
    assert (batch / FILLED[0] / ".render.done").is_file()


def test_a_batch_whose_build_stopped_part_way_is_refused(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    (batch / "batch.json").rename(batch / "batch.partial.json")
    before = files(batch)
    counting = Counting(benchmark)
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark, batch, None, counting, RecordingClient(fake, store)
        )

    assert str(raised.value) == (
        f"{batch}: holds a batch whose build is not complete;"
        " resume the build first"
    )
    assert counting.inputs == []
    assert fake.calls == []
    assert files(batch) == before
    assert not store.exists()


def test_a_directory_holding_no_batch_is_refused(
    benchmark: Benchmark, tmp_path: Path, store: Path
) -> None:
    counting = Counting(benchmark)

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark,
            tmp_path,
            None,
            counting,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == f"{tmp_path}: holds no batch"
    assert counting.inputs == []


def test_a_complete_batch_with_unbuilt_tasks_is_refused_naming_each(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    (batch / FILLED[1] / ".build.done").unlink()
    (batch / UNFILLED[0] / ".build.done").unlink()
    before = files(batch)
    counting = Counting(benchmark)
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark, batch, None, counting, RecordingClient(fake, store)
        )

    assert str(raised.value) == (
        f"{batch}: holds tasks without a build marker:"
        f" task {SIMPLEST_NAME} index 1,"
        f" task {REFUSED_NAME} index 0;"
        " resume the build first"
    )
    # Not even the built filled task was rendered.
    assert counting.inputs == []
    assert fake.calls == []
    assert files(batch) == before
    assert not store.exists()


def test_given_unfilled_places_are_refused_naming_each(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    before = files(batch)
    counting = Counting(benchmark)
    fake = FakeClient(echo)

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark,
            batch,
            # Given out of batch order, beside a good place.
            [
                TaskPlace(REFUSED, 1),
                TaskPlace(SIMPLEST, 1),
                TaskPlace(REFUSED, 0),
            ],
            counting,
            RecordingClient(fake, store),
        )

    assert str(raised.value) == (
        f"{batch}: can't render"
        f" task {REFUSED_NAME} index 0, which is unfilled;"
        f" task {REFUSED_NAME} index 1, which is unfilled"
    )
    # Not even the good place was rendered.
    assert counting.inputs == []
    assert fake.calls == []
    assert files(batch) == before
    assert not store.exists()


@pytest.mark.parametrize(
    ("place", "name"),
    [
        (
            TaskPlace(DATED_HOP_LURES, 0),
            f"task {DATED_HOP_LURES_NAME} index 0",
        ),
        (TaskPlace(SIMPLEST, 2), f"task {SIMPLEST_NAME} index 2"),
    ],
    ids=["another-cell", "past-the-cell"],
)
def test_a_given_place_the_batch_does_not_hold_is_refused(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    place: TaskPlace,
    name: str,
) -> None:
    before = files(batch)
    counting = Counting(benchmark)

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark,
            batch,
            [TaskPlace(SIMPLEST, 0), place],
            counting,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        f"{batch}: can't render {name}, which is not of the batch"
    )
    assert counting.inputs == []
    assert files(batch) == before
    assert not store.exists()


def test_a_given_place_alone_is_rendered(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    before = files(batch)
    counting = Counting(benchmark)

    summary = render_batch(
        benchmark,
        batch,
        [TaskPlace(SIMPLEST, 1)],
        counting,
        RecordingClient(FakeClient(echo), store),
    )

    # The batch's unfilled tasks are not counted as left out: none was given.
    assert summary == RenderSummary(
        rendered=(TaskPlace(SIMPLEST, 1),),
        render_failed=(),
        skipped=(),
        unfilled=(),
    )

    written = sorted(set(files(batch)) - set(before))
    assert written == sorted(
        [
            f"{FILLED[1]}/dialogue.jsonl",
            f"{FILLED[1]}/.render.done",
            _render_report(FILLED[1]),
        ]
    )
    assert len(counting.inputs) == 1


def test_a_cell_chosen_alone_renders_its_tasks_and_leaves_none_out(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    summary = render_batch(
        benchmark,
        batch,
        CellsAndCount(cells=(SIMPLEST,), tasks_per_cell=None),
        Counting(benchmark),
        RecordingClient(FakeClient(echo), store),
    )

    # The other cell's unfilled tasks were not chosen, so not left out.
    assert summary == RenderSummary(
        rendered=(TaskPlace(SIMPLEST, 0), TaskPlace(SIMPLEST, 1)),
        render_failed=(),
        skipped=(),
        unfilled=(),
    )


def test_a_count_chosen_alone_renders_that_many_of_each_cell(
    benchmark: Benchmark, four: Path, store: Path
) -> None:
    summary = render_batch(
        benchmark,
        four,
        CellsAndCount(cells=None, tasks_per_cell=2),
        Counting(benchmark),
        RecordingClient(FakeClient(echo), store),
    )

    assert summary.rendered == (TaskPlace(SIMPLEST, 0), TaskPlace(SIMPLEST, 1))
    for task in FOUR_FILLED[2:]:
        _left_unrendered(four, task)


def test_a_cell_and_a_count_chosen_render_that_many_of_the_cell(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    summary = render_batch(
        benchmark,
        batch,
        CellsAndCount(cells=(SIMPLEST,), tasks_per_cell=1),
        Counting(benchmark),
        RecordingClient(FakeClient(echo), store),
    )

    assert summary.rendered == (TaskPlace(SIMPLEST, 0),)
    _left_unrendered(batch, FILLED[1])


def test_a_cell_not_of_the_batch_and_a_count_above_it_are_refused(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    before = files(batch)
    counting = Counting(benchmark)

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark,
            batch,
            CellsAndCount(cells=(SIMPLEST, DATED_HOP_LURES), tasks_per_cell=3),
            counting,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        f"{batch}: can't render"
        f" task {SIMPLEST_NAME} index 2, which is not of the batch;"
        f" task {DATED_HOP_LURES_NAME} index 0, which is not of the batch;"
        f" task {DATED_HOP_LURES_NAME} index 1, which is not of the batch;"
        f" task {DATED_HOP_LURES_NAME} index 2, which is not of the batch"
    )
    assert counting.inputs == []
    assert files(batch) == before
    assert not store.exists()


def test_a_choice_of_cells_on_a_directory_with_no_batch_is_refused(
    benchmark: Benchmark, tmp_path: Path, store: Path
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(BatchRefusedError) as raised:
        render_batch(
            benchmark,
            empty,
            CellsAndCount(cells=(SIMPLEST,), tasks_per_cell=1),
            Counting(benchmark),
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == f"{empty}: holds no batch"


def test_two_given_places_are_rendered_in_batch_order_and_marked(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    counting = Counting(benchmark)

    render_batch(
        benchmark,
        batch,
        [TaskPlace(SIMPLEST, 1), TaskPlace(SIMPLEST, 0)],
        counting,
        RecordingClient(FakeClient(echo), store),
    )

    assert [each.scenario_seed for each in counting.inputs] == [
        _metadata(batch, task, "ended_on_scenario_seed") for task in FILLED
    ]
    for task in FILLED:
        assert (batch / task / ".render.done").is_file()
    for task in UNFILLED:
        _left_unrendered(batch, task)


def _unrendered(batch: Path, tasks: Sequence[str]) -> None:
    """Delete every file the render wrote for the tasks."""

    for task in tasks:
        for path in _render_files(batch, task):
            path.unlink()


def test_a_strict_replay_of_a_deleted_render_writes_the_same_bytes(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    _render_with_stub(benchmark, batch, store, FakeClient(echo))
    first = files(batch)
    _unrendered(batch, FILLED)

    _render_with_stub(benchmark, batch, store, None)

    assert files(batch) == first


def test_a_strict_replay_missing_a_cassette_stops_naming_it_and_the_task(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    _render_with_stub(benchmark, batch, store, FakeClient(echo))
    _unrendered(batch, FILLED)
    rendered, missing = FILLED
    _cassette(benchmark, store, batch, missing).unlink()

    with pytest.raises(TaskFailedError) as raised:
        _render_with_stub(benchmark, batch, store, None)

    assert isinstance(raised.value.cause, MissingRecordingError)
    assert str(raised.value).startswith(
        f"task {SIMPLEST_NAME} index 1: MissingRecordingError:"
        f" strict replay: cassette {_label(benchmark, batch, missing)!r}"
    )
    assert (batch / rendered / "dialogue.jsonl").is_file()
    assert (batch / rendered / ".render.done").is_file()
    _left_unrendered(batch, missing)


def test_a_rerun_of_deleted_markers_makes_no_call_and_the_same_bytes(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    _render_with_stub(benchmark, batch, store, FakeClient(echo))
    first = files(batch)
    for task in FILLED:
        (batch / task / ".render.done").unlink()
    counting = Counting(benchmark)

    # A call fails the test, the fake raising inside the renderer.
    render_batch(
        benchmark,
        batch,
        None,
        counting,
        RecordingClient(FakeClient(no_call), store),
    )

    # Rendered again, so answered from the store, not skipped.
    assert len(counting.inputs) == len(FILLED)
    assert files(batch) == first


def _stopped_by_a_client_error(
    benchmark: Benchmark, batch: Path, store: Path, task: str
) -> TaskFailedError:
    """Render the batch, the request for the task's second session failing."""

    seed = _metadata(batch, task, "ended_on_scenario_seed")
    failing_request = stub_request(benchmark.config.broker, seed, 2)

    with pytest.raises(TaskFailedError) as raised:
        _render_with_stub(
            benchmark, batch, store, FakeClient(failing_on(failing_request))
        )

    return raised.value


def test_a_client_error_stops_the_pass_and_a_later_run_calls_only_the_rest(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    broker = benchmark.config.broker
    failed = FILLED[1]
    seed = _metadata(batch, failed, "ended_on_scenario_seed")

    error = _stopped_by_a_client_error(benchmark, batch, store, failed)

    label = _label(benchmark, batch, failed)
    assert str(error) == (
        f"task {SIMPLEST_NAME} index 1: LlmClientError: LLM call"
        f" failed with status 503 on cassette {label!r}:"
        " upstream overloaded"
    )
    _left_unrendered(batch, failed)
    recorded = [
        json.loads(line)["request"]["messages"][0]["content"]
        for line in _cassette(benchmark, store, batch, failed)
        .read_text()
        .splitlines()
    ]
    assert recorded == [f"backbone {seed} session 1"]

    fake = FakeClient(echo)
    _render_with_stub(benchmark, batch, store, fake)

    # The second session's request called again, and every later one; the
    # first session's, recorded before the error, not at all.
    assert fake.calls == [
        stub_request(broker, seed, index) for index in range(2, LEVEL + 1)
    ]
    assert (batch / failed / ".render.done").is_file()


def test_a_render_recovered_from_a_client_error_equals_one_never_failed(
    benchmark: Benchmark, batch: Path, store: Path, tmp_path: Path
) -> None:
    never_failed = Path(shutil.copytree(batch, tmp_path / "never-failed"))
    _render_with_stub(
        benchmark, never_failed, tmp_path / "other-store", FakeClient(echo)
    )

    _stopped_by_a_client_error(benchmark, batch, store, FILLED[1])
    _render_with_stub(benchmark, batch, store, FakeClient(echo))

    assert files(batch) == files(never_failed)


@pytest.fixture
def redone(benchmark: Benchmark, batch: Path, store: Path) -> Redone:
    """The batch rendered with retries, then its first task's build redone."""

    return redo_build(benchmark, batch, BATCH_SEED, store)


def test_a_render_after_a_redone_build_renders_it_alone_from_the_store(
    benchmark: Benchmark, redone: Redone
) -> None:
    recorded = files(redone.store)
    retrying = RetryingStubRenderer(benchmark.config.broker)
    inputs: list[RenderInput] = []

    def keeping(input: RenderInput, client: LlmClient) -> Rendered:
        """The retrying stub's rendering, the input kept first."""

        inputs.append(input)
        return retrying(input, client)

    # A call fails the test, the fake raising inside the renderer.
    render_batch(
        benchmark,
        redone.batch,
        None,
        keeping,
        RecordingClient(FakeClient(no_call), redone.store),
    )

    assert [input.scenario_seed for input in inputs] == [
        _metadata(redone.batch, REDONE_TASK, "ended_on_scenario_seed")
    ]
    assert files(redone.batch) == redone.rendered
    # The redone build left the store alone, so the render read it as is.
    assert files(redone.store) == recorded


@pytest.fixture(scope="module")
def built_four(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A built batch of one cell's four tasks, every one filled."""

    out = tmp_path_factory.mktemp("built-four") / "batch"
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 4), out)

    return out


@pytest.fixture
def four(built_four: Path, tmp_path: Path) -> Path:
    """A copy of the four-task batch, for the test to render."""

    return Path(shutil.copytree(built_four, tmp_path / "four"))


@pytest.fixture
def four_threads() -> Iterator[Workers]:
    """A pool of four threads, each a slot."""

    with ThreadPoolExecutor(4) as pool:
        yield Workers(pool, 4)


def test_four_threads_write_the_same_batch_and_store_as_one_thread(
    benchmark: Benchmark, four: Path, tmp_path: Path, four_threads: Workers
) -> None:
    one_thread = Path(shutil.copytree(four, tmp_path / "one-thread"))
    _render_with_stub(
        benchmark, one_thread, tmp_path / "one-store", FakeClient(echo)
    )
    # Loaded afresh, so the pack's cached properties are computed by the
    # four threads racing, not read from an earlier render; the module-level
    # caches are the process's, warm already, and thread-safe.
    cold = load_benchmark(COMMITTED_CONFIG)

    _render_with_stub(
        cold, four, tmp_path / "four-store", FakeClient(echo), four_threads
    )

    for task in FOUR_FILLED:
        assert (four / task / "dialogue.jsonl").is_file()
    assert files(four) == files(one_thread)
    # Each cassette's lines in the same order, as each task has its own.
    assert files(tmp_path / "four-store") == files(tmp_path / "one-store")


def test_four_threads_stop_at_the_first_failure_in_batch_order(
    benchmark: Benchmark, four: Path, store: Path, four_threads: Workers
) -> None:
    stub = StubRenderer(benchmark.config.broker)
    first, second, third, fourth = FOUR_FILLED
    second_seed, fourth_seed = (
        _metadata(four, task, "ended_on_scenario_seed")
        for task in (second, fourth)
    )
    # Each render is told apart by its seed alone.
    assert len(
        {
            _metadata(four, task, "ended_on_scenario_seed")
            for task in FOUR_FILLED
        }
    ) == len(FOUR_FILLED)
    # Every render waits for the other three, so all four are running when
    # the failures come; one thread at a time would break it on its timeout.
    all_running = threading.Barrier(4, timeout=GATE_TIMEOUT)
    fourth_failed = threading.Event()

    def failing_the_fourth_then_the_second(
        input: RenderInput, client: LlmClient
    ) -> Rendered:
        """The stub's rendering, but the fourth task raises, then the second."""

        all_running.wait()
        if input.scenario_seed == fourth_seed:
            fourth_failed.set()
            raise RuntimeError("fourth broke")
        if input.scenario_seed == second_seed:
            assert fourth_failed.wait(GATE_TIMEOUT)
            raise RuntimeError("second broke")
        return stub(input, client)

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            four,
            None,
            failing_the_fourth_then_the_second,
            RecordingClient(FakeClient(echo), store),
            four_threads,
        )

    assert str(raised.value) == (
        f"task {SIMPLEST_NAME} index 1: RuntimeError: second broke"
    )
    # Running beside the failures, so finished and marked.
    for task in (first, third):
        for path in _render_files(four, task):
            assert path.is_file()
    for task in (second, fourth):
        _left_unrendered(four, task)


def test_a_strict_replay_on_four_threads_of_a_one_thread_store(
    benchmark: Benchmark, four: Path, store: Path, four_threads: Workers
) -> None:
    _render_with_stub(benchmark, four, store, FakeClient(echo))
    first = files(four)
    recorded = files(store)
    _unrendered(four, FOUR_FILLED)

    _render_with_stub(benchmark, four, store, None, four_threads)

    assert files(four) == first
    assert files(store) == recorded


# What a function the render pass imports may never return, nor hold in any
# field of what it returns: each holds the evaluation key, the target spec or
# both.
_BARRED = {
    "EvaluationKey",
    "TargetSpec",
    "SavedTask",
    "UnfilledSavedTask",
    "Task",
    "Challenge",
}


def _named_types(annotation: object, seen: set[object]) -> set[str]:
    """The names of every type an annotation is built from, fields and all."""

    if annotation in seen:
        return set()
    seen.add(annotation)

    names = {getattr(annotation, "__name__", "")}
    for argument in get_args(annotation):
        names |= _named_types(argument, seen)
    # A type alias names its value only through it.
    value = getattr(annotation, "__value__", None)
    if value is not None:
        names |= _named_types(value, seen)
    if isinstance(annotation, type) and is_dataclass(annotation):
        for hint in get_type_hints(annotation).values():
            names |= _named_types(hint, seen)

    return names


def test_no_function_the_pass_imports_returns_the_key() -> None:
    imported = [
        value
        for value in vars(render_pass).values()
        if inspect.isfunction(value)
        and value.__module__
        in {batch_directory.__name__, checked_rebuild.__name__}
    ]

    assert {function.__module__ for function in imported} == {
        batch_directory.__name__,
        checked_rebuild.__name__,
    }
    for function in imported:
        returned = get_type_hints(function).get("return")
        assert not _named_types(returned, set()) & _BARRED, function.__name__

    # The rebuild the pass is handed is called, not imported, so its alias
    # is checked as a function is.
    aliases = [
        value
        for value in vars(render_pass).values()
        if isinstance(value, TypeAliasType)
        and value.__module__ == checked_rebuild.__name__
    ]
    assert aliases == [checked_rebuild.Rebuild]
    for alias in aliases:
        *_, returned = get_args(alias.__value__)
        assert not _named_types(returned, set()) & _BARRED, alias.__name__


def test_the_pass_imports_nothing_from_the_task_builder() -> None:
    tree = ast.parse(inspect.getsource(render_pass))

    nodes = list(ast.walk(tree))
    imported = {
        node.module for node in nodes if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in nodes
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert "mbench.checked_rebuild" in imported
    assert "mbench.task_builder" not in imported
