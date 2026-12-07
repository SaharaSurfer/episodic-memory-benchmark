import hashlib
import inspect
import json
import re
import shutil
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any, get_args, get_type_hints

import pytest

from mbench import batch_directory, render_pass
from mbench.batch_directory import (
    BatchRefusedError,
    SavedTaskError,
    read_regeneration_log,
)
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
)
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Stage,
)
from mbench.packs.spec import LoadedPack
from mbench.pass_run import TaskFailedError, Workers
from mbench.render_pass import render_batch
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.renderer import Rendered, RenderFailed, RenderInput
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, TaskPlace
from mbench.task_builder import build_task
from tests.batches import (
    DATED_HOP_LURES,
    REFUSED,
    SIMPLEST,
    write_mixed_batch,
)
from tests.core.llm_client.fake_client import (
    ECHO_MODEL,
    FakeClient,
    echo,
    failing_on,
    no_call,
)
from tests.directory import files
from tests.renderers import (
    FailingStubRenderer,
    RetryingStubRenderer,
    StubRenderer,
    stub_request,
)

BATCH_SEED = 7
# The mixed batch's tasks: its first cell fills both, its second neither.
FILLED = (
    "tasks/8-1-latest-0-answerable-0/0",
    "tasks/8-1-latest-0-answerable-0/1",
)
UNFILLED = (
    "tasks/8-2-latest-0-answerable-0/0",
    "tasks/8-2-latest-0-answerable-0/1",
)
# The four-task batch's tasks, every one filled: one for each of four threads.
FOUR_FILLED = tuple(
    f"tasks/8-1-latest-0-answerable-0/{index}" for index in range(4)
)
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

    return [
        batch / _render_report(task),
        batch / task / "dialogue.jsonl",
        batch / task / ".render.done",
    ]


def _label(batch: Path, task: str) -> str:
    """The label of the cassette the task is rendered on."""

    return f"{_metadata(batch, task, 'task_seed')}/render/0"


def _cassette(store: Path, batch: Path, task: str) -> Path:
    """The file of the task's cassette in the store."""

    digest = hashlib.sha256(_label(batch, task).encode()).hexdigest()

    return store / f"{digest}.jsonl"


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
        assert len(lines) == 8
        for index, (line, block) in enumerate(
            zip(lines, blocks, strict=True), start=1
        ):
            said = json.loads(line)
            assert isinstance(said, str)
            header, text = said.split("\n", 1)
            assert re.fullmatch(
                r"S-0[1-8] · \d{1,2} [A-Z][a-z]+ 20\d\d", header
            )
            # The graph twin writes each session's label and date too.
            assert header == f"{block['id']} · {block['date']}"
            assert text == echo(stub_request(broker, seed, index)).text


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
        "task 8-1-latest-0-answerable-0 index 1: RuntimeError: renderer broke"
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

    render_batch(benchmark, batch, None, counting, client)

    assert counting.inputs == []


def test_each_task_records_its_calls_on_its_own_cassette(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    fake = FakeClient(echo)

    _render_with_stub(benchmark, batch, store, fake)

    assert sorted(store.iterdir()) == sorted(
        _cassette(store, batch, task) for task in FILLED
    )
    # Two tasks of eight sessions, a call each.
    assert len(fake.calls) == 16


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
        assert len(each.merged_log.sessions) == 8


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
        "task 8-1-latest-0-answerable-0 index 0: ValueError:"
        " 7 sessions rendered for a log of 8"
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
                    "num_sessions": 8,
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


def test_the_retrying_stubs_repeat_is_a_second_attempt_on_the_cassette(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    fake = FakeClient(echo)

    _render_retrying(benchmark, batch, store, fake)

    # Two tasks of eight sessions, a call each and one repeated.
    assert len(fake.calls) == 18
    for task in FILLED:
        cassette = _cassette(store, batch, task)
        lines = [json.loads(line) for line in cassette.read_text().splitlines()]
        attempts: dict[str, list[int]] = {}
        for line in lines:
            attempts.setdefault(line["key"], []).append(line["attempt"])
        assert sorted(attempts.values()) == [[0]] * 7 + [[0, 1]]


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
                    task=place,
                    stage=Stage.RENDERING,
                    level=Level.TURN,
                    reason=RenderingFailure.MALFORMED_TURN,
                    outcome=Outcome.SUCCEEDED,
                    changes_content=False,
                )
            )
    read = read_regeneration_log(batch).records
    assert read == tuple(expected)
    # Equal members of two enumerations sharing a value would pass the above.
    assert [type(record.reason) for record in read] == [
        type(record.reason) for record in expected
    ]


def test_a_missing_build_report_fails_the_logs_rebuild_after_a_render(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    # An unfilled task's, which the render never reads otherwise.
    missing = batch / "reports" / "8-2-latest-0-answerable-0" / "0.json"
    missing.unlink()

    with pytest.raises(SavedTaskError) as raised:
        _render_retrying(benchmark, batch, store, FakeClient(echo))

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
) -> None:
    """Render the batch with the failing stub, giving up on the second task."""

    failing = _metadata(batch, FILLED[1], "ended_on_scenario_seed")

    render_batch(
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

    _render_failing_second(benchmark, batch, store)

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
        "num_sessions": 8,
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


def test_the_log_holds_a_render_failed_tasks_task_record_after_its_others(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    failed = TaskPlace(SIMPLEST, 1)
    built = read_regeneration_log(batch).records

    _render_failing_second(benchmark, batch, store)

    log = read_regeneration_log(batch)
    task_records = [record for record in log.records if record.task == failed]
    assert task_records == [
        *(record for record in built if record.task == failed),
        RegenerationRecord(
            task=failed,
            stage=Stage.RENDERING,
            level=Level.SESSION,
            reason=RenderingFailure.VALUE_NOT_VERBATIM,
            outcome=Outcome.FAILED,
            changes_content=False,
        ),
        RegenerationRecord(
            task=failed,
            stage=Stage.RENDERING,
            level=Level.TASK,
            reason=RenderingFailure.VALUE_NOT_VERBATIM,
            outcome=Outcome.FAILED,
            changes_content=True,
        ),
    ]
    assert log.count_by_stage_and_level()[Stage.RENDERING, Level.TASK] == 1


def test_a_render_failed_with_no_retry_stops_the_pass_naming_the_task(
    benchmark: Benchmark, batch: Path, store: Path
) -> None:
    def failing_with_no_retry(
        input: RenderInput, client: LlmClient
    ) -> RenderFailed:
        """A failure no retry led to: the renderer's bug."""

        return RenderFailed(retries=(), models=(ECHO_MODEL,))

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            batch,
            None,
            failing_with_no_retry,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 0: ValueError:"
        " a render failure with no retry to give its reason"
    )
    first = FILLED[0]
    assert not (batch / _render_report(first)).exists()
    assert not (batch / first / ".render.done").exists()


def _edited(
    batch: Path, task: str, edit: Callable[[dict[str, Any]], None]
) -> None:
    """Rewrite the saved task's file with the edit made to its JSON."""

    path = batch / task / "task.json"
    document = json.loads(path.read_text())
    edit(document)
    path.write_text(json.dumps(document))


def _another_anchor(document: dict[str, Any]) -> None:
    """Save the target spec with its anchor's last four digits changed."""

    for name, value in document["target_spec"]["selector"]["anchor"]["values"]:
        if name == "lastFour":
            value["payload"] = "0000"


def _other_gold_sessions(document: dict[str, Any]) -> None:
    """Save the evaluation key with the gold said in another session."""

    document["evaluation_key"]["gold_sessions"] = [5]


def _left_unrendered(batch: Path, task: str) -> None:
    """The task has none of the files a render writes."""

    for path in _render_files(batch, task):
        assert not path.exists()


@pytest.mark.parametrize(
    ("edit", "field"),
    [
        (_another_anchor, "target_spec.selector"),
        (_other_gold_sessions, "evaluation_key.gold_sessions"),
    ],
)
def test_a_saved_task_edited_to_differ_stops_the_pass_naming_the_field(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    edit: Callable[[dict[str, Any]], None],
    field: str,
) -> None:
    _edited(batch, FILLED[1], edit)
    counting = Counting(benchmark)

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            batch,
            None,
            counting,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 1: RebuildMismatchError:"
        f" the rebuild differs from the saved task in {field}"
    )
    _left_unrendered(batch, FILLED[1])
    # The renderer was called for the first task alone, which was rendered.
    assert [each.scenario_seed for each in counting.inputs] == [
        _metadata(batch, FILLED[0], "ended_on_scenario_seed")
    ]
    assert (batch / FILLED[0] / ".render.done").is_file()


def test_a_saved_task_that_no_longer_builds_stops_the_pass_naming_it(
    benchmark: Benchmark,
    batch: Path,
    store: Path,
    monkeypatch: pytest.MonkeyPatch,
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

    monkeypatch.setattr(
        "mbench.render_pass.build_task",
        partial(build_task, construction=refusing_the_second),
    )
    counting = Counting(benchmark)

    with pytest.raises(TaskFailedError) as raised:
        render_batch(
            benchmark,
            batch,
            None,
            counting,
            RecordingClient(FakeClient(echo), store),
        )

    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 1: RebuildMismatchError:"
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
        " task 8-1-latest-0-answerable-0 index 1,"
        " task 8-2-latest-0-answerable-0 index 0;"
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
        " task 8-2-latest-0-answerable-0 index 0, which is unfilled;"
        " task 8-2-latest-0-answerable-0 index 1, which is unfilled"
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
            "task 8-4-dated-2-answerable-1 index 0",
        ),
        (TaskPlace(SIMPLEST, 2), "task 8-1-latest-0-answerable-0 index 2"),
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

    render_batch(
        benchmark,
        batch,
        [TaskPlace(SIMPLEST, 1)],
        counting,
        RecordingClient(FakeClient(echo), store),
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
    _cassette(store, batch, missing).unlink()

    with pytest.raises(TaskFailedError) as raised:
        _render_with_stub(benchmark, batch, store, None)

    assert isinstance(raised.value.cause, MissingRecordingError)
    assert str(raised.value).startswith(
        "task 8-1-latest-0-answerable-0 index 1: MissingRecordingError:"
        f" strict replay: cassette {_label(batch, missing)!r}"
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

    assert str(error) == (
        "task 8-1-latest-0-answerable-0 index 1: LlmClientError: LLM call"
        f" failed with status 503 on cassette {_label(batch, failed)!r}:"
        " upstream overloaded"
    )
    _left_unrendered(batch, failed)
    recorded = [
        json.loads(line)["request"]["messages"][0]["content"]
        for line in _cassette(store, batch, failed).read_text().splitlines()
    ]
    assert recorded == [f"backbone {seed} session 1"]

    fake = FakeClient(echo)
    _render_with_stub(benchmark, batch, store, fake)

    # The second session's request called again, and every later one; the
    # first session's, recorded before the error, not at all.
    assert fake.calls == [
        stub_request(broker, seed, index) for index in range(2, 9)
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


@dataclass(frozen=True)
class Redone:
    """A rendered batch whose first filled task's build was done again."""

    batch: Path
    store: Path
    # Every file of the rendered batch, and its log's records, before.
    rendered: dict[str, bytes]
    rendered_log: tuple[RegenerationRecord[TaskPlace], ...]


# The task whose build is done again, by place and by directory.
REDONE = TaskPlace(SIMPLEST, 0)
REDONE_TASK = FILLED[0]
# Rebuilt by every build, so compared apart from the batch's other files.
REGENERATION_LOG = "reports/regeneration_log.jsonl"


@pytest.fixture
def redone(benchmark: Benchmark, batch: Path, store: Path) -> Redone:
    """The batch rendered with retries, then its first task's build redone."""

    _render_retrying(benchmark, batch, store, FakeClient(echo))
    rendered = files(batch)
    rendered_log = read_regeneration_log(batch).records
    (batch / REDONE_TASK / ".build.done").unlink()

    write_mixed_batch(benchmark, batch, BATCH_SEED, resume=True)

    return Redone(batch, store, rendered, rendered_log)


def test_a_redone_build_removes_its_tasks_render_and_no_other_file(
    redone: Redone,
) -> None:
    batch = redone.batch
    removed = {
        str(path.relative_to(batch))
        for path in _render_files(batch, REDONE_TASK)
    }
    # Each was there before the build was redone.
    assert removed <= set(redone.rendered)

    after = files(batch)

    assert not removed & set(after)
    # The other tasks' renders and every build file, the redone task's too,
    # as the first build and render left them; the log is rebuilt.
    assert {
        name: data for name, data in after.items() if name != REGENERATION_LOG
    } == {
        name: data
        for name, data in redone.rendered.items()
        if name not in removed and name != REGENERATION_LOG
    }


def test_the_log_after_a_redone_build_holds_no_render_record_of_its_task(
    redone: Redone,
) -> None:
    def rendering_of_the_redone(record: RegenerationRecord[TaskPlace]) -> bool:
        """Whether the record is one the redone task's render logged."""

        return record.task == REDONE and record.stage == Stage.RENDERING

    # The retrying stub logged one for it, so there was one to remove.
    assert any(map(rendering_of_the_redone, redone.rendered_log))

    assert read_regeneration_log(redone.batch).records == tuple(
        record
        for record in redone.rendered_log
        if not rendering_of_the_redone(record)
    )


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
        "task 8-1-latest-0-answerable-0 index 1: RuntimeError: second broke"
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


# What a reader the render pass imports may never return: each holds the
# evaluation key, the target spec or both.
_BARRED = {"EvaluationKey", "TargetSpec", "SavedTask", "UnfilledSavedTask"}


def _named_types(annotation: object) -> set[str]:
    """The names of every type an annotation is built from."""

    names = {getattr(annotation, "__name__", "")}
    for argument in get_args(annotation):
        names |= _named_types(argument)

    return names


def test_no_batch_directory_reader_the_pass_imports_returns_the_key() -> None:
    imported = [
        value
        for value in vars(render_pass).values()
        if inspect.isfunction(value)
        and value.__module__ == batch_directory.__name__
    ]

    assert imported
    for function in imported:
        returned = get_type_hints(function).get("return")
        assert not _named_types(returned) & _BARRED, function.__name__
