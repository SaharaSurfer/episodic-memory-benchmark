import hashlib
import json
import re
import shutil
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from mbench.core.llm_client.client import LlmClient
from mbench.core.llm_client.recording import RecordingClient
from mbench.core.records.log import Log
from mbench.pass_run import TaskFailedError
from mbench.render_pass import render_batch
from mbench.rendering.renderer import Rendered, RenderInput
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from tests.batches import write_mixed_batch
from tests.core.llm_client.fake_client import ECHO_MODEL, FakeClient, echo
from tests.directory import files
from tests.renderers import StubRenderer, stub_request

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
    benchmark: Benchmark, batch: Path, store: Path, fake: FakeClient
) -> None:
    """Render the batch's filled tasks with the stub, through the fake."""

    render_batch(
        benchmark,
        batch,
        None,
        StubRenderer(benchmark.config.broker),
        RecordingClient(fake, store),
    )


def _render_report(task: str) -> str:
    """The render report's path, under the batch, of the task's directory."""

    _, cell, index = task.split("/")

    return f"reports/{cell}/{index}.render.json"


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

    labels = [
        f"{_metadata(batch, task, 'task_seed')}/render/0" for task in FILLED
    ]
    assert sorted(path.name for path in store.iterdir()) == sorted(
        hashlib.sha256(label.encode()).hexdigest() + ".jsonl"
        for label in labels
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
