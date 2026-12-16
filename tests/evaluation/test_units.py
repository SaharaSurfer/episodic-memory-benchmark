import json
from pathlib import Path

import pytest

from mbench.build_pass import write_batch
from mbench.core.llm_client.recording import RecordingClient
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import CallPath, SubjectSettings
from mbench.evaluation.subject_texts import SubjectTexts, load_subject_texts
from mbench.evaluation.units import EvaluationInputs, Unit, UnitCalls
from mbench.render_pass import render_batch
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters
from tests.batches import SIMPLEST, SIMPLEST_PLACES, SIMPLEST_TASKS
from tests.core.llm_client.fake_client import FakeClient, answered, echo
from tests.renderers import StubRenderer

PARAMETERS = BatchParameters(7, (SIMPLEST,), 2)

SETTINGS = SubjectSettings(
    name="small-1",
    model="maker/small-1",
    provider="maker",
    card={},
    sampling={"temperature": 0.6},
    path=CallPath.SYNC,
    request_bytes=400_000,
    input_price=0.05,
    output_price=0.16,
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
def batch(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A batch of one cell's two filled tasks, built and rendered."""

    out = tmp_path_factory.mktemp("units") / "batch"
    write_batch(benchmark, PARAMETERS, out)
    render_batch(
        benchmark,
        out,
        None,
        StubRenderer(benchmark.config.broker),
        RecordingClient(FakeClient(echo), out.parent / "render-store"),
    )

    return out


@pytest.fixture
def calls(benchmark: Benchmark, texts: SubjectTexts, batch: Path) -> UnitCalls:
    """The first task's calls for the Subject."""

    inputs = EvaluationInputs(benchmark, texts, batch, PARAMETERS)

    return inputs.task(SIMPLEST_PLACES[0]).unit(SETTINGS)


def test_answers_on_a_fresh_store_record_exactly_the_requests_in_order(
    calls: UnitCalls, tmp_path: Path
) -> None:
    fake = FakeClient(echo)

    with RecordingClient(fake, tmp_path).cassette(calls.label) as cassette:
        answers = calls.answers(cassette)

    assert list(answers) == list(Condition)
    assert fake.calls == list(calls.requests.values())
    assert list(calls.requests) == list(Condition)


def test_missing_names_each_condition_with_no_recording_and_its_request(
    calls: UnitCalls, tmp_path: Path
) -> None:
    client = RecordingClient(FakeClient(echo), tmp_path)
    requests = calls.requests

    with client.cassette(calls.label) as cassette:
        assert calls.missing(cassette) == requests
        cassette.keep(requests[Condition.GRAPH_ORACLE], answered("{}"))
        assert list(calls.missing(cassette)) == [
            Condition.CLOSED_BOOK,
            Condition.DIALOGUE_ORACLE,
            Condition.GRAPH_FULL,
            Condition.DIALOGUE_FULL,
        ]


def test_a_request_s_size_is_its_messages_utf_8_bytes(
    calls: UnitCalls,
) -> None:
    assert calls.sizes == {
        Condition.CLOSED_BOOK: 418,
        Condition.GRAPH_ORACLE: 2_983,
        Condition.DIALOGUE_ORACLE: 588,
        Condition.GRAPH_FULL: 15_329,
        Condition.DIALOGUE_FULL: 905,
    }


def test_the_label_is_the_task_seed_then_evaluate_then_the_subject(
    calls: UnitCalls, batch: Path
) -> None:
    task = batch / "tasks" / SIMPLEST_TASKS[0] / "task.json"
    seed = json.loads(task.read_text())["metadata"]["task_seed"]

    assert calls.label == f"{seed}/evaluate/small-1"


def test_a_units_label_is_named_without_reading_its_task(
    benchmark: Benchmark, texts: SubjectTexts, tmp_path: Path, batch: Path
) -> None:
    task = batch / "tasks" / SIMPLEST_TASKS[1] / "task.json"
    seed = json.loads(task.read_text())["metadata"]["task_seed"]
    # A batch directory with no task in it, so a read would fail.
    inputs = EvaluationInputs(benchmark, texts, tmp_path, PARAMETERS)

    label = inputs.label(Unit(SIMPLEST_PLACES[1], "big"))

    assert label == f"{seed}/evaluate/big"
