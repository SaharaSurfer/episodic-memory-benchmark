import itertools
import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from mbench.batch_directory import read_regeneration_log
from mbench.build_pass import write_batch
from mbench.checked_rebuild import checked_rebuild
from mbench.core.llm_client.client import LlmResponse
from mbench.core.llm_client.recording import RecordingClient
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, InitEvent, Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.render_pass import RenderSummary, render_batch, render_input
from mbench.rendering.broker import Broker
from mbench.rendering.broker_view import broker_view
from mbench.rendering.checks import RenderingFailure, SoftFailure
from mbench.rendering.planner import PlannedTurn, TurnKind, planned_sessions
from mbench.rendering.renderer import RenderInput
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, TaskPlace
from tests.batches import SESSION_LABELS, SIMPLEST, SIMPLEST_NAME
from tests.benchmark_config import LEVEL
from tests.core.llm_client.fake_client import (
    ECHO_MODEL,
    FakeClient,
    in_order,
    no_call,
)
from tests.directory import files
from tests.rendering.scripts import (
    failed_render,
    passing_reply,
    passing_script,
    passing_text,
    reply_of,
    scripted,
)

# Not marked slow: the three tasks build in a few seconds and render on the
# fake in a few more.
BATCH_SEED = 7
# Rendered on passing replies alone.
CLEAN = TaskPlace(SIMPLEST, 0)
# Its first stating turn is rejected once, asked again for reading unsure,
# then accepted.
SCRIPTED = TaskPlace(SIMPLEST, 1)
# Its first turn fails every attempt of every render of its first session.
FAILED = TaskPlace(SIMPLEST, 2)
TASKS = {
    CLEAN: f"tasks/{SIMPLEST_NAME}/0",
    SCRIPTED: f"tasks/{SIMPLEST_NAME}/1",
    FAILED: f"tasks/{SIMPLEST_NAME}/2",
}
RENDERED = (CLEAN, SCRIPTED)
CELL = {
    "num_sessions": LEVEL,
    "versions": 1,
    "mode": "latest",
    "lures": 0,
    "status": "answerable",
    "hops": 0,
}
NOT_A_TURN = "not a turn"
# A session's header: its label, then its date.
HEADER = re.compile(r"(S-\d\d) · \d{1,2} [A-Z][a-z]+ 20\d\d")
SPEAKER = re.compile(r"(customer|operator): \S")
LABEL = re.compile(r"\bd\d+\b")
# A template's slot or tag that nothing filled, or the word that marked a
# persona file's text as a placeholder.
UNRENDERED = re.compile(r"\{\{|\}\}|\{%|%\}|placeholder", re.IGNORECASE)


@dataclass(frozen=True)
class RenderedBatch:
    """A built batch, and a copy of it rendered by the broker on the fake."""

    built: Path
    batch: Path
    store: Path
    summary: RenderSummary
    # Each task's input as the render pass hands it to the broker.
    inputs: dict[TaskPlace, RenderInput]


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def rendered(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> RenderedBatch:
    """Three tasks built, then rendered once through the render pass."""

    root = tmp_path_factory.mktemp("render")
    built = root / "built"
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 3), built)
    inputs = {
        place: _input(benchmark, built, place)
        for place in (CLEAN, SCRIPTED, FAILED)
    }

    settings = benchmark.config.broker
    per_turn = settings.disclosures_per_turn
    failing = failed_render(
        inputs[FAILED],
        per_turn,
        (0, 0),
        [NOT_A_TURN] * (1 + settings.turn_regenerations),
    )
    # The pass renders one task at a time in batch order, so the scripts
    # follow one another in that order.
    script = [
        *passing_script(inputs[CLEAN], per_turn),
        *_rejected_then_hedged(inputs[SCRIPTED], per_turn),
        *failing * (1 + settings.session_rerenders),
    ]

    batch = Path(shutil.copytree(built, root / "batch"))
    store = root / "store"
    with in_order(script) as respond:
        summary = render_batch(
            benchmark,
            batch,
            None,
            Broker(settings),
            RecordingClient(FakeClient(respond), store),
        )

    return RenderedBatch(built, batch, store, summary, inputs)


def _input(benchmark: Benchmark, batch: Path, place: TaskPlace) -> RenderInput:
    """The task's input as the render pass builds it from the saved task."""

    return render_input(benchmark, checked_rebuild(benchmark, batch, place))


def _rejected_then_hedged(
    input: RenderInput, per_turn: int
) -> list[LlmResponse]:
    """The passing script, but the first stating turn says three replies."""

    (_, first), *_ = planned_sessions(input, per_turn)
    stating = next(
        at for at, turn in enumerate(first.turns) if turn.kind is TurnKind.STATE
    )

    def replies(place: tuple[int, int], turn: PlannedTurn) -> Sequence[str]:
        """Not a turn, then unsure, then passing; elsewhere passing alone."""

        passing = passing_reply(turn, place[1])
        if place != (0, stating):
            return [passing]

        text = passing_text(turn, place[1])
        return [NOT_A_TURN, reply_of(turn, f"I think {text}"), passing]

    return scripted(input, per_turn, replies)


def _dialogue(batch: Path, task: str) -> list[str]:
    """Each session's string in the task's dialogue twin, in order."""

    lines = (batch / task / "dialogue.jsonl").read_text().splitlines()

    return [json.loads(line) for line in lines]


def _report(batch: Path, task: str) -> Any:
    """The task's render report, as read from its JSON."""

    _, cell, index = task.split("/")

    return json.loads(
        (batch / "reports" / cell / f"{index}.render.json").read_text()
    )


def _node_ids(log: Log) -> set[NodeId]:
    """Every id the log gives an entity or a disclosure."""

    return {
        record.new_id if isinstance(record, InitEvent) else record.node_id
        for record in log.records
        if isinstance(record, InitEvent | Disclosure)
    }


def _reported(
    index: int,
    level: str,
    reason: str,
    outcome: str,
    changes: bool = False,
    enumeration: str = "RenderingFailure",
) -> dict[str, Any]:
    """A rendering record as a render report writes it."""

    return {
        "cell": CELL,
        "index": index,
        "stage": "rendering",
        "level": level,
        "reason": {"enumeration": enumeration, "value": reason},
        "outcome": outcome,
        "changes_content": changes,
    }


def _logged(
    place: TaskPlace,
    level: Level,
    reason: Enum,
    outcome: Outcome,
    changes: bool = False,
) -> RegenerationRecord[TaskPlace]:
    """A rendering record of the task's, as the regeneration log holds it."""

    return RegenerationRecord(
        task=place,
        retry=Retry(
            stage=Stage.RENDERING,
            level=level,
            reason=reason,
            outcome=outcome,
            changes_content=changes,
        ),
    )


def test_each_session_is_a_header_then_turns_of_alternating_speakers(
    rendered: RenderedBatch,
) -> None:
    for place in RENDERED:
        sessions = _dialogue(rendered.batch, TASKS[place])
        labels = []
        for said in sessions:
            header, *turns = said.split("\n")
            dated = HEADER.fullmatch(header)
            assert dated is not None, header
            labels.append(dated.group(1))
            speakers = []
            for turn in turns:
                speaker = SPEAKER.match(turn)
                assert speaker is not None, turn
                speakers.append(speaker.group(1))
            assert len(speakers) >= 2
            assert all(a != b for a, b in itertools.pairwise(speakers))
        # A session per one of the log's, in its order.
        assert tuple(labels) == SESSION_LABELS


def test_every_disclosure_is_said_in_its_sessions_text(
    rendered: RenderedBatch,
) -> None:
    for place in RENDERED:
        input = rendered.inputs[place]
        views = broker_view(input.merged_log, input.pack)
        sessions = _dialogue(rendered.batch, TASKS[place])
        for view, said in zip(views, sessions, strict=True):
            for disclosure in view.disclosures:
                if disclosure.target is not None:
                    for part in disclosure.target.anchor_parts:
                        assert part in said, (disclosure.label, part)
                else:
                    assert disclosure.said is not None
                    assert disclosure.said in said, disclosure.label


def test_no_dialogue_line_holds_a_label_a_node_id_or_a_template_marker(
    rendered: RenderedBatch,
) -> None:
    for place in RENDERED:
        ids = _node_ids(rendered.inputs[place].merged_log)
        for said in _dialogue(rendered.batch, TASKS[place]):
            for line in said.split("\n"):
                assert not LABEL.search(line), line
                assert not UNRENDERED.search(line), line
                assert not ids & set(re.findall(r"\w+", line)), line


def test_the_reports_name_the_fakes_model_and_hold_the_scripted_records(
    rendered: RenderedBatch,
) -> None:
    assert _report(rendered.batch, TASKS[CLEAN]) == {
        "render_failed": False,
        "models": [ECHO_MODEL],
        "regeneration": [],
    }
    assert _report(rendered.batch, TASKS[SCRIPTED]) == {
        "render_failed": False,
        "models": [ECHO_MODEL],
        # A retry succeeds when the reply it asks for is accepted, so only
        # the last of the turn's records does.
        "regeneration": [
            _reported(1, "turn", "malformed_turn", "failed"),
            _reported(
                1,
                "turn",
                "fact_hedged",
                "succeeded",
                enumeration="SoftFailure",
            ),
        ],
    }


def test_the_render_failed_task_has_no_dialogue_and_a_task_record(
    rendered: RenderedBatch,
) -> None:
    assert rendered.summary == RenderSummary(
        rendered=(CLEAN, SCRIPTED),
        render_failed=(FAILED,),
        skipped=(),
        unfilled=(),
    )
    assert not (rendered.batch / TASKS[FAILED] / "dialogue.jsonl").exists()
    # Under the committed caps a render gives a turn four attempts, and a
    # session gets two renders after its first.
    turns = [_reported(2, "turn", "malformed_turn", "failed")] * 4
    session = _reported(2, "session", "malformed_turn", "failed")
    assert _report(rendered.batch, TASKS[FAILED]) == {
        "render_failed": True,
        "models": [ECHO_MODEL],
        "regeneration": [
            *turns,
            session,
            *turns,
            session,
            *turns,
            _reported(2, "task", "malformed_turn", "failed", changes=True),
        ],
    }


def test_the_log_holds_each_tasks_build_records_then_its_render_records(
    rendered: RenderedBatch,
) -> None:
    built = read_regeneration_log(rendered.built).records
    malformed = RenderingFailure.MALFORMED_TURN
    turns = [_logged(FAILED, Level.TURN, malformed, Outcome.FAILED)] * 4
    session = _logged(FAILED, Level.SESSION, malformed, Outcome.FAILED)
    by_render = {
        CLEAN: [],
        SCRIPTED: [
            _logged(SCRIPTED, Level.TURN, malformed, Outcome.FAILED),
            _logged(
                SCRIPTED,
                Level.TURN,
                SoftFailure.FACT_HEDGED,
                Outcome.SUCCEEDED,
            ),
        ],
        FAILED: [
            *turns,
            session,
            *turns,
            session,
            *turns,
            _logged(
                FAILED, Level.TASK, malformed, Outcome.FAILED, changes=True
            ),
        ],
    }

    expected = [
        record
        for place, records in by_render.items()
        for record in (
            *(record for record in built if record.task == place),
            *records,
        )
    ]
    read = read_regeneration_log(rendered.batch).records
    assert read == tuple(expected)
    # Equal members of two enumerations sharing a value would pass the above.
    assert [type(record.retry.reason) for record in read] == [
        type(record.retry.reason) for record in expected
    ]


def test_a_second_pass_on_the_same_store_makes_no_call_and_the_same_bytes(
    benchmark: Benchmark, rendered: RenderedBatch, tmp_path: Path
) -> None:
    again = Path(shutil.copytree(rendered.built, tmp_path / "batch"))
    store = files(rendered.store)
    fake = FakeClient(no_call)

    render_batch(
        benchmark,
        again,
        None,
        Broker(benchmark.config.broker),
        RecordingClient(fake, rendered.store),
    )

    assert fake.calls == []
    assert files(again) == files(rendered.batch)
    assert files(rendered.store) == store
