import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.core.regeneration_log import RegenerationLog
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.values import LastFour, MonetaryAmount
from mbench.packs.spec import LoadedPack
from mbench.saved_task import read_task, value_form, value_of, write_task
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import task_on, task_parameters
from mbench.task_builder import Task, UnfilledTask, build_task

BATCH_SEED = 7

# The simplest cell: one version, asked with no time, no lures, no hop.
SIMPLEST = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=1,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    ),
)


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def task(benchmark: Benchmark) -> Task:
    """The simplest cell's task of index 1 in the batch."""

    return _built(
        build_task(
            benchmark,
            task_parameters(BATCH_SEED, SIMPLEST, 1),
            RegenerationLog(),
        )
    )


def _built(outcome: Task | UnfilledTask) -> Task:
    """The task, which the test needs filled."""

    assert isinstance(outcome, Task)

    return outcome


def test_a_task_is_saved_under_its_cells_levels_and_its_index(
    task: Task, tmp_path: Path
) -> None:
    write_task(tmp_path, BATCH_SEED, 1, task)

    assert (
        tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "1" / "task.json"
    ).is_file()


def test_a_saved_task_holds_its_metadata_target_spec_and_key(
    task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    saved = json.loads(path.read_text())

    assert list(saved) == ["metadata", "target_spec", "evaluation_key"]
    assert saved["metadata"] == {
        "cell": {
            "num_sessions": 8,
            "versions": 1,
            "mode": "latest",
            "lures": 0,
            "status": "answerable",
            "hops": 0,
        },
        "index": 1,
        "batch_seed": 7,
        "task_seed": 15775953905259311380,
        "first_scenario_seed": 15451992100394144891,
        "ended_on_scenario_seed": 15451992100394144891,
        "backbone_draws": 1,
    }


def test_a_saved_task_reads_back_equal(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    write_task(tmp_path, BATCH_SEED, 1, task)

    saved = read_task(benchmark, tmp_path, SIMPLEST, 1)

    assert saved.metadata.parameters == task.parameters
    assert saved.target_spec == task.challenge.target_spec
    assert saved.evaluation_key == task.challenge.evaluation_key
    assert saved.evaluation_key.gold == MonetaryAmount(Decimal("0.00"))


def test_a_mapping_keyed_by_other_than_id_is_written_as_pairs(
    task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    anchor = json.loads(path.read_text())["target_spec"]["selector"]["anchor"]

    assert anchor["values"] == [
        ["kind", {"class": "deposit_kind", "payload": "checking"}],
        ["lastFour", {"class": "last_four", "payload": "9552"}],
    ]


def test_a_saved_task_rebuilds_in_one_draw_on_the_seed_it_ended_on(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    calls = 0

    def refusing_the_first(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, finding no candidate on the first backbone."""

        nonlocal calls
        calls += 1
        outcome = construct_challenge(base, pack, config, spec, task_seed)
        if calls == 1:
            return NoCandidateLeft(outcome.report)

        return outcome

    parameters = task_parameters(BATCH_SEED, SIMPLEST, 0)
    redrawn = _built(
        build_task(
            benchmark,
            parameters,
            RegenerationLog(),
            construction=refusing_the_first,
        )
    )
    write_task(tmp_path, BATCH_SEED, 0, redrawn)

    metadata = read_task(benchmark, tmp_path, SIMPLEST, 0).metadata
    rebuilt = _built(
        build_task(
            benchmark,
            task_on(
                SIMPLEST, metadata.ended_on_scenario_seed, metadata.task_seed
            ),
            RegenerationLog(),
            draws=1,
        )
    )

    assert metadata.backbone_draws == 2
    assert metadata.ended_on_scenario_seed != parameters.key.seed
    assert rebuilt.challenge.evaluation_key == redrawn.challenge.evaluation_key


@pytest.mark.parametrize(
    ("value", "form"),
    [
        (
            MonetaryAmount(Decimal("26.40")),
            {"class": "monetary_amount", "payload": "26.40"},
        ),
        (LastFour("0471"), {"class": "last_four", "payload": "0471"}),
    ],
)
def test_a_value_is_written_as_its_class_tag_and_payload_string(
    benchmark: Benchmark, value: ValueClass, form: dict[str, str]
) -> None:
    assert value_form(value) == form
    assert value_of(form, benchmark.pack.value_classes) == value


def test_a_value_is_read_through_the_loaded_packs_class_of_its_tag(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    assert isinstance(task.challenge.evaluation_key.gold, MonetaryAmount)
    write_task(tmp_path, BATCH_SEED, 1, task)
    # A pack whose class of the gold's tag is another than the one written.
    classes = {**benchmark.pack.value_classes, "monetary_amount": _StandIn}
    pack = cast(LoadedPack, SimpleNamespace(value_classes=classes))

    saved = read_task(replace(benchmark, pack=pack), tmp_path, SIMPLEST, 1)

    assert isinstance(saved.evaluation_key.gold, _StandIn)


def test_a_task_written_twice_gives_the_same_bytes(
    task: Task, tmp_path: Path
) -> None:
    first = write_task(tmp_path / "first", BATCH_SEED, 1, task).read_bytes()
    second = write_task(tmp_path / "second", BATCH_SEED, 1, task).read_bytes()

    assert first == second
    assert first.endswith(b"}\n")
    assert str(tmp_path).encode() not in first


def test_a_writer_failing_part_way_leaves_no_task_file(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def half_then_fail(path: Path, data: str, **_: object) -> int:
        """Write half the text, as a full disk would, then fail."""

        with path.open("w") as file:
            file.write(data[: len(data) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half_then_fail)

    with pytest.raises(OSError, match="disk full"):
        write_task(tmp_path, BATCH_SEED, 1, task)

    assert list(tmp_path.rglob("task.json")) == []


class _StandIn:
    """A class a pack's table could give a tag instead of the written one."""

    def __init__(self, payload: str) -> None:
        """Keep the payload."""

        self.payload = payload
