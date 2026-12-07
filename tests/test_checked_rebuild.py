import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.checked_rebuild import (
    CheckedRebuild,
    RebuildMismatchError,
    checked_rebuild,
)
from mbench.config import BenchmarkConfig
from mbench.core.records.log import Log
from mbench.core.regeneration_log import RegenerationLog
from mbench.packs.spec import LoadedPack
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import TaskPlace, task_on
from mbench.task_builder import Task, build_task
from tests.batches import SIMPLEST, write_mixed_batch

BATCH_SEED = 7
# The mixed batch's second filled task and its directory.
PLACE = TaskPlace(SIMPLEST, 1)
TASK = "tasks/8-1-latest-0-answerable-0/1"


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
    """A copy of the built batch, for the test to edit."""

    return Path(shutil.copytree(built, tmp_path / "batch"))


def _saved_metadata(batch: Path) -> dict[str, Any]:
    """The saved task's metadata, read from its file."""

    document = json.loads((batch / TASK / "task.json").read_text())
    saved: dict[str, Any] = document["metadata"]

    return saved


def test_a_matching_task_gives_its_parameters_and_merged_log(
    benchmark: Benchmark, built: Path
) -> None:
    saved = _saved_metadata(built)
    parameters = task_on(
        SIMPLEST, saved["ended_on_scenario_seed"], saved["task_seed"]
    )
    task = build_task(benchmark, parameters, RegenerationLog(), draws=1)
    assert isinstance(task, Task)

    assert checked_rebuild(benchmark, built, PLACE) == CheckedRebuild(
        parameters=parameters, merged_log=task.challenge.merged_log
    )


def _another_anchor(document: dict[str, Any]) -> None:
    """Save the target spec with its anchor's last four digits changed."""

    for name, value in document["target_spec"]["selector"]["anchor"]["values"]:
        if name == "lastFour":
            value["payload"] = "0000"


def _other_gold_sessions(document: dict[str, Any]) -> None:
    """Save the evaluation key with the gold said in another session."""

    document["evaluation_key"]["gold_sessions"] = [5]


@pytest.mark.parametrize(
    ("edit", "field"),
    [
        (_another_anchor, "target_spec.selector"),
        (_other_gold_sessions, "evaluation_key.gold_sessions"),
    ],
)
def test_a_saved_task_edited_to_differ_is_refused_naming_the_field(
    benchmark: Benchmark,
    batch: Path,
    edit: Callable[[dict[str, Any]], None],
    field: str,
) -> None:
    path = batch / TASK / "task.json"
    document = json.loads(path.read_text())
    edit(document)
    path.write_text(json.dumps(document))

    with pytest.raises(RebuildMismatchError) as raised:
        checked_rebuild(benchmark, batch, PLACE)

    assert str(raised.value) == (
        f"the rebuild differs from the saved task in {field}"
    )


def _refusing_every_task(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """Construction, now finding no candidate for any task."""

    return NoCandidateLeft(
        construct_challenge(base, pack, config, spec, task_seed).report
    )


def test_a_saved_task_that_no_longer_builds_is_refused_saying_so(
    benchmark: Benchmark, built: Path
) -> None:
    with pytest.raises(RebuildMismatchError) as raised:
        checked_rebuild(
            benchmark, built, PLACE, construction=_refusing_every_task
        )

    assert str(raised.value) == "the saved task no longer builds"
