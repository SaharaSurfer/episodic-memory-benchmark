import json
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from mbench.batch_directory import (
    ListedTask,
    SavedTaskError,
    list_batch,
    read_regeneration_log,
    read_task,
)
from mbench.build_pass import BuildSummary, CompleteAlready, write_batch
from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.core.regeneration_log import RegenerationRecord, Stage
from mbench.packs.spec import LoadedPack
from mbench.pass_run import (
    BatchRefusedError,
    PassStoppedError,
    TaskFailedError,
)
from mbench.questions.formulation import formulate
from mbench.saved_task import (
    SavedTask,
    UnfilledSavedTask,
)
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import (
    BatchParameters,
    TaskPlace,
)
from mbench.task_builder import (
    ChallengeConstruction,
    Task,
    TaskBuilder,
    UnfilledTask,
    build_batch,
)
from tests.batches import (
    ABSENT,
    CONFLICTING,
    DATED_HOP_LURES,
    REFUSED,
    SIMPLEST,
    write_mixed_batch,
)
from tests.directory import files, holding
from tests.redone import (
    REDONE,
    REDONE_TASK,
    REGENERATION_LOG,
    Redone,
    redo_build,
    render_files,
)

BATCH_SEED = 7


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


def _built(outcome: Task | UnfilledTask) -> Task:
    """The task, which the test needs filled."""

    assert isinstance(outcome, Task)

    return outcome


def _filled(saved: SavedTask | UnfilledSavedTask) -> SavedTask:
    """The saved task, which the test needs filled."""

    assert isinstance(saved, SavedTask)

    return saved


@dataclass(frozen=True)
class Written:
    """A batch written in one go, and what its build said it did."""

    out: Path
    summary: BuildSummary | CompleteAlready


@pytest.fixture(scope="module")
def written(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Written:
    """A written batch of a filled cell and an unfilled one, two tasks each."""

    out = tmp_path_factory.mktemp("batch") / "out"
    summary = write_mixed_batch(benchmark, out, BATCH_SEED)

    return Written(out, summary)


@pytest.fixture(scope="module")
def batch(written: Written) -> Path:
    """The written batch's directory."""

    return written.out


def test_a_builds_summary_gives_the_tasks_built_and_the_unfilled_ones(
    benchmark: Benchmark, written: Written
) -> None:
    listing = list_batch(benchmark, written.out)

    assert written.summary == BuildSummary(
        built=(
            TaskPlace(SIMPLEST, 0),
            TaskPlace(SIMPLEST, 1),
            TaskPlace(REFUSED, 0),
            TaskPlace(REFUSED, 1),
        ),
        skipped=(),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
    )
    # The counts the build command prints, as the directory lists them.
    assert len(listing.tasks) == 4
    assert sum(not task.filled for task in listing.tasks) == 2


def test_a_batch_is_marked_partial_until_its_last_task_is_written(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    markers: list[tuple[bool, bool]] = []

    def watching(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, noting which marker the batch has as it builds."""

        markers.append(
            (
                (tmp_path / "batch.partial.json").exists(),
                (tmp_path / "batch.json").exists(),
            )
        )

        return construct_challenge(base, pack, config, spec, task_seed)

    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST,), 2),
        tmp_path,
        builder=TaskBuilder(construction=watching),
    )

    assert markers == [(True, False), (True, False)]
    assert (tmp_path / "batch.json").is_file()
    assert not (tmp_path / "batch.partial.json").exists()


def _never_built(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> NoCandidateLeft:
    """Construction that a refused batch must never reach."""

    raise AssertionError("a refused batch built a task")


@pytest.mark.parametrize(
    "held", ["notes.txt", ".hidden", "tasks/", "batch.partial.json"]
)
def test_a_directory_holding_anything_is_refused_before_writing(
    benchmark: Benchmark, tmp_path: Path, held: str
) -> None:
    holding(tmp_path, held)
    before = sorted(tmp_path.rglob("*"))

    with pytest.raises(BatchRefusedError, match=f"{tmp_path}: holds files"):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            tmp_path,
            builder=TaskBuilder(construction=_never_built),
        )

    assert sorted(tmp_path.rglob("*")) == before


def test_a_file_is_refused_as_a_batch_directory(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.write_text("mine")

    with pytest.raises(BatchRefusedError, match=f"{out}: is no directory"):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            out,
            builder=TaskBuilder(construction=_never_built),
        )

    assert out.read_text() == "mine"


def test_an_out_directory_under_a_file_is_refused_naming_it(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    blocker = tmp_path / "a_file"
    blocker.write_text("mine")
    out = blocker / "batch"

    with pytest.raises(BatchRefusedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            out,
            builder=TaskBuilder(construction=_never_built),
        )

    assert str(raised.value) == f"{out}: Not a directory"
    assert files(tmp_path) == {"a_file": b"mine"}


@pytest.mark.parametrize("exists", [True, False])
def test_an_empty_or_missing_directory_takes_a_batch(
    benchmark: Benchmark, tmp_path: Path, exists: bool
) -> None:
    out = tmp_path / "a" / "out"
    if exists:
        out.mkdir(parents=True)

    # No task, so the test builds none.
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 0), out)

    assert files(out) == {
        "batch.json": (
            b'{\n  "batch_seed": 7,\n  "cells": [\n    {\n'
            b'      "num_sessions": 8,\n      "versions": 1,\n'
            b'      "mode": "latest",\n      "lures": 0,\n'
            b'      "status": "answerable",\n      "hops": 0\n    }\n'
            b'  ],\n  "tasks_per_cell": 0\n}\n'
        ),
        "reports/regeneration_log.jsonl": b"",
    }


def test_a_failing_graph_serialization_stops_the_batch_naming_its_task(
    benchmark: Benchmark, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_: object) -> object:
        """Graph serialization, raising as a session with no date makes it."""

        raise ValueError("session 3 has no date")

    monkeypatch.setattr("mbench.batch_directory.graph_twin", failing)

    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 2), tmp_path
        )

    assert raised.value.place == TaskPlace(SIMPLEST, 0)
    assert "ValueError: session 3 has no date" in str(raised.value)
    task = tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "0"
    # Written after the task file and before the marker.
    assert (task / "task.json").is_file()
    assert not (task / "graph.jsonl").exists()
    assert not (task / ".build.done").exists()


def test_a_task_whose_writer_failed_part_way_is_built_by_a_resume(
    benchmark: Benchmark, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = BatchParameters(BATCH_SEED, (SIMPLEST,), 2)
    out, whole = tmp_path / "out", tmp_path / "whole"
    write_text = Path.write_text

    def failing_on_the_second_question(
        path: Path, data: str, **kwargs: Any
    ) -> int:
        """Write every file as usual but the second task's question."""

        if path.name.startswith("question.json") and path.parent.name == "1":
            raise OSError("disk full")
        return write_text(path, data, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "write_text", failing_on_the_second_question)
        with pytest.raises(TaskFailedError, match="OSError: disk full"):
            write_batch(benchmark, batch, out)
    # Its task file and graph twin are written, its marker isn't.
    second = out / "tasks" / "8-1-latest-0-answerable-0" / "1"
    assert (second / "task.json").is_file()
    assert (second / "graph.jsonl").is_file()
    assert not (second / ".build.done").exists()

    summary = write_batch(benchmark, batch, out, resume=True)
    write_batch(benchmark, batch, whole)

    assert summary == BuildSummary(
        built=(TaskPlace(SIMPLEST, 1),),
        skipped=(TaskPlace(SIMPLEST, 0),),
        unfilled=(),
    )
    assert files(out) == files(whole)


# A cell that builds after SIMPLEST, so a batch of the two has a third task.
TWO_VERSIONS = Cell(num_sessions=8, spec=replace(SIMPLEST.spec, versions=2))


@dataclass(frozen=True)
class Stopped:
    """A batch stopped by a task that raised, and what it built."""

    out: Path
    error: TaskFailedError
    # The task seeds construction was called with, the first of each kept.
    built: tuple[int, ...]


@pytest.fixture(scope="module")
def stopped(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Stopped:
    """A batch of two cells, two tasks each, stopped on its third task."""

    out = tmp_path_factory.mktemp("stopped")
    built: list[int] = []

    def failing_on_the_third(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, failing on the batch's third task."""

        # Counted by task, since a task may call construction once a draw.
        if task_seed not in built:
            built.append(task_seed)
        if len(built) == 3:
            raise RuntimeError("construction failed")

        return construct_challenge(base, pack, config, spec, task_seed)

    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
            out,
            builder=TaskBuilder(construction=failing_on_the_third),
        )

    return Stopped(out, raised.value, tuple(built))


def test_a_task_that_raises_stops_the_batch_naming_its_cell_and_index(
    stopped: Stopped,
) -> None:
    assert stopped.error.place == TaskPlace(TWO_VERSIONS, 0)
    assert "8-2-latest-0-answerable-0" in str(stopped.error)
    assert "index 0" in str(stopped.error)
    assert "RuntimeError: construction failed" in str(stopped.error)
    assert isinstance(stopped.error.__cause__, RuntimeError)


def test_the_tasks_before_a_failed_one_read_back_whole(
    benchmark: Benchmark, stopped: Stopped
) -> None:
    for index in range(2):
        saved = read_task(benchmark, stopped.out, TaskPlace(SIMPLEST, index))
        assert isinstance(saved, SavedTask)

    listing = list_batch(benchmark, stopped.out)
    assert not listing.complete
    assert listing.tasks == (
        ListedTask(TaskPlace(SIMPLEST, 0), filled=True),
        ListedTask(TaskPlace(SIMPLEST, 1), filled=True),
    )
    assert not (stopped.out / "batch.json").exists()
    assert not (stopped.out / "reports" / "regeneration_log.jsonl").exists()


def test_no_task_after_a_failed_one_is_built(stopped: Stopped) -> None:
    assert len(stopped.built) == 3


def test_a_temporary_task_file_is_neither_listed_nor_read(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    # A copy, so the module's stopped batch stays as the batch left it.
    copy = tmp_path / "batch"
    shutil.copytree(stopped.out, copy)
    # What a task interrupted while its file was written leaves: a whole
    # document under the temporary name only.
    whole = copy / "tasks" / "8-1-latest-0-answerable-0" / "0" / "task.json"
    failed = copy / "tasks" / "8-2-latest-0-answerable-0" / "0"
    failed.mkdir(parents=True)
    shutil.copy(whole, failed / "task.json.tmp")

    listing = list_batch(benchmark, copy)

    assert [(task.place.cell, task.place.index) for task in listing.tasks] == [
        (SIMPLEST, 0),
        (SIMPLEST, 1),
    ]
    with pytest.raises(SavedTaskError, match=r"0/task\.json: No such file"):
        read_task(benchmark, copy, TaskPlace(TWO_VERSIONS, 0))


def test_a_task_without_its_build_marker_is_not_listed(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    # A copy, so the module's stopped batch stays as the batch left it.
    copy = tmp_path / "batch"
    shutil.copytree(stopped.out, copy)
    # What a task stopped between its task file and its marker leaves.
    (
        copy / "tasks" / "8-1-latest-0-answerable-0" / "1" / ".build.done"
    ).unlink()

    listing = list_batch(benchmark, copy)

    assert listing.tasks == (ListedTask(TaskPlace(SIMPLEST, 0), filled=True),)


@dataclass(frozen=True)
class Resumed:
    """A stopped batch resumed with the real construction, and what it built."""

    out: Path
    summary: BuildSummary | CompleteAlready
    # The task seeds construction was called with, the first of each kept.
    built: tuple[int, ...]


def _recording(built: list[int]) -> ChallengeConstruction:
    """The real construction, recording the task seed of each task it builds."""

    def construction(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """The real construction, after noting the task."""

        if task_seed not in built:
            built.append(task_seed)

        return construct_challenge(base, pack, config, spec, task_seed)

    return construction


@pytest.fixture(scope="module")
def resumed(
    stopped: Stopped,
    benchmark: Benchmark,
    tmp_path_factory: pytest.TempPathFactory,
) -> Resumed:
    """The stopped batch, its second task without its marker, resumed."""

    out = tmp_path_factory.mktemp("resumed") / "batch"
    shutil.copytree(stopped.out, out)
    # A task stopped between its task file and its marker, with a graph twin
    # and a question the resume writes over.
    stopped_task = out / "tasks" / "8-1-latest-0-answerable-0" / "1"
    (stopped_task / ".build.done").unlink()
    (stopped_task / "graph.jsonl").write_text('{"id": "S-01"}\n')
    (stopped_task / "question.json").write_text('{"question": "?"}\n')
    # A temporary file no task of the resume writes again, so only the
    # resume's clearing removes it.
    finished = out / "tasks" / "8-1-latest-0-answerable-0" / "0"
    (finished / "task.json.tmp").write_text('{"metadata": ')
    (finished / "graph.jsonl.tmp").write_text('{"id": ')
    (finished / "question.json.tmp").write_text('{"question": ')
    (finished / ".build.done.tmp").write_text("")
    # A file of the user's that shares the temporary suffix, which stays.
    (out / "notes.tmp").write_text("mine")
    built: list[int] = []

    summary = write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
        out,
        builder=TaskBuilder(construction=_recording(built)),
        resume=True,
    )

    return Resumed(out, summary, tuple(built))


def test_a_resumed_batch_equals_one_built_in_one_go(
    benchmark: Benchmark, resumed: Resumed, tmp_path: Path
) -> None:
    whole = tmp_path / "whole"
    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
        whole,
    )

    assert resumed.summary == BuildSummary(
        built=(
            TaskPlace(SIMPLEST, 1),
            TaskPlace(TWO_VERSIONS, 0),
            TaskPlace(TWO_VERSIONS, 1),
        ),
        skipped=(TaskPlace(SIMPLEST, 0),),
        unfilled=(),
    )
    # Every file, so the leftover temporary file is gone too.
    assert files(resumed.out) == {**files(whole), "notes.tmp": b"mine"}
    assert len(files(whole)) == 22


def test_a_resume_builds_only_the_tasks_without_a_build_marker(
    resumed: Resumed,
) -> None:
    # The first task is skipped; the second had its task file, not its marker.
    # The task seeds of the first cell's second task and the second cell's
    # two.
    assert resumed.built == (
        15775953905259311380,
        7536093356517306869,
        16225576371060592486,
    )


@pytest.mark.parametrize(
    ("cells", "tasks_per_cell", "seed", "differs"),
    [
        (
            [SIMPLEST, TWO_VERSIONS],
            2,
            8,
            "its seed is 7, not 8",
        ),
        (
            [SIMPLEST],
            2,
            BATCH_SEED,
            "its cells are 8-1-latest-0-answerable-0,"
            " 8-2-latest-0-answerable-0, not 8-1-latest-0-answerable-0",
        ),
        (
            [SIMPLEST, TWO_VERSIONS],
            3,
            BATCH_SEED,
            "its tasks per cell are 2, not 3",
        ),
        (
            [TWO_VERSIONS, SIMPLEST],
            1,
            9,
            "its seed is 7, not 9; its cells are 8-1-latest-0-answerable-0,"
            " 8-2-latest-0-answerable-0, not 8-2-latest-0-answerable-0,"
            " 8-1-latest-0-answerable-0; its tasks per cell are 2, not 1",
        ),
    ],
    ids=["seed", "cells", "tasks", "all"],
)
def test_a_resume_of_another_batch_is_refused_saying_what_differs(
    benchmark: Benchmark,
    stopped: Stopped,
    tmp_path: Path,
    cells: list[Cell],
    tasks_per_cell: int,
    seed: int,
    differs: str,
) -> None:
    out = tmp_path / "batch"
    shutil.copytree(stopped.out, out)
    (out / "reports" / "left.json.tmp").write_text("{")
    before = files(out)

    with pytest.raises(BatchRefusedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(seed, tuple(cells), tasks_per_cell),
            out,
            builder=TaskBuilder(construction=_never_built),
            resume=True,
        )

    assert str(raised.value) == f"{out}: holds another batch: {differs}"
    assert files(out) == before


@pytest.mark.parametrize("contents", [None, [], ["notes.txt"], ["tasks/"]])
def test_a_resume_of_a_directory_with_no_batch_is_refused(
    benchmark: Benchmark, tmp_path: Path, contents: list[str] | None
) -> None:
    out = tmp_path / "out"
    if contents is not None:
        out.mkdir()
        for name in contents:
            holding(out, name)
    before = sorted(tmp_path.rglob("*"))

    with pytest.raises(
        BatchRefusedError, match=f"{out}: holds no batch to resume"
    ):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            out,
            builder=TaskBuilder(construction=_never_built),
            resume=True,
        )

    assert sorted(tmp_path.rglob("*")) == before


def test_a_resume_of_a_batch_file_that_is_not_json_is_refused_by_name(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    out = tmp_path / "batch"
    shutil.copytree(stopped.out, out)
    (out / "batch.partial.json").write_text("{")
    (out / "reports" / "left.json.tmp").write_text("{")
    before = files(out)

    with pytest.raises(BatchRefusedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
            out,
            builder=TaskBuilder(construction=_never_built),
            resume=True,
        )

    assert str(raised.value).startswith(
        f"{out / 'batch.partial.json'}: not JSON: "
    )
    assert files(out) == before


def test_a_missing_build_report_fails_the_logs_rebuild_after_a_build(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    out = Path(shutil.copytree(stopped.out, tmp_path / "batch"))
    missing = out / "reports" / "8-1-latest-0-answerable-0" / "0.json"
    missing.unlink()

    with pytest.raises(PassStoppedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
            out,
            resume=True,
        )

    # Not a refusal: every task is built by then.
    assert type(raised.value) is PassStoppedError
    assert str(raised.value) == f"{missing}: No such file or directory"
    assert not (out / "batch.json").exists()


def test_a_resume_of_a_complete_batch_changes_nothing_and_says_so(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    out = Path(shutil.copytree(batch, tmp_path / "batch"))
    # Set back far, so a file written again shows even within a clock tick.
    for path in out.rglob("*"):
        if path.is_file():
            os.utime(path, ns=(0, 0))
    before = files(out)

    result = write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
        out,
        builder=TaskBuilder(construction=_never_built),
        resume=True,
    )

    assert result == CompleteAlready()
    assert files(out) == before
    assert all(
        path.stat().st_mtime_ns == 0
        for path in out.rglob("*")
        if path.is_file()
    )


# A filled task and an unfilled one of the mixed batch, by directory.
REDONE_FILLED = "tasks/8-1-latest-0-answerable-0/1"
REDONE_UNFILLED = "tasks/8-2-latest-0-answerable-0/0"


def _failing(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> NoCandidateLeft:
    """Construction that fails on every task it is asked to build."""

    raise RuntimeError("construction failed")


@pytest.fixture
def unmarked(batch: Path, tmp_path: Path) -> Path:
    """A copy of the complete batch, a filled task's build marker deleted."""

    out = Path(shutil.copytree(batch, tmp_path / "batch"))
    (out / REDONE_FILLED / ".build.done").unlink()

    return out


def test_a_deleted_build_marker_has_a_resume_build_its_task_again(
    benchmark: Benchmark, batch: Path, unmarked: Path
) -> None:
    (unmarked / REDONE_UNFILLED / ".build.done").unlink()
    # Written over, so only a build of the task again gives its files back.
    (unmarked / REDONE_FILLED / "graph.jsonl").write_text('{"id": "S-01"}\n')
    (unmarked / REDONE_FILLED / "question.json").write_text("{}\n")
    (unmarked / REDONE_UNFILLED / "task.json").write_text("{}\n")

    summary = write_mixed_batch(benchmark, unmarked, BATCH_SEED, resume=True)

    # The skipped unfilled task is read as such, beside the one built again.
    assert summary == BuildSummary(
        built=(TaskPlace(SIMPLEST, 1), TaskPlace(REFUSED, 0)),
        skipped=(TaskPlace(SIMPLEST, 0), TaskPlace(REFUSED, 1)),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
    )
    # The batch file whole again and the partial one gone, as the first
    # build left them.
    assert files(unmarked) == files(batch)


def test_a_reopened_batch_whose_build_fails_stays_partial_until_resumed(
    benchmark: Benchmark, batch: Path, unmarked: Path
) -> None:
    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
            unmarked,
            builder=TaskBuilder(construction=_failing),
            resume=True,
        )

    assert raised.value.place == TaskPlace(SIMPLEST, 1)
    assert (unmarked / "batch.partial.json").is_file()
    assert not (unmarked / "batch.json").exists()

    write_mixed_batch(benchmark, unmarked, BATCH_SEED, resume=True)

    assert files(unmarked) == files(batch)


def test_a_resume_with_every_marker_but_no_whole_batch_file_closes_it(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    out = Path(shutil.copytree(batch, tmp_path / "batch"))
    # A build stopped after its last marker, before the batch was closed.
    (out / "batch.json").rename(out / "batch.partial.json")

    result = write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
        out,
        builder=TaskBuilder(construction=_never_built),
        resume=True,
    )

    assert result == BuildSummary(
        built=(),
        skipped=(
            TaskPlace(SIMPLEST, 0),
            TaskPlace(SIMPLEST, 1),
            TaskPlace(REFUSED, 0),
            TaskPlace(REFUSED, 1),
        ),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
    )
    assert files(out) == files(batch)


def test_a_resume_of_another_batch_leaves_a_complete_one_unopened(
    benchmark: Benchmark, unmarked: Path
) -> None:
    before = files(unmarked)

    with pytest.raises(BatchRefusedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(8, (SIMPLEST, REFUSED), 2),
            unmarked,
            builder=TaskBuilder(construction=_never_built),
            resume=True,
        )

    assert str(raised.value) == (
        f"{unmarked}: holds another batch: its seed is 7, not 8"
    )
    # The batch file still whole, under its own name.
    assert files(unmarked) == before


@pytest.fixture
def redone(benchmark: Benchmark, batch: Path, tmp_path: Path) -> Redone:
    """The batch rendered with retries, then its first task's build redone."""

    copy = Path(shutil.copytree(batch, tmp_path / "batch"))

    return redo_build(benchmark, copy, BATCH_SEED, tmp_path / "store")


def test_a_redone_build_removes_its_tasks_render_and_no_other_file(
    redone: Redone,
) -> None:
    removed = render_files(REDONE_TASK)
    # Each was there before the build was redone.
    assert removed <= set(redone.rendered)

    after = files(redone.batch)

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

        return record.task == REDONE and record.retry.stage == Stage.RENDERING

    # The retrying stub logged one for it, so there was one to remove.
    assert any(map(rendering_of_the_redone, redone.rendered_log))

    assert read_regeneration_log(redone.batch).records == tuple(
        record
        for record in redone.rendered_log
        if not rendering_of_the_redone(record)
    )


# Cells of every status, one dated through a hop with lures, so the tasks
# fill every field and log retries for the regeneration log; the first task
# of the conflicting cell and the absent one each redraw.
SEVERAL_CELLS = (SIMPLEST, DATED_HOP_LURES, CONFLICTING[0], ABSENT[0])

# A cell no tier mix of the committed config splits, so its every task
# raises as its backbone is drawn, in a worker as in one process.
UNSPLIT = Cell(num_sessions=10, spec=SIMPLEST.spec)


@pytest.fixture(scope="module")
def in_one_job(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A batch of several cells, one task each, built in one job."""

    out = tmp_path_factory.mktemp("one_job") / "batch"
    write_batch(benchmark, BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1), out)

    return out


@pytest.fixture(scope="module")
def in_four_jobs(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The same batch, built in four jobs."""

    out = tmp_path_factory.mktemp("four_jobs") / "batch"
    write_batch(
        benchmark, BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1), out, jobs=4
    )

    return out


def test_a_batch_built_in_one_job_or_four_is_the_same_bytes(
    in_one_job: Path, in_four_jobs: Path
) -> None:
    assert files(in_four_jobs) == files(in_one_job)
    # Every task, its graph twin, its question, its marker and its report,
    # the regeneration log and the batch file.
    assert len(files(in_one_job)) == 22


def test_a_batch_built_in_several_jobs_reads_back_equal_to_one_in_memory(
    benchmark: Benchmark, in_four_jobs: Path
) -> None:
    built, regeneration_log = build_batch(
        benchmark, BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1)
    )

    for task in map(_built, built):
        saved = _filled(
            read_task(
                benchmark, in_four_jobs, TaskPlace(task.parameters.cell, 0)
            )
        )
        assert saved.metadata.full_rebuild.parameters == task.parameters
        assert saved.target_spec == task.challenge.target_spec
        assert saved.evaluation_key == task.challenge.evaluation_key
    read = read_regeneration_log(in_four_jobs).records
    assert [(record.task.cell, record.retry.reason) for record in read] == [
        (record.task.cell, record.retry.reason)
        for record in regeneration_log.records
    ]
    assert list_batch(benchmark, in_four_jobs).complete


@dataclass(frozen=True)
class StoppedInJobs:
    """A batch built in two jobs and stopped by a task that raised."""

    out: Path
    error: TaskFailedError


@pytest.fixture(scope="module")
def stopped_in_jobs(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> StoppedInJobs:
    """A batch of a good cell, the unsplit one and another, in two jobs."""

    out = tmp_path_factory.mktemp("stopped_in_jobs") / "batch"

    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, UNSPLIT, TWO_VERSIONS), 2),
            out,
            jobs=2,
        )

    return StoppedInJobs(out, raised.value)


def test_a_saved_question_is_the_one_formulated_from_the_task_read_back(
    benchmark: Benchmark, in_four_jobs: Path
) -> None:
    # A latest, a dated, a conflicting and an absent task, in the batch's
    # order.
    cells = (
        "8-1-latest-0-answerable-0",
        "8-4-dated-2-answerable-1",
        "8-1-latest-0-conflicting-0",
        "8-4-dated-2-absent-1",
    )
    places = BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1).tasks()

    for (place, _), cell in zip(places, cells, strict=True):
        saved = _filled(read_task(benchmark, in_four_jobs, place))
        formulated = formulate(saved.target_spec, benchmark.pack)
        asked = saved.evaluation_key.asked
        path = in_four_jobs / "tasks" / cell / "0" / "question.json"

        assert json.loads(path.read_text()) == {
            "question": formulated.question,
            "asked": {"type": asked.type, "relation": asked.relation},
        }


def test_a_task_failing_in_a_job_stops_the_batch_naming_it(
    stopped_in_jobs: StoppedInJobs,
) -> None:
    # The first in the batch's order of the tasks that failed.
    assert stopped_in_jobs.error.place == TaskPlace(UNSPLIT, 0)
    assert str(stopped_in_jobs.error).startswith(
        "task 10-1-latest-0-answerable-0 index 0: ValueError: num_sessions 10"
    )


def test_the_tasks_running_beside_a_failed_one_finish_whole(
    benchmark: Benchmark, stopped_in_jobs: StoppedInJobs
) -> None:
    out = stopped_in_jobs.out

    # Both run before the unsplit cell's, and each finishes, whichever was
    # still running when it failed; no temporary file is left.
    for index in range(2):
        assert isinstance(
            read_task(benchmark, out, TaskPlace(SIMPLEST, index)), SavedTask
        )
    assert not [path for path in out.rglob("*.tmp")]
    assert not (out / "batch.json").exists()


def test_no_task_starts_after_one_fails_in_a_job(
    stopped_in_jobs: StoppedInJobs,
) -> None:
    # A job is freed by the good cell's tasks only for the unsplit cell's,
    # and the first of those to fail stops the batch, so the cell after it
    # never starts, however the two jobs' tasks interleave.
    for tree in ("tasks", "reports"):
        after = stopped_in_jobs.out / tree / "8-2-latest-0-answerable-0"
        assert not after.exists()
