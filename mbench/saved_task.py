import json
import multiprocessing
import os
import signal
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    wait,
)
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from enum import Enum, auto
from pathlib import Path
from typing import cast

from mbench.challenge.construction import (
    DecoyFailure,
    EvaluationKey,
    FarHolderFailure,
    LureUpdateFailure,
    NearEditFailure,
    PlacementRefusal,
    TargetFailure,
    TargetSpec,
    construct_challenge,
)
from mbench.config import CELL_AXES, BenchmarkConfig, Cell
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Stage,
)
from mbench.questions.formulation import formulate
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.graph_twin import graph_twin
from mbench.startup import Benchmark, reload_benchmark
from mbench.task import (
    BatchParameters,
    TaskParameters,
    TaskPlace,
    task_on,
)
from mbench.task_builder import (
    ChallengeConstruction,
    RedrawReason,
    ScenarioGeneration,
    Task,
    UnfilledTask,
    build_task,
    generate_backbone,
)
from mbench.written_form import FormError, Json, read_form, written_form

_TASK_FILE = "task.json"
# A filled task's graph twin, one block per line; an unfilled task has none.
_GRAPH_FILE = "graph.jsonl"
# A filled task's question and the pair it asks; an unfilled task has none.
_QUESTION_FILE = "question.json"
# Written empty once the build pass has written the task's every file, so a
# task whose directory lacks it is built again.
_BUILD_DONE = ".build.done"
# A batch is opened by its partial file, renamed to the whole one when its
# last task is written, so a batch without the whole one is incomplete.
_BATCH_FILE = "batch.json"
_PARTIAL_BATCH_FILE = "batch.partial.json"
# A file is written under its name with this suffix and then renamed, so a
# file under its own name is whole.
_TEMPORARY = ".tmp"
_REGENERATION_LOG = "reports/regeneration_log.jsonl"
# The field of a task's file a filled task and an unfilled one hold apart.
_ENDED_ON = "metadata.ended_on_scenario_seed"

# Every enumeration a stage logs its reasons in, by the name a record on
# disk gives it: two may share a value, such as a placement's and a decoy's
# `anchor_too_close`, so a reason is read by both, never its value alone.
_REASONS: Mapping[str, type[Enum]] = {
    reasons.__name__: reasons
    for reasons in (
        PlacementRefusal,
        NearEditFailure,
        FarHolderFailure,
        LureUpdateFailure,
        DecoyFailure,
        TargetFailure,
        RedrawReason,
        RenderingFailure,
    )
}


class SavedTaskError(ValueError):
    """A saved task that can't be read as one; names the file and field."""


class BatchRefusedError(ValueError):
    """A batch that can't be written to its directory; names the directory."""


class RebuildWay(Enum):
    """How a saved task is rebuilt, which decides what it is compared on."""

    # One draw on the backbone the task ended on: its redraws are skipped.
    QUICK = auto()
    # From the first backbone, redrawing as the batch did, up to as many
    # draws as it took: the metadata is compared too.
    FULL = auto()


@dataclass(frozen=True)
class Rebuild:
    """A way to rebuild a saved task: what to build, in up to how many draws."""

    way: RebuildWay
    parameters: TaskParameters
    draws: int


@dataclass(frozen=True)
class Metadata:
    """What identifies a saved task and rebuilds it."""

    cell: Cell
    # The task's index in its cell, from 0.
    index: int
    batch_seed: int
    task_seed: int
    # The scenario seed of the task's first backbone draw.
    first_scenario_seed: int
    # The scenario seed of its last draw, the backbone it was built on, so
    # one draw on it rebuilds the task without its redraws; None if no
    # backbone took the task.
    ended_on_scenario_seed: int | None
    # For an unfilled task, the cap it reached.
    backbone_draws: int

    @property
    def quick_rebuild(self) -> Rebuild:
        """One draw on the backbone the task ended on; a filled task's only."""

        if self.ended_on_scenario_seed is None:
            raise ValueError(
                "no quick rebuild: no backbone took the task, so it ended on"
                " none"
            )

        return Rebuild(
            RebuildWay.QUICK,
            task_on(self.cell, self.ended_on_scenario_seed, self.task_seed),
            1,
        )

    @property
    def full_rebuild(self) -> Rebuild:
        """From the first backbone, in up to as many draws as the task took."""

        # The saved draws, not the config's cap, so the way follows from the
        # metadata alone, and a task that now needs more draws differs.
        return Rebuild(
            RebuildWay.FULL,
            task_on(self.cell, self.first_scenario_seed, self.task_seed),
            self.backbone_draws,
        )


@dataclass(frozen=True)
class Comparands:
    """What a saved task is compared on of a filled rebuild."""

    target_spec: TargetSpec
    evaluation_key: EvaluationKey
    ended_on_scenario_seed: int
    backbone_draws: int

    @classmethod
    def of(cls, task: Task) -> "Comparands":
        """What the task is compared on."""

        return cls(
            target_spec=task.challenge.target_spec,
            evaluation_key=task.challenge.evaluation_key,
            ended_on_scenario_seed=task.draws[-1].generation.key.seed,
            backbone_draws=len(task.draws),
        )


class Agreement(Enum):
    """How a rebuild stands to the task saved."""

    MATCHES = auto()
    # Both filled, with some fields unequal.
    DIFFERS = auto()
    # Filled when saved, unfilled when rebuilt.
    NO_LONGER_BUILDS = auto()
    # Unfilled when saved, filled when rebuilt.
    NOW_BUILDS = auto()


@dataclass(frozen=True)
class Comparison:
    """How a rebuild stands to the task saved, and the fields it differs in."""

    agreement: Agreement
    # The names of each object's top-level fields the two hold unequal, in
    # field order; any only when they differ.
    target_spec: tuple[str, ...] = ()
    evaluation_key: tuple[str, ...] = ()
    # Compared under a full rebuild only.
    metadata: tuple[str, ...] = ()


# What a rebuild may be handed to a comparison as: a caller that keeps only
# the comparands, such as a cache, hands those.
type Rebuilt = Task | Comparands | UnfilledTask


@dataclass(frozen=True)
class SavedTask:
    """A task as read back from its file."""

    metadata: Metadata
    target_spec: TargetSpec
    evaluation_key: EvaluationKey

    def compare(self, rebuild: Rebuild, rebuilt: Rebuilt) -> Comparison:
        """How the task the rebuild gave stands to this one."""

        if isinstance(rebuilt, UnfilledTask):
            return Comparison(Agreement.NO_LONGER_BUILDS)
        comparands = (
            Comparands.of(rebuilt) if isinstance(rebuilt, Task) else rebuilt
        )

        target_spec = _differing(self.target_spec, comparands.target_spec)
        evaluation_key = _differing(
            self.evaluation_key, comparands.evaluation_key
        )
        # A quick rebuild takes one draw on the ended-on backbone, so only a
        # full one can tell of the draws.
        metadata = (
            tuple(
                name
                for name, saved, rebuilt_value in (
                    (
                        "ended_on_scenario_seed",
                        self.metadata.ended_on_scenario_seed,
                        comparands.ended_on_scenario_seed,
                    ),
                    (
                        "backbone_draws",
                        self.metadata.backbone_draws,
                        comparands.backbone_draws,
                    ),
                )
                if saved != rebuilt_value
            )
            if rebuild.way is RebuildWay.FULL
            else ()
        )
        if not (target_spec or evaluation_key or metadata):
            return Comparison(Agreement.MATCHES)

        return Comparison(
            Agreement.DIFFERS, target_spec, evaluation_key, metadata
        )


@dataclass(frozen=True)
class UnfilledSavedTask:
    """A task no backbone could take, as read back: its metadata only."""

    metadata: Metadata

    def compare(self, rebuild: Rebuild, rebuilt: Rebuilt) -> Comparison:
        """How the task the rebuild gave stands to this one."""

        # Unfilled again at the saved draws is the task as saved.
        if isinstance(rebuilt, UnfilledTask):
            return Comparison(Agreement.MATCHES)

        return Comparison(Agreement.NOW_BUILDS)


def document(
    batch_seed: int, place: TaskPlace, task: Task | UnfilledTask
) -> SavedTask | UnfilledSavedTask:
    """The batch's task at that place as it is saved: filled or unfilled."""

    parameters = task.parameters
    if parameters.cell != place.cell:
        raise ValueError(
            f"a task of another cell than its place's: {parameters.cell}"
        )

    metadata = Metadata(
        cell=place.cell,
        index=place.index,
        batch_seed=batch_seed,
        task_seed=parameters.task_seed,
        first_scenario_seed=parameters.key.seed,
        # As a rebuild is compared on, so a full rebuild of it matches.
        ended_on_scenario_seed=(
            Comparands.of(task).ended_on_scenario_seed
            if isinstance(task, Task)
            else None
        ),
        backbone_draws=len(task.draws),
    )

    # An unfilled task has its metadata only: the absence of the other two
    # is what marks it.
    if isinstance(task, Task):
        return SavedTask(
            metadata,
            task.challenge.target_spec,
            task.challenge.evaluation_key,
        )

    return UnfilledSavedTask(metadata)


def _differing[T: TargetSpec | EvaluationKey](
    saved: T, rebuilt: T
) -> tuple[str, ...]:
    """The names of the top-level fields the two hold unequal, in order."""

    return tuple(
        each.name
        for each in fields(saved)
        if getattr(saved, each.name) != getattr(rebuilt, each.name)
    )


@dataclass(frozen=True)
class _RecordLine:
    """A regeneration record as written, its task by its place."""

    # Written at the record's level, so a line names its cell and index.
    place: TaskPlace = field(metadata={"inline": True})
    stage: Stage
    level: Level
    # Of any enumeration, so it is written with its enumeration's name and
    # read through `_REASONS`.
    reason: Enum = field(metadata={"named": True})
    outcome: Outcome
    changes_content: bool

    @classmethod
    def of(
        cls, place: TaskPlace, record: RegenerationRecord[TaskParameters]
    ) -> "_RecordLine":
        """The line of a task's record, the task at that place."""

        return cls(
            place=place,
            stage=record.stage,
            level=record.level,
            reason=record.reason,
            outcome=record.outcome,
            changes_content=record.changes_content,
        )

    @property
    def record(self) -> RegenerationRecord[TaskPlace]:
        """The record the line gives, its task by place."""

        return RegenerationRecord(
            task=self.place,
            stage=self.stage,
            level=self.level,
            reason=self.reason,
            outcome=self.outcome,
            changes_content=self.changes_content,
        )


# Both errors hand their parts to the base class, so each pickles whole.
class TaskFailedError(Exception):
    """A task that raised as it was built or saved; names it and the cause."""

    def __init__(self, place: TaskPlace, cause: Exception) -> None:
        """Hold the task's place and the error it raised."""

        super().__init__(place, cause)
        self.place = place
        self.cause = cause

    def __str__(self) -> str:
        """The task's name, then the error's type and message."""

        return (
            f"{_place_name(self.place)}: {type(self.cause).__name__}:"
            f" {self.cause}"
        )


class TaskInterruptedError(KeyboardInterrupt):
    """An interrupt that came while a task was built or saved; names it."""

    def __init__(self, place: TaskPlace) -> None:
        """Hold the place of the task the interrupt stopped."""

        super().__init__(place)
        self.place = place

    def __str__(self) -> str:
        """The task's name, and that it was interrupted."""

        return f"{_place_name(self.place)}: interrupted"


@dataclass(frozen=True)
class ListedTask:
    """One task of a batch as its listing gives it."""

    place: TaskPlace
    # Whether a backbone took the task: unfilled tasks are saved too.
    filled: bool


@dataclass(frozen=True)
class BatchListing:
    """What a batch directory says of itself, and the tasks it holds."""

    parameters: BatchParameters
    # Whether every task is built; if not, the tasks are those built.
    complete: bool
    # In the batch's order.
    tasks: tuple[ListedTask, ...]


def write_batch(
    benchmark: Benchmark,
    batch: BatchParameters,
    out: Path,
    generation: ScenarioGeneration = generate_backbone,
    construction: ChallengeConstruction = construct_challenge,
    resume: bool = False,
    jobs: int = 1,
) -> bool:
    """Build each cell's tasks and save them; whether all were saved already."""

    # Refused before anything is written, so two batches never mix. A resume
    # goes on with the batch the directory holds, which must be this one.
    if out.exists() and not out.is_dir():
        raise BatchRefusedError(f"{out}: is no directory")
    if resume:
        if _batch_to_resume(out, batch).complete:
            return True
        _remove_temporary_files(out)
    else:
        if out.exists() and any(out.iterdir()):
            raise BatchRefusedError(f"{out}: holds files already")
        _write_whole(out / _PARTIAL_BATCH_FILE, _json_text(written_form(batch)))

    # A task is built once its marker exists, so a resume skips it.
    to_build = [
        (place, parameters)
        for place, parameters in batch.tasks()
        if not _build_marker_path(out, place).is_file()
    ]
    if jobs == 1:
        # The first task to raise stops the batch, so none after it is
        # built, and the ones before it stay whole.
        for place, parameters in to_build:
            _save_task(
                benchmark,
                out,
                batch.batch_seed,
                place,
                parameters,
                generation,
                construction,
            )
    # More jobs build in worker processes, each handed the callables, which
    # must then pickle: the real ones do, a test's closure doesn't.
    elif to_build:
        _save_in_workers(
            _WorkerStart(benchmark.config, generation, construction),
            out,
            batch.batch_seed,
            to_build,
            jobs,
        )

    # Put together from the report files, never from the records in memory,
    # so its bytes don't depend on which run or process built which task.
    _write_whole(
        _regeneration_log_path(out),
        _regeneration_text(out, batch),
    )
    # Read back before the batch is marked whole, so a complete batch's log
    # always reads: two tasks may log one value under two enumerations, which
    # no one task's file shows.
    read_regeneration_log(out)
    os.replace(out / _PARTIAL_BATCH_FILE, out / _BATCH_FILE)

    return False


def _save_task(
    benchmark: Benchmark,
    out: Path,
    seed: int,
    place: TaskPlace,
    parameters: TaskParameters,
    generation: ScenarioGeneration,
    construction: ChallengeConstruction,
) -> None:
    """Build the batch's task at that place and save it, or name it raising."""

    try:
        # A log of its own, so the task's file holds the records it logged,
        # whatever process built the tasks before it.
        regeneration_log = RegenerationLog[TaskParameters]()
        task = build_task(
            benchmark, parameters, regeneration_log, generation, construction
        )
        write_task(benchmark, out, seed, place, task, regeneration_log.records)
    except Exception as error:
        raise TaskFailedError(place, error) from error
    except KeyboardInterrupt as interrupt:
        raise TaskInterruptedError(place) from interrupt


@dataclass(frozen=True)
class _WorkerStart:
    """What a worker process starts from: all of it pickles."""

    config: BenchmarkConfig
    generation: ScenarioGeneration
    construction: ChallengeConstruction


# A worker process's benchmark and callables, set once as it starts.
_worker: tuple[Benchmark, _WorkerStart] | None = None


def _start_worker(start: _WorkerStart) -> None:
    """Load the benchmark of a worker process once, as it starts."""

    global _worker
    # Ignored from its spawn on (see `_save_in_workers`); set again here, so
    # a worker ignores an interrupt however it was spawned.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _worker = (reload_benchmark(start.config), start)


def _save_in_worker(
    out: Path, seed: int, place: TaskPlace, parameters: TaskParameters
) -> None:
    """Build and save the task, in a worker process that has started."""

    assert _worker is not None, "a worker that has not started"
    benchmark, start = _worker
    _save_task(
        benchmark,
        out,
        seed,
        place,
        parameters,
        start.generation,
        start.construction,
    )


@contextmanager
def _interrupts_ignored() -> Iterator[None]:
    """Ignore an interrupt while inside, in this process and any it spawns."""

    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _save_in_workers(
    start: _WorkerStart,
    out: Path,
    seed: int,
    to_build: Sequence[tuple[TaskPlace, TaskParameters]],
    jobs: int,
) -> None:
    """Build and save the tasks in that many worker processes at most."""

    # Each running task's position in the batch's order.
    running: dict[Future[None], int] = {}
    failures: dict[int, TaskFailedError] = {}
    interrupted = False
    started = 0

    # Spawned, never forked, so a worker holds nothing of the parent's
    # state but what it is given.
    with ProcessPoolExecutor(
        min(jobs, len(to_build)),
        multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(start,),
    ) as pool:
        while True:
            # A task starts only when a job is free, and none after an error
            # or an interrupt: the ones running finish, and stay whole.
            while (
                len(running) < jobs
                and started < len(to_build)
                and not (failures or interrupted)
            ):
                place, parameters = to_build[started]
                # A worker is spawned as a task is handed to it; one that
                # inherits the ignored interrupt can't die of the terminal's
                # Ctrl-C while it starts, which would break the pool.
                with _interrupts_ignored():
                    future = pool.submit(
                        _save_in_worker, out, seed, place, parameters
                    )
                running[future] = started
                started += 1
            if not running:
                break

            # An interrupt only stops new tasks starting. A future leaves
            # `running` once its outcome is kept, so one that came between
            # the two is kept again on the next pass.
            try:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    error = future.exception()
                    if isinstance(error, TaskFailedError):
                        failures[running[future]] = error
                    elif error is not None:
                        raise error
                    del running[future]
            except KeyboardInterrupt:
                interrupted = True

    # The first failure in the batch's order, whichever finished first, so
    # the message is the one job's would be.
    if failures:
        raise failures[min(failures)]
    # Every task before the first not started is written, as with one job.
    # An interrupt that came once every task had started stopped nothing:
    # those finished, and the batch is closed as if it never came.
    if interrupted and started < len(to_build):
        place, _ = to_build[started]
        raise TaskInterruptedError(place)


def read_regeneration_log(batch: Path) -> RegenerationLog[TaskPlace]:
    """The batch's regeneration log, each record naming its task's place."""

    path = _regeneration_log_path(batch)

    regeneration_log = RegenerationLog[TaskPlace]()
    for number, line in enumerate(_text_of(path).splitlines(), start=1):
        at = f"line {number}"
        try:
            form = cast(Json, json.loads(line))
        except json.JSONDecodeError as error:
            raise SavedTaskError(
                f"{path}: {at} is not JSON: {error}"
            ) from error
        try:
            read = read_form(form, _RecordLine, enumerations=_REASONS)
        except FormError as error:
            raise _refusal(path, error, at) from error
        try:
            regeneration_log.add(read.record)
        except ValueError as error:
            raise SavedTaskError(f"{path}: {at} {error}") from error

    return regeneration_log


def list_batch(benchmark: Benchmark, batch: Path) -> BatchListing:
    """The batch's tasks, each read, and whether the batch is complete."""

    found = _batch_file(batch)
    if found is None:
        raise SavedTaskError(f"{batch}: no batch here")

    # A complete batch holds every task, so a missing one is the reader's
    # error; an incomplete one holds those built so far.
    tasks = tuple(
        ListedTask(
            place,
            filled=isinstance(read_task(benchmark, batch, place), SavedTask),
        )
        for place, _ in found.parameters.tasks()
        if found.complete or _build_marker_path(batch, place).is_file()
    )

    return BatchListing(
        parameters=found.parameters, complete=found.complete, tasks=tasks
    )


@dataclass(frozen=True)
class _BatchFile:
    """What a batch's file says of it."""

    parameters: BatchParameters
    # Whether the file is the whole batch's rather than the partial one.
    complete: bool


def _batch_file(batch: Path) -> _BatchFile | None:
    """What the batch's file, whole or partial, says; None if it has none."""

    complete = (batch / _BATCH_FILE).is_file()
    path = batch / (_BATCH_FILE if complete else _PARTIAL_BATCH_FILE)
    if not path.is_file():
        return None

    # The batch file holds no value, so it is read through no value classes.
    try:
        parameters = read_form(_json_of(path), BatchParameters)
    except FormError as error:
        raise _refusal(path, error) from error

    return _BatchFile(parameters, complete)


def _batch_to_resume(out: Path, batch: BatchParameters) -> _BatchFile:
    """The batch the directory holds, refused unless it is the one named."""

    found = _batch_file(out)
    if found is None:
        raise BatchRefusedError(f"{out}: holds no batch to resume")

    saved = found.parameters
    differences = [
        f"its {name} {verb} {there}, not {here}"
        for name, verb, there, here in (
            ("seed", "is", saved.batch_seed, batch.batch_seed),
            (
                "cells",
                "are",
                _cell_names(saved.cells),
                _cell_names(batch.cells),
            ),
            (
                "tasks per cell",
                "are",
                saved.tasks_per_cell,
                batch.tasks_per_cell,
            ),
        )
        if there != here
    ]
    if differences:
        raise BatchRefusedError(
            f"{out}: holds another batch: {'; '.join(differences)}"
        )

    return found


def _cell_names(cells: Iterable[Cell]) -> str:
    """The cells as a message lists them, by their directories' names."""

    return ", ".join(_cell_name(cell) for cell in cells)


def _remove_temporary_files(batch: Path) -> None:
    """Remove what a stopped run left under the batch's temporary names."""

    # Only the names the batch writes, so a file of the user's that happens
    # to share the suffix stays.
    patterns = (
        _PARTIAL_BATCH_FILE,
        _REGENERATION_LOG,
        *(task_file(_ANY_TASK) for task_file in _TASK_FILES),
    )
    leftovers = [
        path
        for pattern in patterns
        for path in batch.glob(pattern + _TEMPORARY)
        if path.is_file()
    ]
    for path in leftovers:
        path.unlink()


# A task's cell and index as its files' paths name them.
type _TaskNames = tuple[str, str]
# Any task's, so a glob of a task's file finds every task's.
_ANY_TASK: _TaskNames = ("*", "*")


def _task_file(names: _TaskNames) -> str:
    """The task's saved file, under the batch."""

    cell, index = names
    return f"tasks/{cell}/{index}/{_TASK_FILE}"


def _graph_file(names: _TaskNames) -> str:
    """The task's graph twin, under the batch."""

    cell, index = names
    return f"tasks/{cell}/{index}/{_GRAPH_FILE}"


def _question_file(names: _TaskNames) -> str:
    """The task's question, under the batch."""

    cell, index = names
    return f"tasks/{cell}/{index}/{_QUESTION_FILE}"


def _build_marker(names: _TaskNames) -> str:
    """The task's mark that the build pass is done for it, under the batch."""

    cell, index = names
    return f"tasks/{cell}/{index}/{_BUILD_DONE}"


def _report_file(names: _TaskNames) -> str:
    """The task's reports, under the batch."""

    cell, index = names
    return f"reports/{cell}/{index}.json"


# Every file the batch writes for a task.
_TASK_FILES = (
    _task_file,
    _graph_file,
    _question_file,
    _build_marker,
    _report_file,
)


def _names(place: TaskPlace) -> _TaskNames:
    """The place's cell and index as the batch's paths name them."""

    return _cell_name(place.cell), str(place.index)


def _task_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the task at that place."""

    return batch / _task_file(_names(place))


def _graph_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the graph twin of the task at that place."""

    return batch / _graph_file(_names(place))


def _question_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the question of the task at that place."""

    return batch / _question_file(_names(place))


def _build_marker_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch marks the task at that place built."""

    return batch / _build_marker(_names(place))


def _report_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the reports of the task at that place."""

    return batch / _report_file(_names(place))


def _regeneration_log_path(batch: Path) -> Path:
    """Where the batch saves its regeneration log."""

    return batch / _REGENERATION_LOG


def _cell_name(cell: Cell) -> str:
    """The cell's directory: its levels joined in the order of the axes."""

    return "-".join(str(cell.level(axis)) for axis in CELL_AXES)


def _place_name(place: TaskPlace) -> str:
    """The task as a message names it: its cell's directory and index."""

    return f"task {_cell_name(place.cell)} index {place.index}"


def write_task(
    benchmark: Benchmark,
    batch: Path,
    batch_seed: int,
    place: TaskPlace,
    task: Task | UnfilledTask,
    records: Iterable[RegenerationRecord[TaskParameters]],
) -> Path:
    """Save the batch's task at that place, with its records; its path."""

    # Built first, so a task it refuses writes nothing.
    saved = document(batch_seed, place, task)
    # Before the task, so a task whose file exists has its reports: what
    # generation and construction logged on every backbone it drew, and
    # the task's regeneration records in the order they were logged.
    report: dict[str, Json] = {
        "draws": [written_form(draw) for draw in task.draws],
        "regeneration": [
            _record_form(place, task.parameters, record) for record in records
        ],
    }
    _write_whole(_report_path(batch, place), _json_text(report))

    path = _task_path(batch, place)

    _write_whole(path, _json_text(written_form(saved)))
    if isinstance(task, Task):
        # Saved so a reader can hand a model the twin without the generator;
        # never read back, since a rebuild gives G_noisy itself.
        challenge = task.challenge
        twin = graph_twin(challenge.g_noisy, challenge.merged_log.sessions)
        _write_whole(_graph_path(batch, place), "".join(twin.lines))
        # From the target spec alone, as a reader of the saved task can
        # formulate it again; the asked pair is what a Subject's answer
        # schema is built from.
        question = formulate(challenge.target_spec, benchmark.pack)
        _write_whole(
            _question_path(batch, place), _json_text(written_form(question))
        )
    # Last, so a task marked built has every file the build pass writes.
    _write_whole(_build_marker_path(batch, place), "")

    return path


def read_task(
    benchmark: Benchmark, batch: Path, place: TaskPlace
) -> SavedTask | UnfilledSavedTask:
    """The batch's saved task at that place, as typed objects."""

    path = _task_path(batch, place)
    document = _json_of(path)

    values = benchmark.pack.value_classes
    # Only the metadata alone marks an unfilled task; a file holding one of
    # the target spec and the key is refused for lacking the other.
    filled = not (
        isinstance(document, dict) and document.keys() == {"metadata"}
    )
    saved: SavedTask | UnfilledSavedTask
    try:
        if filled:
            saved = read_form(document, SavedTask, values=values)
        else:
            saved = read_form(document, UnfilledSavedTask, values=values)
    except FormError as error:
        # Its declared type takes either, so it is refused as the task needs.
        if error.at == _ENDED_ON:
            # The error is at the field, so the file holds it.
            metadata = cast(dict[str, Json], document)["metadata"]
            found = cast(dict[str, Json], metadata)["ended_on_scenario_seed"]
            raise _ended_on_refusal(path, filled, found) from error
        raise _refusal(path, error) from error

    # The ended-on seed is a whole number only in a filled task, and null in
    # an unfilled one, which its declared type can't say.
    ended_on = saved.metadata.ended_on_scenario_seed
    if (ended_on is None) == filled:
        raise _ended_on_refusal(path, filled, ended_on)

    return saved


def _ended_on_refusal(
    path: Path, filled: bool, found: object
) -> SavedTaskError:
    """The file's refusal of an ended-on seed its task can't have."""

    needs = "an int" if filled else "null"

    return SavedTaskError(f"{path}: {_ENDED_ON} needs {needs}: {found!r}")


def _refusal(path: Path, error: FormError, within: str = "") -> SavedTaskError:
    """The file's refusal of a form, its field inside the one named."""

    at = ".".join(part for part in (within, error.at) if part)
    where = f"{path}: {at}" if at else f"{path}:"

    return SavedTaskError(f"{where} {error.problem}")


def _json_of(path: Path) -> Json:
    """The JSON document the file holds."""

    text = _text_of(path)
    try:
        return cast(Json, json.loads(text))
    except json.JSONDecodeError as error:
        raise SavedTaskError(f"{path}: not JSON: {error}") from error


def _text_of(path: Path) -> str:
    """The text the file holds."""

    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise SavedTaskError(f"{path}: {error.strerror or error}") from error
    except UnicodeDecodeError as error:
        raise SavedTaskError(f"{path}: not JSON: {error}") from error


def _json_text(document: Json) -> str:
    """The document as written: keys in order, indented, the same each run."""

    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _write_whole(path: Path, text: str) -> None:
    """Write the text to the path, which never holds only part of it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + _TEMPORARY)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _regeneration_text(batch: Path, parameters: BatchParameters) -> str:
    """Every task's records copied out, in the batch's order, per line."""

    lines: list[str] = []
    for place, _ in parameters.tasks():
        path = _report_path(batch, place)
        report = _json_of(path)
        records = (
            report.get("regeneration") if isinstance(report, dict) else None
        )
        # Read only to be copied out: the log is read back once whole.
        if not isinstance(records, list):
            raise SavedTaskError(f"{path}: regeneration needs a list")
        lines.extend(
            json.dumps(record, ensure_ascii=False) for record in records
        )

    # A batch with no retry gives an empty file, not one blank line.
    return "".join(f"{line}\n" for line in lines)


def _record_form(
    place: TaskPlace,
    parameters: TaskParameters,
    record: RegenerationRecord[TaskParameters],
) -> dict[str, Json]:
    """The record as written: its task by place, its reason by enumeration."""

    if record.task != parameters:
        raise ValueError(f"a record of another task: {record.task}")
    reasons = type(record.reason)
    # Refused when written, so a batch never holds a line it can't read.
    if _REASONS.get(reasons.__name__) is not reasons:
        raise TypeError(f"no written form for reason {reasons.__name__}")

    return cast(dict[str, Json], written_form(_RecordLine.of(place, record)))
