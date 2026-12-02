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
from dataclasses import dataclass, field
from enum import Enum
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
from mbench.startup import Benchmark, reload_benchmark
from mbench.task import TaskParameters, task_on
from mbench.task_builder import (
    ChallengeConstruction,
    RedrawReason,
    ScenarioGeneration,
    Task,
    UnfilledTask,
    batch_parameters,
    build_task,
    generate_backbone,
)
from mbench.written_form import FormError, Json, read_form, written_form

_TASK_FILE = "task.json"
# A batch is opened by its partial file, renamed to the whole one when its
# last task is written, so a batch without the whole one is incomplete.
_BATCH_FILE = "batch.json"
_PARTIAL_BATCH_FILE = "batch.partial.json"
# A file is written under its name with this suffix and then renamed, so a
# file under its own name is whole.
_TEMPORARY = ".tmp"
_REGENERATION_LOG = "regeneration_log.jsonl"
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
    )
}


class SavedTaskError(ValueError):
    """A saved task that can't be read as one; names the file and field."""


class BatchRefusedError(ValueError):
    """A batch that can't be written to its directory; names the directory."""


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
    def parameters(self) -> TaskParameters:
        """The parameters the task was built from."""

        return task_on(self.cell, self.first_scenario_seed, self.task_seed)


@dataclass(frozen=True)
class SavedTask:
    """A task as read back from its file."""

    metadata: Metadata
    target_spec: TargetSpec
    evaluation_key: EvaluationKey


@dataclass(frozen=True)
class UnfilledSavedTask:
    """A task no backbone could take, as read back: its metadata only."""

    metadata: Metadata


@dataclass(frozen=True)
class TaskPlace:
    """Where a task sits in its batch, which names it on disk."""

    cell: Cell
    # The task's index in its cell, from 0.
    index: int

    @property
    def name(self) -> str:
        """The task as a message names it: its cell's directory and index."""

        return f"task {_cell_name(self.cell)} index {self.index}"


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

        return f"{self.place.name}: {type(self.cause).__name__}: {self.cause}"


class TaskInterruptedError(KeyboardInterrupt):
    """An interrupt that came while a task was built or saved; names it."""

    def __init__(self, place: TaskPlace) -> None:
        """Hold the place of the task the interrupt stopped."""

        super().__init__(place)
        self.place = place

    def __str__(self) -> str:
        """The task's name, and that it was interrupted."""

        return f"{self.place.name}: interrupted"


@dataclass(frozen=True)
class ListedTask:
    """One task of a batch as its listing gives it."""

    cell: Cell
    index: int
    # Whether a backbone took the task: unfilled tasks are saved too.
    filled: bool


@dataclass(frozen=True)
class BatchListing:
    """What a batch directory says of itself, and the tasks it holds."""

    batch_seed: int
    # In the order the batch was given them.
    cells: tuple[Cell, ...]
    tasks_per_cell: int
    # Whether every task is written; if not, the tasks are those present.
    complete: bool
    # By cell, then index.
    tasks: tuple[ListedTask, ...]


def write_batch(
    benchmark: Benchmark,
    cells: Iterable[Cell],
    tasks_per_cell: int,
    seed: int,
    out: Path,
    generation: ScenarioGeneration = generate_backbone,
    construction: ChallengeConstruction = construct_challenge,
    resume: bool = False,
    jobs: int = 1,
) -> bool:
    """Build each cell's tasks and save them; whether all were saved already."""

    cells = tuple(cells)

    # Refused before anything is written, so two batches never mix. A resume
    # goes on with the batch the directory holds, which must be this one.
    if out.exists() and not out.is_dir():
        raise BatchRefusedError(f"{out}: is no directory")
    if resume:
        if _batch_to_resume(out, seed, cells, tasks_per_cell).complete:
            return True
        _remove_temporary_files(out)
    else:
        if out.exists() and any(out.iterdir()):
            raise BatchRefusedError(f"{out}: holds files already")
        document = _BatchDocument(seed, cells, tasks_per_cell)
        _write_whole(
            out / _PARTIAL_BATCH_FILE, _json_text(written_form(document))
        )

    # A task is whole once its file exists, so a resume skips it.
    to_build = [
        (index, parameters)
        for index, parameters in batch_parameters(cells, tasks_per_cell, seed)
        if not _task_path(out, parameters.cell, index).is_file()
    ]
    if jobs == 1:
        # The first task to raise stops the batch, so none after it is
        # built, and the ones before it stay whole.
        for index, parameters in to_build:
            _save_task(
                benchmark,
                out,
                seed,
                index,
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
            seed,
            to_build,
            jobs,
        )

    # Put together from the report files, never from the records in memory,
    # so its bytes don't depend on which run or process built which task.
    _write_whole(
        _regeneration_log_path(out),
        _regeneration_text(out, cells, tasks_per_cell),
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
    index: int,
    parameters: TaskParameters,
    generation: ScenarioGeneration,
    construction: ChallengeConstruction,
) -> None:
    """Build the batch's task of that index and save it, or name it raising."""

    place = TaskPlace(parameters.cell, index)
    try:
        # A log of its own, so the task's file holds the records it logged,
        # whatever process built the tasks before it.
        regeneration_log = RegenerationLog[TaskParameters]()
        task = build_task(
            benchmark, parameters, regeneration_log, generation, construction
        )
        write_task(out, seed, index, task, regeneration_log.records)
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
    out: Path, seed: int, index: int, parameters: TaskParameters
) -> None:
    """Build and save the task, in a worker process that has started."""

    assert _worker is not None, "a worker that has not started"
    benchmark, start = _worker
    _save_task(
        benchmark,
        out,
        seed,
        index,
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
    to_build: Sequence[tuple[int, TaskParameters]],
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
                index, parameters = to_build[started]
                # A worker is spawned as a task is handed to it; one that
                # inherits the ignored interrupt can't die of the terminal's
                # Ctrl-C while it starts, which would break the pool.
                with _interrupts_ignored():
                    future = pool.submit(
                        _save_in_worker, out, seed, index, parameters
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
        index, parameters = to_build[started]
        raise TaskInterruptedError(TaskPlace(parameters.cell, index))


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
    # error; an incomplete one holds those written so far.
    tasks = tuple(
        ListedTask(
            cell,
            index,
            filled=isinstance(
                read_task(benchmark, batch, cell, index), SavedTask
            ),
        )
        for cell in found.cells
        for index in range(found.tasks_per_cell)
        if found.complete or _task_path(batch, cell, index).is_file()
    )

    return BatchListing(
        batch_seed=found.batch_seed,
        cells=found.cells,
        tasks_per_cell=found.tasks_per_cell,
        complete=found.complete,
        tasks=tasks,
    )


@dataclass(frozen=True)
class _BatchDocument:
    """What a batch's file holds."""

    batch_seed: int
    # In the order the batch was given them.
    cells: tuple[Cell, ...]
    tasks_per_cell: int


@dataclass(frozen=True)
class _BatchFile:
    """What a batch's file says of it."""

    batch_seed: int
    cells: tuple[Cell, ...]
    tasks_per_cell: int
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
        found = read_form(_json_of(path), _BatchDocument)
    except FormError as error:
        raise _refusal(path, error) from error

    return _BatchFile(
        batch_seed=found.batch_seed,
        cells=found.cells,
        tasks_per_cell=found.tasks_per_cell,
        complete=complete,
    )


def _batch_to_resume(
    out: Path, seed: int, cells: tuple[Cell, ...], tasks_per_cell: int
) -> _BatchFile:
    """The batch the directory holds, refused unless it is the one named."""

    found = _batch_file(out)
    if found is None:
        raise BatchRefusedError(f"{out}: holds no batch to resume")

    differences = [
        f"its {name} {verb} {there}, not {here}"
        for name, verb, there, here in (
            ("seed", "is", found.batch_seed, seed),
            ("cells", "are", _cell_names(found.cells), _cell_names(cells)),
            ("tasks per cell", "are", found.tasks_per_cell, tasks_per_cell),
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
        f"tasks/*/*/{_TASK_FILE}",
        "reports/*/*.json",
        f"reports/{_REGENERATION_LOG}",
    )
    leftovers = [
        path
        for pattern in patterns
        for path in batch.glob(pattern + _TEMPORARY)
        if path.is_file()
    ]
    for path in leftovers:
        path.unlink()


def _task_path(batch: Path, cell: Cell, index: int) -> Path:
    """Where the batch saves the cell's task of that index."""

    return batch / "tasks" / _cell_name(cell) / str(index) / _TASK_FILE


def _report_path(batch: Path, cell: Cell, index: int) -> Path:
    """Where the batch saves the reports of the cell's task of that index."""

    return batch / "reports" / _cell_name(cell) / f"{index}.json"


def _regeneration_log_path(batch: Path) -> Path:
    """Where the batch saves its regeneration log."""

    return batch / "reports" / _REGENERATION_LOG


def _cell_name(cell: Cell) -> str:
    """The cell's directory: its levels joined in the order of the axes."""

    return "-".join(str(cell.level(axis)) for axis in CELL_AXES)


def write_task(
    batch: Path,
    batch_seed: int,
    index: int,
    task: Task | UnfilledTask,
    records: Iterable[RegenerationRecord[TaskParameters]],
) -> Path:
    """Save the batch's task of that index, with its records; its path."""

    parameters = task.parameters
    place = TaskPlace(parameters.cell, index)
    # Before the task, so a task whose file exists has its reports: what
    # generation and construction logged on every backbone it drew, and
    # the task's regeneration records in the order they were logged.
    report: dict[str, Json] = {
        "draws": [written_form(draw) for draw in task.draws],
        "regeneration": [
            _record_form(place, parameters, record) for record in records
        ],
    }
    _write_whole(
        _report_path(batch, parameters.cell, index), _json_text(report)
    )

    metadata = Metadata(
        cell=parameters.cell,
        index=index,
        batch_seed=batch_seed,
        task_seed=parameters.task_seed,
        first_scenario_seed=parameters.key.seed,
        ended_on_scenario_seed=(
            task.draws[-1].generation.key.seed
            if isinstance(task, Task)
            else None
        ),
        backbone_draws=len(task.draws),
    )

    # An unfilled task has its metadata only: the absence of the other two
    # is what marks it.
    document = (
        SavedTask(
            metadata,
            task.challenge.target_spec,
            task.challenge.evaluation_key,
        )
        if isinstance(task, Task)
        else UnfilledSavedTask(metadata)
    )
    path = _task_path(batch, parameters.cell, index)

    _write_whole(path, _json_text(written_form(document)))

    return path


def read_task(
    benchmark: Benchmark, batch: Path, cell: Cell, index: int
) -> SavedTask | UnfilledSavedTask:
    """The batch's saved task of that index in the cell, as typed objects."""

    path = _task_path(batch, cell, index)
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


def _regeneration_text(
    batch: Path, cells: Iterable[Cell], tasks_per_cell: int
) -> str:
    """Every task's records copied out, in cell and index order, per line."""

    lines: list[str] = []
    for cell in cells:
        for index in range(tasks_per_cell):
            path = _report_path(batch, cell, index)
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
