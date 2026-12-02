import datetime
import json
import multiprocessing
import os
import signal
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    wait,
)
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from functools import cache
from pathlib import Path
from typing import (
    Any,
    NewType,
    TypeAliasType,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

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
from mbench.challenge.spec import ChallengeSpec
from mbench.config import CELL_AXES, BenchmarkConfig, Cell
from mbench.core.records.ids import NodeId
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Stage,
)
from mbench.core.values.contested import Contested
from mbench.core.values.protocol import ValueClass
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

# A JSON document as the standard library reads and writes it.
type Json = None | bool | int | str | list[Json] | dict[str, Json]

_TASK_FILE = "task.json"
# A batch is opened by its partial file, renamed to the whole one when its
# last task is written, so a batch without the whole one is incomplete.
_BATCH_FILE = "batch.json"
_PARTIAL_BATCH_FILE = "batch.partial.json"
# A file is written under its name with this suffix and then renamed, so a
# file under its own name is whole.
_TEMPORARY = ".tmp"
_REGENERATION_LOG = "regeneration_log.jsonl"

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
# A regeneration record's fields on disk.
_RECORD_FIELDS = (
    "cell",
    "index",
    "stage",
    "level",
    "reason",
    "outcome",
    "changes_content",
)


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
        document: dict[str, Json] = {
            "batch_seed": seed,
            "cells": [_cell_form(cell) for cell in cells],
            "tasks_per_cell": tasks_per_cell,
        }
        _write_whole(out / _PARTIAL_BATCH_FILE, _json_text(document))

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

    return _Reader(path, {}).regeneration_log(_text_of(path))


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

    # The batch file holds no value, so its reader needs no value classes.
    reader = _Reader(path, {})
    found = reader.fields(
        _json_of(path), "", ("batch_seed", "cells", "tasks_per_cell")
    )
    cells = tuple(
        reader.cell(form, f"cells[{position}]")
        for position, form in enumerate(reader.list_of(found["cells"], "cells"))
    )

    return _BatchFile(
        batch_seed=reader.read(found["batch_seed"], int, "batch_seed"),
        cells=cells,
        tasks_per_cell=reader.read(
            found["tasks_per_cell"], int, "tasks_per_cell"
        ),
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
        "draws": [json_form(draw) for draw in task.draws],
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
    document: dict[str, Json] = {"metadata": _metadata_form(metadata)}
    if isinstance(task, Task):
        document["target_spec"] = json_form(task.challenge.target_spec)
        document["evaluation_key"] = json_form(task.challenge.evaluation_key)
    path = _task_path(batch, parameters.cell, index)

    _write_whole(path, _json_text(document))

    return path


def read_task(
    benchmark: Benchmark, batch: Path, cell: Cell, index: int
) -> SavedTask | UnfilledSavedTask:
    """The batch's saved task of that index in the cell, as typed objects."""

    path = _task_path(batch, cell, index)
    document = _json_of(path)

    reader = _Reader(path, benchmark.pack.value_classes)
    # Only the metadata alone marks an unfilled task; a file holding one of
    # the target spec and the key is refused for lacking the other.
    if isinstance(document, dict) and document.keys() == {"metadata"}:
        metadata = reader.metadata(document["metadata"], filled=False)
        return UnfilledSavedTask(metadata)

    found = reader.fields(
        document, "", ("metadata", "target_spec", "evaluation_key")
    )

    return SavedTask(
        metadata=reader.metadata(found["metadata"], filled=True),
        target_spec=reader.read(
            found["target_spec"], TargetSpec, "target_spec"
        ),
        evaluation_key=reader.read(
            found["evaluation_key"], EvaluationKey, "evaluation_key"
        ),
    )


def value_form(value: ValueClass) -> dict[str, Json]:
    """The value as written: its class tag and its payload as a string."""

    payload = getattr(value, "payload", None)
    # A decimal's string keeps its trailing zeros, as it is stored.
    if isinstance(payload, Decimal | str):
        return {"class": value.tag, "payload": str(payload)}

    raise TypeError(f"no written form for {type(value).__name__}")


def value_of(
    form: object, classes: Mapping[str, type[ValueClass]], field: str = ""
) -> ValueClass:
    """The value a written form gives, through the class of its tag."""

    if not isinstance(form, dict) or form.keys() != {"class", "payload"}:
        raise SavedTaskError(f"{field}: not a value: {form!r}")
    tag, payload = form["class"], form["payload"]
    if not isinstance(tag, str) or not isinstance(payload, str):
        raise SavedTaskError(f"{field}: not a value: {form!r}")
    if tag not in classes:
        raise SavedTaskError(f"{field}: no value class of tag {tag!r}")

    cls = classes[tag]
    # A class builds a value of any payload, valid or not, so it is asked.
    value: ValueClass | None = None
    if _payload_type(cls) is not Decimal:
        value = cls(payload)  # type: ignore[call-arg]
    elif (number := _decimal(payload)) is not None:
        value = cls(number)  # type: ignore[call-arg]
    if value is None or not value.is_valid():
        raise SavedTaskError(f"{field}: no valid {tag}: {payload!r}")

    return value


def contested_form(contested: Contested) -> dict[str, Json]:
    """The conflict as written: its tag and its two values, as stored."""

    return {
        "class": Contested.tag,
        "a": value_form(contested.a),
        "b": value_form(contested.b),
    }


def contested_of(
    form: object, classes: Mapping[str, type[ValueClass]], field: str = ""
) -> Contested:
    """The conflict a written form gives, its values through their classes."""

    if (
        not isinstance(form, dict)
        or form.keys() != {"class", "a", "b"}
        or form["class"] != Contested.tag
    ):
        raise SavedTaskError(f"{field}: not a conflict: {form!r}")

    return Contested(
        value_of(form["a"], classes, f"{field}.a"),
        value_of(form["b"], classes, f"{field}.b"),
    )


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
            reader = _Reader(path, {})
            report = reader.fields(
                _json_of(path), "", ("draws", "regeneration")
            )
            records = reader.list_of(report["regeneration"], "regeneration")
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

    return {
        "cell": _cell_form(place.cell),
        "index": place.index,
        "stage": json_form(record.stage),
        "level": json_form(record.level),
        "reason": {
            "enumeration": reasons.__name__,
            "value": json_form(record.reason),
        },
        "outcome": json_form(record.outcome),
        "changes_content": record.changes_content,
    }


def _metadata_form(metadata: Metadata) -> dict[str, Json]:
    """The metadata as written, its cell by the cell's levels."""

    form = json_form(metadata)
    assert isinstance(form, dict), form
    form["cell"] = _cell_form(metadata.cell)

    return form


def _cell_form(cell: Cell) -> dict[str, Json]:
    """The cell as written: its levels by axis, in the order of the axes."""

    return {axis: json_form(cell.level(axis)) for axis in CELL_AXES}


def json_form(value: object, hint: Any = object) -> Json:
    """The value as written, any dataclass field by field in declared order."""

    # The hint is the type the value's field declares, which tells a mapping
    # keyed by id from one keyed by anything else. A field declared through
    # an alias or as one of several types is read as the arm the value is.
    hint = _arm_of(hint, value)

    # Before str and int: an enumeration's members are both.
    if isinstance(value, Enum):
        return json_form(value.value)
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, datetime.date):
        return value.isoformat()
    # Before the value classes: a conflict has a tag too.
    if isinstance(value, Contested):
        return contested_form(value)
    # A class with a tag is a value class.
    if hasattr(type(value), "tag"):
        return value_form(cast(ValueClass, value))
    # Only values come in sets, written in an order of their own so the
    # file is stable: by class tag, then payload.
    if isinstance(value, frozenset):
        if not all(
            hasattr(type(item), "tag") and not isinstance(item, Contested)
            for item in value
        ):
            raise TypeError("no written form for frozenset of non-values")
        forms = [value_form(cast(ValueClass, item)) for item in value]
        return [form for form in sorted(forms, key=_by_tag_then_payload)]
    if isinstance(value, tuple):
        return [
            json_form(item, item_hint)
            for item, item_hint in zip(
                value, _item_hints(hint, len(value)), strict=True
            )
        ]
    if isinstance(value, Mapping):
        key_hint, item_hint = get_args(hint) or (object, object)
        if key_hint is NodeId:
            return {
                key: json_form(item, item_hint) for key, item in value.items()
            }
        return [
            [json_form(key, key_hint), json_form(item, item_hint)]
            for key, item in value.items()
        ]
    if is_dataclass(value) and not isinstance(value, type):
        hints = _field_types(type(value))
        return {
            name: json_form(getattr(value, name), field_hint)
            for name, field_hint in hints.items()
        }

    raise TypeError(f"no written form for {type(value).__name__}")


def _arm_of(hint: Any, value: object) -> Any:
    """The hint without its alias, and of a union the arm the value is of."""

    if isinstance(hint, TypeAliasType):
        hint = hint.__value__
    # Only a container's hint tells anything, so only a generic arm is
    # looked for; a protocol arm such as a value's can't be asked anyway.
    if isinstance(hint, types.UnionType) or get_origin(hint) is Union:
        for arm in get_args(hint):
            arm = _arm_of(arm, value)
            origin = get_origin(arm)
            if isinstance(origin, type) and isinstance(value, origin):
                return arm

        return object

    return hint


def _item_hints(hint: Any, length: int) -> tuple[Any, ...]:
    """The types a tuple's hint declares for each of its items."""

    args = get_args(hint)
    if len(args) == 2 and args[1] is Ellipsis:
        return (args[0],) * length
    # A fixed tuple, such as a mapping's key, declares one per position.
    if len(args) == length:
        return args

    return (object,) * length


class _Reader:
    """Reads one file's JSON back as the types its fields declare."""

    def __init__(
        self, path: Path, classes: Mapping[str, type[ValueClass]]
    ) -> None:
        """Read from that file, values through the pack's classes."""

        self._path = path
        self._classes = classes

    def metadata(self, form: Json, filled: bool) -> Metadata:
        """The metadata of a filled or an unfilled task, its cell by levels."""

        found = self.fields(
            form, "metadata", tuple(field.name for field in fields(Metadata))
        )
        cell = self.cell(found.pop("cell"), "metadata.cell")
        # Every other field is a whole number; the ended-on seed is one only
        # in a filled task, and null in an unfilled one.
        ended_on = found.pop("ended_on_scenario_seed")
        at = "metadata.ended_on_scenario_seed"
        if not filled and ended_on is not None:
            raise self._error(at, f"needs null: {ended_on!r}")
        numbers = {
            name: self.read(value, int, f"metadata.{name}")
            for name, value in found.items()
        }

        return Metadata(
            cell=cell,
            ended_on_scenario_seed=(
                self.read(ended_on, int, at) if filled else None
            ),
            **numbers,
        )

    def regeneration_log(self, text: str) -> RegenerationLog[TaskPlace]:
        """The log the lines give, one record per line, in their order."""

        regeneration_log = RegenerationLog[TaskPlace]()
        for number, line in enumerate(text.splitlines(), start=1):
            at = f"line {number}"
            try:
                form = cast(Json, json.loads(line))
            except json.JSONDecodeError as error:
                raise self._error(at, f"is not JSON: {error}") from error
            record = self.regeneration_record(form, at)
            try:
                regeneration_log.add(record)
            except ValueError as error:
                raise self._error(at, str(error)) from error

        return regeneration_log

    def regeneration_record(
        self, form: Json, at: str
    ) -> RegenerationRecord[TaskPlace]:
        """The record, its task by place and its reason by enumeration."""

        found = self.fields(form, at, _RECORD_FIELDS)
        place = TaskPlace(
            self.cell(found["cell"], _joined(at, "cell")),
            self.read(found["index"], int, _joined(at, "index")),
        )

        return RegenerationRecord(
            task=place,
            stage=self.read(found["stage"], Stage, _joined(at, "stage")),
            level=self.read(found["level"], Level, _joined(at, "level")),
            reason=self._reason(found["reason"], _joined(at, "reason")),
            outcome=self.read(
                found["outcome"], Outcome, _joined(at, "outcome")
            ),
            changes_content=self.read(
                found["changes_content"], bool, _joined(at, "changes_content")
            ),
        )

    def _reason(self, form: Json, at: str) -> Enum:
        """The reason its enumeration's name and its value give."""

        found = self.fields(form, at, ("enumeration", "value"))
        name = self.read(found["enumeration"], str, _joined(at, "enumeration"))
        if name not in _REASONS:
            raise self._error(
                _joined(at, "enumeration"), f"names no reasons: {name!r}"
            )
        member = _member(_REASONS[name], found["value"])
        if member is None:
            raise self._error(
                _joined(at, "value"), f"is no {name}: {found['value']!r}"
            )

        return member

    def cell(self, form: Json, at: str) -> Cell:
        """The cell its levels by axis give."""

        # The levels but the number of sessions are the spec's fields.
        levels = self.fields(form, at, CELL_AXES)
        num_sessions = self.read(
            levels.pop("num_sessions"), int, f"{at}.num_sessions"
        )

        return Cell(num_sessions, self.read(levels, ChallengeSpec, at))

    def fields(
        self, form: Json, at: str, names: tuple[str, ...]
    ) -> dict[str, Json]:
        """The object's fields, which must be exactly those named."""

        if not isinstance(form, dict):
            raise self._error(at, f"needs an object, not {form!r}")
        missing = [name for name in names if name not in form]
        if missing:
            raise self._error(_joined(at, missing[0]), "is missing")
        unknown = [name for name in form if name not in names]
        if unknown:
            raise self._error(_joined(at, unknown[0]), "is not a field")

        return dict(form)

    def read[T](self, form: Json, hint: type[T], at: str) -> T:
        """The form read as the type, which a field declared."""

        return cast(T, self._read(form, hint, at))

    def _read(self, form: Json, hint: Any, at: str) -> object:
        """The form read as the hint, of any shape a field declares."""

        origin = get_origin(hint)
        if isinstance(hint, types.UnionType) or origin is Union:
            return self._union(form, get_args(hint), at)
        if isinstance(hint, NewType):
            return self._read(form, hint.__supertype__, at)
        if hint is ValueClass:
            return value_of(form, self._classes, self._where(at))
        if origin is frozenset:
            return self._set(form, get_args(hint)[0], at)
        if origin is tuple:
            (item, _) = get_args(hint)
            return tuple(
                self._read(entry, item, f"{at}[{position}]")
                for position, entry in enumerate(self.list_of(form, at))
            )
        if origin is Mapping:
            return self._mapping(form, hint, at)
        if isinstance(hint, type) and issubclass(hint, Enum):
            member = _member(hint, form)
            if member is None:
                raise self._error(at, f"is no {hint.__name__}: {form!r}")
            return member
        if hint is datetime.date:
            return self._date(form, at)
        if hint is bool or hint is int or hint is str:
            # A bool is an int to Python, never to a field of either.
            if type(form) is not hint:
                article = "an" if hint is int else "a"
                raise self._error(
                    at, f"needs {article} {hint.__name__}: {form!r}"
                )
            return form
        if isinstance(hint, type) and is_dataclass(hint):
            return self._dataclass(form, hint, at)

        raise TypeError(f"no written form for {hint!r} at {at}")

    def _date(self, form: Json, at: str) -> datetime.date:
        """The date an ISO string gives."""

        if isinstance(form, str):
            try:
                date = datetime.date.fromisoformat(form)
            except ValueError:
                pass
            else:
                # As written, never another ISO spelling such as 20220501.
                if date.isoformat() == form:
                    return date

        raise self._error(at, f"needs an ISO date: {form!r}")

    def _dataclass(self, form: Json, cls: type, at: str) -> object:
        """The dataclass the object gives, field by declared field."""

        hints = _field_types(cls)
        found = self.fields(form, at, tuple(hints))
        read = {
            name: self._read(found[name], hint, _joined(at, name))
            for name, hint in hints.items()
        }

        # A record's constructor refuses fields that disagree, such as a
        # cue's form and its event, which no one field's type can.
        try:
            return cls(**read)
        except ValueError as error:
            raise self._error(at, f"is no {cls.__name__}: {error}") from error

    def _set(self, form: Json, item: Any, at: str) -> frozenset[object]:
        """The set the list gives, which names no member twice."""

        members = [
            self._read(entry, item, f"{at}[{position}]")
            for position, entry in enumerate(self.list_of(form, at))
        ]
        found = frozenset(members)
        # A repeat would be read as a smaller set than was written.
        if len(found) != len(members):
            raise self._error(at, f"holds a member twice: {form!r}")

        return found

    def _mapping(self, form: Json, hint: Any, at: str) -> object:
        """The mapping: an object keyed by id, else a list of key and value."""

        key, item = get_args(hint)
        if key is NodeId:
            if not isinstance(form, dict):
                raise self._error(at, f"needs an object, not {form!r}")
            pairs = [
                (
                    self._read(name, key, at),
                    self._read(entry, item, f"{at}.{name}"),
                )
                for name, entry in form.items()
            ]
        else:
            pairs = []
            for position, entry in enumerate(self.list_of(form, at)):
                if not isinstance(entry, list) or len(entry) != 2:
                    raise self._error(
                        f"{at}[{position}]",
                        f"needs a key and a value: {entry!r}",
                    )
                pairs.append(
                    (
                        self._read(entry[0], key, f"{at}[{position}][0]"),
                        self._read(entry[1], item, f"{at}[{position}][1]"),
                    )
                )

        return dict(pairs)

    def _union(self, form: Json, arms: tuple[Any, ...], at: str) -> object:
        """The form read as the one arm of the union its shape fits."""

        if form is None and type(None) in arms:
            return None
        fitting = [
            arm for arm in arms if arm is not type(None) and _fits(form, arm)
        ]
        if len(fitting) != 1:
            raise self._error(at, f"fits none of its types: {form!r}")

        return self._read(form, fitting[0], at)

    def list_of(self, form: Json, at: str) -> list[Json]:
        """The form, which must be a list."""

        if not isinstance(form, list):
            raise self._error(at, f"needs a list, not {form!r}")

        return form

    def _where(self, at: str) -> str:
        """The field as an error names it, with its file."""

        return f"{self._path}: {at}" if at else f"{self._path}:"

    def _error(self, at: str, problem: str) -> SavedTaskError:
        """An error naming the file and the field."""

        return SavedTaskError(f"{self._where(at)} {problem}")


def _fits(form: Json, hint: Any) -> bool:
    """Whether the form has the JSON shape the hint is written in."""

    origin = get_origin(hint)
    if isinstance(hint, NewType):
        return _fits(form, hint.__supertype__)
    if origin is tuple or origin is frozenset:
        return isinstance(form, list)
    if origin is Mapping:
        return isinstance(form, dict if get_args(hint)[0] is NodeId else list)
    if hint is ValueClass or is_dataclass(hint):
        return isinstance(form, dict)
    if isinstance(hint, type) and issubclass(hint, Enum):
        return _member(hint, form) is not None
    if hint is datetime.date or hint is str:
        return isinstance(form, str)
    if hint is int:
        return type(form) is int
    if hint is bool:
        return type(form) is bool

    return False


def _by_tag_then_payload(form: dict[str, Json]) -> tuple[str, str]:
    """Where a written value goes in a set: by its class tag, then payload."""

    return str(form["class"]), str(form["payload"])


def _member[E: Enum](enum: type[E], form: Json) -> E | None:
    """The member the form is the value of; None if it is of none."""

    for member in enum:
        if member.value == form:
            return member

    return None


def _joined(at: str, name: str) -> str:
    """The path of the named field inside the one at `at`."""

    return f"{at}.{name}" if at else name


# Kept per class: every value and record of the class asks the same.
@cache
def _field_types(cls: type) -> dict[str, Any]:
    """The types of the fields the class's init takes, in declared order."""

    hints = get_type_hints(cls)

    return {
        field.name: hints[field.name] for field in fields(cls) if field.init
    }


def _decimal(payload: str) -> Decimal | None:
    """The decimal the string spells as written; None if it spells none."""

    try:
        number = Decimal(payload)
    except InvalidOperation:
        return None

    # As written, never another spelling such as " 1.00" or "100E-2".
    return number if str(number) == payload else None


@cache
def _payload_type(cls: type[ValueClass]) -> object:
    """The type the class's constructor takes its payload as."""

    return get_type_hints(cls.__init__).get("payload", str)
