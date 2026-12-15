import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum, auto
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
)
from mbench.config import CELL_AXES, Cell
from mbench.core.regeneration_log import (
    RegenerationLog,
    RegenerationRecord,
    Retry,
)
from mbench.core.values.protocol import ValueClass
from mbench.questions.formulation import FormulatedQuestion, formulate
from mbench.rendering.checks import RenderingFailure, SoftFailure
from mbench.rendering.dialogue_twin import read_dialogue_line
from mbench.rendering.graph_twin import graph_twin, read_block
from mbench.saved_task import (
    Comparison,
    Metadata,
    Rebuild,
    Rebuilt,
    SavedTask,
    UnfilledSavedTask,
    document,
)
from mbench.session_texts import SessionTexts
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskParameters, TaskPlace
from mbench.task_builder import RedrawReason, Task, UnfilledTask
from mbench.written_form import FormError, Json, read_form, written_form

_TASK_FILE = "task.json"
# A filled task's graph twin, one block per line; an unfilled task has none.
_GRAPH_FILE = "graph.jsonl"
# A filled task's question and the pair it asks; an unfilled task has none.
_QUESTION_FILE = "question.json"
# A rendered task's dialogue twin, one session per line; a task the render
# pass hasn't rendered has none.
_DIALOGUE_FILE = "dialogue.jsonl"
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
        SoftFailure,
    )
}


class Pass(StrEnum):
    """A pass over a batch's tasks, which marks each task done once it is."""

    # Its marker is written empty once the pass has written the task's every
    # file, so a task whose directory lacks it is taken again by that pass.
    # Declared in the order the passes run, each over what the one before
    # it wrote.
    BUILD = auto()
    RENDER = auto()

    @property
    def before(self) -> "Pass | None":
        """The pass this one follows; None for the first."""

        passes = list(Pass)
        index = passes.index(self)

        return passes[index - 1] if index else None


class SavedTaskError(ValueError):
    """A saved task that can't be read as one; names the file and field."""


@dataclass(frozen=True)
class _RecordLine:
    """A regeneration record as written, its task by its place."""

    # Its own type rather than a RegenerationRecord[TaskPlace]: the record's
    # task is a type variable, which no field can mark inline. Both are
    # written at the line's level, so a line names its cell and index and
    # then the retry, its reason with its enumeration's name.
    place: TaskPlace = field(metadata={"inline": True})
    retry: Retry = field(metadata={"inline": True})

    @classmethod
    def of(
        cls, place: TaskPlace, record: RegenerationRecord[TaskParameters]
    ) -> "_RecordLine":
        """The line of a task's record, the task at that place."""

        return cls(place, record.retry)

    @property
    def record(self) -> RegenerationRecord[TaskPlace]:
        """The record the line gives, its task by place."""

        return RegenerationRecord(self.place, self.retry)


@dataclass(frozen=True)
class _RenderReport:
    """A task's render report as written."""

    render_failed: bool
    # The distinct model ids that served the task's calls, sorted.
    models: tuple[str, ...]
    # In the form of a build report's records.
    regeneration: tuple[_RecordLine, ...]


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

    found = batch_file(batch)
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
        if found.complete or is_done(batch, place, Pass.BUILD)
    )

    return BatchListing(
        parameters=found.parameters, complete=found.complete, tasks=tasks
    )


@dataclass(frozen=True)
class BatchFile:
    """What a batch's file says of it."""

    parameters: BatchParameters
    # Whether the file is the whole batch's rather than the partial one.
    complete: bool


def batch_file(batch: Path) -> BatchFile | None:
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

    return BatchFile(parameters, complete)


def remove_temporary_files(batch: Path) -> None:
    """Remove what a stopped run left under the batch's temporary names."""

    # Only the names the batch writes, so a file of the user's that happens
    # to share the suffix stays.
    patterns = (
        _PARTIAL_BATCH_FILE,
        _REGENERATION_LOG,
        *(task_file(_ANY_TASK) for task_file in _TASK_FILES),
        *(_marker(_ANY_TASK, each) for each in Pass),
    )
    # Once each: a report's pattern also matches its render report's name.
    leftovers = {
        path
        for pattern in patterns
        for path in batch.glob(pattern + _TEMPORARY)
        if path.is_file()
    }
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


def _dialogue_file(names: _TaskNames) -> str:
    """The task's dialogue twin, under the batch."""

    cell, index = names
    return f"tasks/{cell}/{index}/{_DIALOGUE_FILE}"


def _marker(names: _TaskNames, pass_: Pass) -> str:
    """The task's mark that the pass is done for it, under the batch."""

    cell, index = names
    return f"tasks/{cell}/{index}/.{pass_}.done"


def _report_file(names: _TaskNames) -> str:
    """The task's reports, under the batch."""

    cell, index = names
    return f"reports/{cell}/{index}.json"


def _render_report_file(names: _TaskNames) -> str:
    """The task's render report, under the batch."""

    cell, index = names
    return f"reports/{cell}/{index}.render.json"


# Each pass's files for a task, in the order the pass writes them; the run
# writes its marker after the last. A task whose later file exists has its
# earlier ones, which a removal keeps by going in the reverse order.
_PASS_FILES: Mapping[Pass, tuple[Callable[[_TaskNames], str], ...]] = {
    Pass.BUILD: (_report_file, _task_file, _graph_file, _question_file),
    Pass.RENDER: (_render_report_file, _dialogue_file),
}

# Every file the batch writes for a task but its markers.
_TASK_FILES = tuple(
    task_file for written in _PASS_FILES.values() for task_file in written
)


def _names(place: TaskPlace) -> _TaskNames:
    """The place's cell and index as the batch's paths name them."""

    return cell_name(place.cell), str(place.index)


def _task_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the task at that place."""

    return batch / _task_file(_names(place))


def _graph_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the graph twin of the task at that place."""

    return batch / _graph_file(_names(place))


def _question_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the question of the task at that place."""

    return batch / _question_file(_names(place))


def _dialogue_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the dialogue twin of the task at that place."""

    return batch / _dialogue_file(_names(place))


def _marker_path(batch: Path, place: TaskPlace, pass_: Pass) -> Path:
    """Where the batch marks the pass done for the task at that place."""

    return batch / _marker(_names(place), pass_)


def _report_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the reports of the task at that place."""

    return batch / _report_file(_names(place))


def _render_report_path(batch: Path, place: TaskPlace) -> Path:
    """Where the batch saves the render report of the task at that place."""

    return batch / _render_report_file(_names(place))


def _regeneration_log_path(batch: Path) -> Path:
    """Where the batch saves its regeneration log."""

    return batch / _REGENERATION_LOG


def cell_name(cell: Cell) -> str:
    """The cell's directory: its levels joined in the order of the axes."""

    return "-".join(str(cell.level(axis)) for axis in CELL_AXES)


def batch_differences(
    saved: BatchParameters, given: BatchParameters
) -> list[str]:
    """How the saved batch differs from the one given, field by field."""

    return [
        f"its {name} {verb} {there}, not {here}"
        for name, verb, there, here in (
            ("seed", "is", saved.batch_seed, given.batch_seed),
            (
                "cells",
                "are",
                _cell_names(saved.cells),
                _cell_names(given.cells),
            ),
            (
                "tasks per cell",
                "are",
                saved.tasks_per_cell,
                given.tasks_per_cell,
            ),
        )
        if there != here
    ]


def _cell_names(cells: Iterable[Cell]) -> str:
    """The cells as a message lists them, by their directories' names."""

    return ", ".join(cell_name(cell) for cell in cells)


def place_name(place: TaskPlace) -> str:
    """The task as a message names it: its cell's directory and index."""

    return f"task {cell_name(place.cell)} index {place.index}"


def is_done(batch: Path, place: TaskPlace, pass_: Pass) -> bool:
    """Whether the pass is done for the batch's task at that place."""

    return _marker_path(batch, place, pass_).is_file()


def not_done(
    batch: Path, parameters: BatchParameters, pass_: Pass
) -> list[TaskPlace]:
    """The batch's places the pass isn't done for, in batch order."""

    return [
        place
        for place, _ in parameters.tasks()
        if not is_done(batch, place, pass_)
    ]


def mark_done(batch: Path, place: TaskPlace, pass_: Pass) -> None:
    """Mark the pass done for the batch's task at that place."""

    _write_whole(_marker_path(batch, place, pass_), "")


def open_batch(batch: Path, parameters: BatchParameters) -> None:
    """Write the batch's partial file, which marks it open and incomplete."""

    _write_whole(
        batch / _PARTIAL_BATCH_FILE, _json_text(written_form(parameters))
    )


def close_batch(batch: Path) -> None:
    """Rename the batch's partial file to the whole one: it is complete."""

    os.replace(batch / _PARTIAL_BATCH_FILE, batch / _BATCH_FILE)


def reopen_batch(batch: Path) -> None:
    """Rename the batch's whole file back to the partial one: it is open."""

    os.replace(batch / _BATCH_FILE, batch / _PARTIAL_BATCH_FILE)


def rebuild_regeneration_log(batch: Path, parameters: BatchParameters) -> None:
    """Write the batch's log whole from its tasks' reports; check it reads."""

    # Put together from the report files, never from records in memory, so
    # its bytes don't depend on which run or process did which task.
    _write_whole(
        _regeneration_log_path(batch),
        _regeneration_text(batch, parameters),
    )
    # Read back before returning, so a log a pass leaves always reads: two
    # tasks may log one value under two enumerations, which no one task's
    # file shows.
    read_regeneration_log(batch)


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
            written_form(_record_line(place, task.parameters, record))
            for record in records
        ],
    }
    _write_whole(_report_path(batch, place), _json_text(report))

    path = _task_path(batch, place)

    _write_whole(path, _json_text(written_form(saved)))
    if isinstance(task, Task):
        # Read back to compose a model's context, so a reader needs no
        # generator; never rebuilt from, since a rebuild gives G_noisy itself.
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
    # Unmarked: the run marks the task built once its job has returned, so
    # a task marked built has every file the build pass writes.

    return path


def write_render(
    batch: Path,
    place: TaskPlace,
    parameters: TaskParameters,
    models: Iterable[str],
    records: Iterable[RegenerationRecord[TaskParameters]],
    lines: Iterable[str] | None,
) -> None:
    """Save the task's render report, and its dialogue unless lines is None."""

    # In `_PASS_FILES`' order: the report before the dialogue, so a task
    # whose dialogue exists has its report. No lines is a failed render,
    # which the report says.
    report = _RenderReport(
        render_failed=lines is None,
        models=tuple(sorted(set(models))),
        regeneration=tuple(
            _record_line(place, parameters, record) for record in records
        ),
    )
    _write_whole(
        _render_report_path(batch, place), _json_text(written_form(report))
    )
    if lines is not None:
        _write_whole(_dialogue_path(batch, place), "".join(lines))


def remove_later(batch: Path, place: TaskPlace, pass_: Pass) -> None:
    """Remove what each pass after this one wrote for the task at that place."""

    names = _names(place)
    for later in list(Pass)[list(Pass).index(pass_) + 1 :]:
        # Its marker first, then its files in the reverse of their writing,
        # so a removal stopped part-way leaves a task that pass takes again,
        # never a marked one missing a file.
        for name in (
            _marker(names, later),
            *(task_file(names) for task_file in reversed(_PASS_FILES[later])),
        ):
            (batch / name).unlink(missing_ok=True)


def metadata(batch: Path, place: TaskPlace) -> Metadata:
    """The metadata of the batch's saved task at that place, read alone."""

    # Only the metadata is read, so a reader of it never holds the target
    # spec or the key.
    # Metadata holds no value, so it is read with no value classes.
    return _task_field(_task_path(batch, place), "metadata", Metadata, {})


def read_evaluation_key(
    benchmark: Benchmark, batch: Path, place: TaskPlace
) -> EvaluationKey:
    """The key of the batch's saved task at that place, read alone."""

    # Only the key is read, so evaluation never holds the target spec.
    # An unfilled task's file holds no key, and is refused for it.
    return _task_field(
        _task_path(batch, place),
        "evaluation_key",
        EvaluationKey,
        benchmark.pack.value_classes,
    )


def read_question(batch: Path, place: TaskPlace) -> FormulatedQuestion:
    """The task's question, and the relation it asks on the type holding it."""

    # An unfilled task has no question file, and is refused for it. A
    # question holds words and names, no value, so it is read with no value
    # classes.
    path = _question_path(batch, place)
    try:
        return read_form(_json_of(path), FormulatedQuestion)
    except FormError as error:
        raise _refusal(path, error) from error


def _task_field[T](
    path: Path,
    name: str,
    cls: type[T],
    values: Mapping[str, type[ValueClass]],
) -> T:
    """One top-level field of a task's file, read alone as the type."""

    document = _json_of(path)
    if not isinstance(document, dict) or name not in document:
        raise SavedTaskError(f"{path}: {name} is missing")
    try:
        return read_form(document[name], cls, values=values)
    except FormError as error:
        raise _refusal(path, error, name) from error


def read_graph_twin(batch: Path, place: TaskPlace) -> SessionTexts:
    """The task's graph twin: each session's block line as written."""

    return _read_twin(_graph_path(batch, place), read_block)


def read_dialogue_twin(batch: Path, place: TaskPlace) -> SessionTexts:
    """The task's dialogue twin: each session's text, its header first."""

    return _read_twin(_dialogue_path(batch, place), read_dialogue_line)


def is_render_failed(batch: Path, place: TaskPlace) -> bool:
    """Whether the render pass took the task at that place and it failed."""

    # A failed render is marked done with no dialogue; a task not yet
    # rendered has no marker, whatever else it holds.
    return (
        is_done(batch, place, Pass.RENDER)
        and not _dialogue_path(batch, place).exists()
    )


def _read_twin(
    path: Path, read_line: Callable[[str], tuple[int, str] | None]
) -> SessionTexts:
    """A twin's session texts, a line per session from the first in order."""

    # Split on the newline alone: the writers leave any other line boundary,
    # such as U+2028, unescaped inside a line.
    *lines, rest = _text_of(path).split("\n")
    if rest:
        raise SavedTaskError(f"{path}: line {len(lines) + 1} has no newline")

    texts: dict[int, str] = {}
    for index, line in enumerate(lines, start=1):
        at = f"line {index}"
        try:
            read = read_line(line)
        except json.JSONDecodeError as error:
            raise SavedTaskError(
                f"{path}: {at} is not JSON: {error}"
            ) from error
        if read is None:
            raise SavedTaskError(f"{path}: {at} has no session label")
        # Read from the line itself, so a line moved, or lost before the
        # last, is refused rather than read as another session's.
        named, text = read
        if named != index:
            raise SavedTaskError(
                f"{path}: {at} is session {named}, not {index}"
            )
        texts[index] = text

    return SessionTexts(texts)


def is_filled(batch: Path, place: TaskPlace) -> bool:
    """Whether a backbone took the batch's task at that place."""

    # Read through the metadata alone: a task ended on a backbone is filled.
    return metadata(batch, place).ended_on_scenario_seed is not None


def compare(
    benchmark: Benchmark,
    batch: Path,
    place: TaskPlace,
    rebuild: Rebuild,
    rebuilt: Rebuilt,
) -> Comparison:
    """How the rebuild stands to the batch's saved task at that place."""

    # Only the comparison leaves, so a caller never holds the saved target
    # spec or the key.
    return read_task(benchmark, batch, place).compare(rebuild, rebuilt)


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
        # Every task has its build report; only a task the render pass took
        # has a render report, whose records follow the build's.
        lines.extend(_report_lines(_report_path(batch, place)))
        render_report = _render_report_path(batch, place)
        if render_report.is_file():
            lines.extend(_report_lines(render_report))

    # A batch with no retry gives an empty file, not one blank line.
    return "".join(f"{line}\n" for line in lines)


def _report_lines(path: Path) -> list[str]:
    """The report's regeneration records, each as the log writes its line."""

    report = _json_of(path)
    records = report.get("regeneration") if isinstance(report, dict) else None
    # Read only to be copied out: the log is read back once whole.
    if not isinstance(records, list):
        raise SavedTaskError(f"{path}: regeneration needs a list")

    return [json.dumps(record, ensure_ascii=False) for record in records]


def _record_line(
    place: TaskPlace,
    parameters: TaskParameters,
    record: RegenerationRecord[TaskParameters],
) -> _RecordLine:
    """The record as written: its task by place, its reason by enumeration."""

    if record.task != parameters:
        raise ValueError(f"a record of another task: {record.task}")
    reasons = type(record.retry.reason)
    # Refused when written, so a batch never holds a line it can't read.
    if _REASONS.get(reasons.__name__) is not reasons:
        raise TypeError(f"no written form for reason {reasons.__name__}")

    return _RecordLine.of(place, record)
