import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum, auto
from pathlib import Path
from typing import cast

from mbench.batch_directory import (
    Pass,
    batch_differences,
    cell_name,
    is_done,
    is_filled,
    is_render_failed,
)
from mbench.core.llm_client.batch_transport import BatchStatus, BilledCost
from mbench.core.llm_client.client import Blocked, LlmResponse
from mbench.evaluation.conditions import Condition
from mbench.evaluation.scoring import Score
from mbench.evaluation.units import Unit
from mbench.pass_run import BatchRefusedError, PassStoppedError
from mbench.task import BatchParameters, TaskParameters, TaskPlace
from mbench.whole_files import remove_temporary, write_whole
from mbench.written_form import FormError, Json, read_form, written_form

_RUN_FILE = "run.json"
# Holds each unit's answer file, at `<cell>/<index>/<subject>.jsonl`.
_ANSWERS = "answers"
# Holds each batch-path Subject's submitted batch not yet collected, at
# `<subject>.json`.
_BATCHES = "batches"
# Under the batches' directory, holds each batch that ended, at
# `<subject>/<batch id>.json`.
_ENDED = "ended"
# The last round report whose first pair is this run's.
REPORT_FILE = "report.json"


class RunFileError(PassStoppedError):
    """A file of a run that can't be read or written; names the file."""


@dataclass(frozen=True)
class AnswerRecord:
    """One Subject's answer to one task under one condition, as scored."""

    condition: Condition
    # The output text as it came, with the served model, the provider and
    # the reported usage, written at the record's level.
    response: LlmResponse = field(metadata={"inline": True})
    # Whether a response schema constrained the call's decoding.
    constrained: bool
    # As scored when the record was written: a scorer fix rewrites the file.
    score: Score


@dataclass(frozen=True)
class BlockedRecord:
    """One Subject's reading of one task under one condition, blocked."""

    condition: Condition
    # What the provider said in place of a response; with no output there
    # is nothing to score.
    blocked: Blocked


# What one line of an answer file holds.
type UnitRecord = AnswerRecord | BlockedRecord


@dataclass(frozen=True)
class PendingBatch:
    """A Subject's batch submitted and not yet collected."""

    subject: str
    batch_id: str
    # One per request, in the order submitted: its task, Subject and
    # condition, which its row comes back under.
    custom_ids: tuple[str, ...]


@dataclass(frozen=True)
class _PendingFile:
    """What a pending batch's file holds: the batch's id and custom ids."""

    batch_id: str
    custom_ids: tuple[str, ...]


@dataclass(frozen=True)
class EndedBatch:
    """A Subject's batch that ended, how, and what the provider billed."""

    subject: str
    batch_id: str
    # As its pending file held them.
    custom_ids: tuple[str, ...]
    # Never in progress.
    ended: BatchStatus
    # As read with the status that ended the batch; None if it reported none.
    billed: BilledCost | None


@dataclass(frozen=True)
class _EndedFile:
    """What an ended batch's file holds: all of it but the Subject."""

    batch_id: str
    custom_ids: tuple[str, ...]
    ended: BatchStatus
    billed: BilledCost | None


class LeftOut(StrEnum):
    """Why a task of the batch is answered by no Subject."""

    # No backbone took it, so it has no twins.
    UNFILLED = auto()
    # It has no dialogue twin.
    RENDER_FAILED = auto()
    # Filled, and the render pass hasn't taken it yet: a run refuses it, and
    # a report owes none of its units, as a batch may be rendered a cell at
    # a time.
    UNRENDERED = auto()


@dataclass(frozen=True)
class WalkedTask:
    """A task of the batch, why it is left out, and its units' state."""

    place: TaskPlace
    task: TaskParameters
    left_out: LeftOut | None
    # Each unit with whether it is answered, in the order of the Subjects'
    # names given; none for a task left out.
    units: tuple[tuple[Unit, bool], ...]


def walk(
    batch: Path,
    parameters: BatchParameters,
    run: Path,
    subjects: Sequence[str],
) -> tuple[WalkedTask, ...]:
    """Each of the batch's tasks in batch order, with its units in the run."""

    # Only markers and whether each answer file exists are read, so a walk
    # opens no file of the run.
    walked = []
    for place, task in parameters.tasks():
        reason = _left_out(batch, place)
        units: tuple[tuple[Unit, bool], ...] = ()
        if reason is None:
            units = tuple(
                (unit, is_answered(run, unit))
                for unit in (Unit(place, name) for name in subjects)
            )
        walked.append(WalkedTask(place, task, reason, units))

    return tuple(walked)


def _left_out(batch: Path, place: TaskPlace) -> LeftOut | None:
    """Why no Subject answers the task at that place; None if one does."""

    # Unfilled first: the render pass never takes one, so it has no render
    # marker.
    if not is_filled(batch, place):
        return LeftOut.UNFILLED
    if is_render_failed(batch, place):
        return LeftOut.RENDER_FAILED
    if not is_done(batch, place, Pass.RENDER):
        return LeftOut.UNRENDERED

    return None


def write_answers(run: Path, unit: Unit, records: Sequence[UnitRecord]) -> None:
    """Write the unit's answer file whole: its done mark."""

    path = _answer_path(run, unit)
    text = _answer_file_text(records)
    try:
        write_whole(path, text)
    except OSError as error:
        raise RunFileError(_os_message(path, error)) from error


def read_answers(run: Path, unit: Unit) -> tuple[UnitRecord, ...]:
    """The unit's five records, in condition order."""

    path = _answer_path(run, unit)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RunFileError(f"{path}: {error}") from error

    # Split at newlines alone: JSON leaves some characters unescaped that
    # `splitlines` would break an output's text at, such as U+2028.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    records = tuple(
        _record(path, f"line {number}", line)
        for number, line in enumerate(lines, start=1)
    )

    if len(records) != len(Condition):
        raise RunFileError(
            f"{path}: holds {len(records)} records, not {len(Condition)}"
        )
    for number, (record, condition) in enumerate(
        zip(records, Condition, strict=True), start=1
    ):
        if record.condition is not condition:
            raise RunFileError(
                f"{path}: line {number} is {record.condition.value}, "
                f"not {condition.value}"
            )

    return records


def remove_answers(run: Path, unit: Unit) -> None:
    """Remove the unit's answer file, so the next run answers it again."""

    _answer_path(run, unit).unlink()


def is_answered(run: Path, unit: Unit) -> bool:
    """Whether the unit's answer file exists: its done mark."""

    return _answer_path(run, unit).is_file()


def _answer_path(run: Path, unit: Unit) -> Path:
    """Where the run saves the unit's answer file."""

    place = unit.place
    cell, index = cell_name(place.cell), str(place.index)

    return run / _ANSWERS / cell / index / f"{unit.subject}.jsonl"


def _answer_file_text(records: Sequence[UnitRecord]) -> str:
    """The answer file: one line per record, the five in condition order."""

    conditions = [record.condition for record in records]
    if conditions != list(Condition):
        raise ValueError(
            "an answer file holds the five conditions in order, not "
            f"{[condition.value for condition in conditions]}"
        )

    return "".join(
        json.dumps(written_form(record), ensure_ascii=False, allow_nan=False)
        + "\n"
        for record in records
    )


def _record(path: Path, at: str, line: str) -> UnitRecord:
    """The record one line of the file holds."""

    try:
        form = cast(Json, json.loads(line))
    except json.JSONDecodeError as error:
        raise RunFileError(f"{path}: {at} is not JSON: {error}") from error

    # Told apart by the block's key: both forms are objects, so a union
    # can't pick between them. A record holds no value of a pack's, so no
    # table is needed to read it.
    try:
        if isinstance(form, dict) and "blocked" in form:
            return read_form(form, BlockedRecord)
        return read_form(form, AnswerRecord)
    except FormError as error:
        raise RunFileError(f"{path}: {at} {error}") from error


def write_run_file(run: Path, parameters: BatchParameters) -> None:
    """Write which batch the run answers, unless an earlier run wrote it."""

    path = run / _RUN_FILE
    if path.exists():
        return

    try:
        write_whole(path, _json_text(written_form(parameters)))
    except OSError as error:
        raise RunFileError(_os_message(path, error)) from error


def check_run_of(run: Path, parameters: BatchParameters) -> None:
    """Refuse a directory that holds no run, or a run of another batch."""

    # An evaluation run writes the file before its first unit, so a
    # directory without it has no answers to read.
    if not (run / _RUN_FILE).is_file():
        raise BatchRefusedError(f"{run}: holds no run; evaluate the batch")

    check_earlier_run(run, parameters)


def check_earlier_run(run: Path, parameters: BatchParameters) -> None:
    """Refuse a run whose earlier run named another batch."""

    path = run / _RUN_FILE
    if not path.exists():
        return

    differences = batch_differences(_read_run_file(path), parameters)
    if differences:
        raise BatchRefusedError(
            f"{run}: answers another batch: {'; '.join(differences)}"
        )


def _read_run_file(path: Path) -> BatchParameters:
    """The batch an earlier run wrote that it answers."""

    try:
        form = cast(Json, json.loads(path.read_text(encoding="utf-8")))
    except OSError as error:
        raise RunFileError(_os_message(path, error)) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RunFileError(f"{path}: not JSON: {error}") from error

    # The file holds no value, so it is read through no value classes.
    try:
        return read_form(form, BatchParameters)
    except FormError as error:
        raise RunFileError(f"{path}: {error}") from error


def make_batches_directory(run: Path) -> None:
    """Make the pending batches' directory, before any batch is paid for."""

    (run / _BATCHES).mkdir(exist_ok=True)


def write_pending(run: Path, pending: PendingBatch) -> None:
    """Save the submitted batch until it is collected."""

    path = _pending_path(run, pending.subject)
    form = written_form(_PendingFile(pending.batch_id, pending.custom_ids))
    # The batch is paid for, so a file that can't be written still leaves
    # its id with the user.
    try:
        write_whole(path, _json_text(form))
    except OSError as error:
        raise RunFileError(
            f"{path}: subject {pending.subject}'s batch {pending.batch_id} was"
            f" submitted, but its file could not be written: {error}"
        ) from error


def read_pending_batch(run: Path, subject: str) -> PendingBatch | None:
    """The Subject's batch the run is waiting on; None if there is none."""

    path = _pending_path(run, subject)
    if not path.exists():
        return None

    written = _read_batch_file(path, _PendingFile)

    return PendingBatch(subject, written.batch_id, written.custom_ids)


def read_pending_batches(
    run: Path, subjects: Sequence[str]
) -> tuple[PendingBatch, ...]:
    """The Subjects' batches the run is waiting on, each file that reads."""

    # Best effort, for a stop's message: the stop matters more than a file
    # that can't be read.
    batches = []
    for subject in subjects:
        try:
            batch = read_pending_batch(run, subject)
        except RunFileError:
            continue
        if batch is not None:
            batches.append(batch)

    return tuple(batches)


def remove_pending(run: Path, subject: str) -> None:
    """Remove a batch's file once nothing more is to come of the batch."""

    path = _pending_path(run, subject)
    try:
        path.unlink()
    except OSError as error:
        raise RunFileError(f"{path}: {error}") from error


def write_ended(run: Path, ended: EndedBatch) -> None:
    """Keep what the ended batch was billed, before its pending file goes."""

    if ended.ended is BatchStatus.IN_PROGRESS:
        raise ValueError(f"batch {ended.batch_id} is in_progress, not ended")

    path = _ended_directory(run, ended.subject) / f"{ended.batch_id}.json"
    form = written_form(
        _EndedFile(ended.batch_id, ended.custom_ids, ended.ended, ended.billed)
    )
    # Whole, and the same bytes each time, so a collect run again after a
    # stop before the pending file went writes the file it wrote.
    try:
        write_whole(path, _json_text(form))
    except OSError as error:
        raise RunFileError(_os_message(path, error)) from error


def read_ended_batches(run: Path, subject: str) -> tuple[EndedBatch, ...]:
    """The Subject's ended batches in the run, in the order of their ids."""

    directory = _ended_directory(run, subject)
    if not directory.is_dir():
        return ()

    return tuple(
        _read_ended(path, subject) for path in sorted(directory.glob("*.json"))
    )


def _read_ended(path: Path, subject: str) -> EndedBatch:
    """The ended batch the file holds."""

    written = _read_batch_file(path, _EndedFile)

    return EndedBatch(
        subject,
        written.batch_id,
        written.custom_ids,
        written.ended,
        written.billed,
    )


def _read_batch_file[T](path: Path, kind: type[T]) -> T:
    """What a batch's file holds, read as the kind."""

    try:
        form = cast(Json, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError) as error:
        raise RunFileError(f"{path}: {error}") from error
    except json.JSONDecodeError as error:
        raise RunFileError(f"{path}: not JSON: {error}") from error

    # The file holds no value, so it is read through no value classes.
    try:
        return read_form(form, kind)
    except FormError as error:
        raise RunFileError(f"{path}: {error}") from error


def _ended_directory(run: Path, subject: str) -> Path:
    """Where the run keeps the Subject's ended batches."""

    return run / _BATCHES / _ENDED / subject


def pending_name(run: Path, subject: str) -> str:
    """The Subject's pending batch's file, as a message names it."""

    return str(_pending_path(run, subject))


def _pending_path(run: Path, subject: str) -> Path:
    """Where the run saves the Subject's batch until it is collected."""

    return run / _BATCHES / f"{subject}.json"


def write_report(run: Path, text: str) -> Path:
    """Write the round report's JSON whole in the run; where."""

    # Whole, so a reader never finds part of this report or an earlier one.
    path = run / REPORT_FILE
    write_whole(path, text)

    return path


def remove_temporary_files(run: Path) -> None:
    """Remove what a stopped run left under the run's temporary names."""

    remove_temporary(
        run,
        (
            _RUN_FILE,
            f"{_ANSWERS}/*/*/*.jsonl",
            f"{_BATCHES}/*.json",
            f"{_BATCHES}/{_ENDED}/*/*.json",
            REPORT_FILE,
        ),
    )


def _json_text(form: Json) -> str:
    """The document as a run's JSON files are written: indented, in order."""

    return json.dumps(form, indent=2, ensure_ascii=False) + "\n"


def _os_message(path: Path, error: OSError) -> str:
    """The file the error names, else the path, and what went wrong."""

    return f"{error.filename or path}: {error.strerror or error}"
