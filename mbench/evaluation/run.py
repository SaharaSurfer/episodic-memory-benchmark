import json
import os
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum, auto
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import cast

from mbench.batch_directory import (
    Pass,
    batch_differences,
    cell_name,
    is_done,
    is_filled,
    is_render_failed,
    place_name,
    read_dialogue_twin,
    read_evaluation_key,
    read_graph_twin,
    read_question,
)
from mbench.challenge.construction import EvaluationKey
from mbench.core.llm_client.batch_transport import (
    BatchItem,
    BatchStatus,
    BatchTransport,
    RowError,
)
from mbench.core.llm_client.client import LlmRequest, LlmResponse
from mbench.core.llm_client.recording import RecordingClient
from mbench.evaluation.conditions import Condition, Material, user_message
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    SubjectSettings,
)
from mbench.evaluation.scoring import Score, score
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.evaluation.subjects import (
    LongContextSubject,
    Subject,
    answer_response_schema,
    long_context_request,
)
from mbench.pass_run import (
    BatchRefusedError,
    Workers,
    complete_batch,
    refusing,
    run_items,
)
from mbench.questions.formulation import FormulatedQuestion
from mbench.startup import Benchmark
from mbench.task import BatchParameters, CellsAndCount, TaskPlace
from mbench.written_form import FormError, Json, read_form, written_form

_RUN_FILE = "run.json"
# Holds each unit's answer file, at `<cell>/<index>/<subject>.jsonl`.
_ANSWERS = "answers"
# Holds each batch-path Subject's submitted batch not yet collected, at
# `<subject>.json`.
_BATCHES = "batches"
# A file is written under its name with this suffix and then renamed, so a
# file under its own name is whole.
_TEMPORARY = ".tmp"


class AnswerFileError(ValueError):
    """An answer file that can't be read as one; names the file."""


class UnknownSubjectError(ValueError):
    """A Subject named for a run that the evaluation config doesn't list."""


class PendingBatchError(Exception):
    """A pending batch's file that can't be written or read; names it."""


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


def answer_file_text(records: Sequence[AnswerRecord]) -> str:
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


def read_answer_file(path: Path) -> tuple[AnswerRecord, ...]:
    """The answer file's five records, in condition order."""

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise AnswerFileError(f"{path}: {error}") from error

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
        raise AnswerFileError(
            f"{path}: holds {len(records)} records, not {len(Condition)}"
        )
    for number, (record, condition) in enumerate(
        zip(records, Condition, strict=True), start=1
    ):
        if record.condition is not condition:
            raise AnswerFileError(
                f"{path}: line {number} is {record.condition.value}, "
                f"not {condition.value}"
            )

    return records


def _record(path: Path, at: str, line: str) -> AnswerRecord:
    """The record one line of the file holds."""

    try:
        form = cast(Json, json.loads(line))
    except json.JSONDecodeError as error:
        raise AnswerFileError(f"{path}: {at} is not JSON: {error}") from error

    # A record holds no value of a pack's, so no table is needed to read it.
    try:
        return read_form(form, AnswerRecord)
    except FormError as error:
        raise AnswerFileError(f"{path}: {at} {error}") from error


@dataclass(frozen=True)
class Unit:
    """One task answered by one Subject: an answer file's worth of work."""

    place: TaskPlace
    # The Subject's name in the evaluation config.
    subject: str


class LeftOut(StrEnum):
    """Why a task of the batch is answered by no Subject."""

    # No backbone took it, so it has no twins.
    UNFILLED = auto()
    # It has no dialogue twin.
    RENDER_FAILED = auto()


@dataclass(frozen=True)
class PendingBatch:
    """A Subject's batch submitted and not yet collected."""

    subject: str
    batch_id: str
    # One per request, in the order submitted: its task, Subject and
    # condition, which its row comes back under.
    custom_ids: tuple[str, ...]


@dataclass(frozen=True)
class EndedBatch:
    """A pending batch that ended with no rows, so none of its rows came."""

    pending: PendingBatch
    status: BatchStatus


@dataclass(frozen=True)
class _PendingFile:
    """What a pending batch's file holds: the batch's id and custom ids."""

    batch_id: str
    custom_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationSummary:
    """What an evaluation run did, and the batch's tasks it left out."""

    # Both in batch order, and within a task in the config's Subject order.
    answered: tuple[Unit, ...]
    # Their answer files existed, so the run left them alone.
    skipped: tuple[Unit, ...]
    # Each in batch order, answered by no Subject: no backbone took them, or
    # their render failed, so they have no dialogue twin.
    unfilled: tuple[TaskPlace, ...]
    render_failed: tuple[TaskPlace, ...]
    # The batches this run submitted, those it collected and those it found
    # ended with no rows, each in the order it did so; and every batch still
    # pending when it returned, its own or an earlier run's, in the config's
    # Subject order. A pending batch's Subject's units without an answer
    # file wait for it; an ended batch's wait for the next run, which
    # submits their requests again.
    submitted: tuple[PendingBatch, ...] = ()
    collected: tuple[PendingBatch, ...] = ()
    waiting: tuple[PendingBatch, ...] = ()
    ended: tuple[EndedBatch, ...] = ()


@dataclass(frozen=True)
class _Chosen:
    """The batch's tasks the run answers, and those it leaves out by why."""

    # Each answered task's seed, which names the cassettes its units answer
    # on, in batch order.
    seeds: dict[TaskPlace, int]
    unfilled: tuple[TaskPlace, ...]
    render_failed: tuple[TaskPlace, ...]


@dataclass(frozen=True)
class RunPlan:
    """What a run of the batch would answer, checked before its first unit."""

    parameters: BatchParameters
    # The Subjects that answer, by name, in the config's order.
    subjects: dict[str, SubjectSettings]
    # Each answered task's seed, which names the cassettes its units answer
    # on, in batch order.
    seeds: dict[TaskPlace, int]
    # In batch order, and within a task in the config's Subject order.
    units: tuple[Unit, ...]
    # Those of the units with no answer file, in the same order.
    pending: tuple[Unit, ...]
    # Each in batch order, answered by no Subject.
    unfilled: tuple[TaskPlace, ...]
    render_failed: tuple[TaskPlace, ...]


def evaluate_batch(
    benchmark: Benchmark,
    config: EvaluationConfig,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    client: RecordingClient,
    workers: Workers | None = None,
    *,
    places: CellsAndCount | None = None,
    subjects: Collection[str] | None = None,
    transport: BatchTransport | None = None,
    between_polls: Callable[[PendingBatch], None] | None = None,
) -> EvaluationSummary:
    """Have the Subjects answer the batch's tasks into the run; all for None."""

    # With `between_polls`, the run waits on each pending batch, calling it
    # between looks, and collects the batch once it ends; without, a run
    # leaves a batch still running to a later one.
    plan = plan_run(
        benchmark, config, texts, batch, run, places=places, subjects=subjects
    )

    # A run that can't write it is refused before any unit's work. What a
    # stopped run left half written goes only once the run is known to be
    # this batch's.
    with refusing(run):
        _write_run_file(run, plan.parameters)
        _remove_temporary_files(run)

    run_units = partial(
        _run_units, benchmark, texts, batch, run, client, workers, plan
    )
    # With no transport, as under strict replay, a batch-path Subject is
    # answered through the client like any other.
    if transport is None:
        answered, skipped = run_units(plan.units)
        return EvaluationSummary(
            answered=answered,
            skipped=skipped,
            unfilled=plan.unfilled,
            render_failed=plan.render_failed,
        )

    batches = _Batches(benchmark, texts, batch, run, client, transport, plan)
    # Before the sync units, so a batch submitted runs while they are
    # answered.
    batches.settle()
    answered, skipped = run_units(batches.ready())

    # A Subject's units wait on its batch alone, so the sync ones are
    # answered first, whatever the batch takes. Those answered above are
    # skipped again, not counted twice. A batch with failed rows stops the
    # run, so no other is waited on.
    while between_polls is not None and batches.waiting and not batches.failed:
        for pending in batches.waiting:
            batches.wait(pending, between_polls)
        batches.settle()
        newly, _ = run_units(batches.ready())
        answered += newly

    # Only now, so the units that could be answered were. The stop names
    # any batch that ended too, as its file is gone.
    if batches.failed:
        ended = [
            f"subject {ended.pending.subject}'s batch"
            f" {ended.pending.batch_id} ended {ended.status} with no rows, and"
            " a rerun submits its requests again"
            for ended in batches.ended
        ]
        raise PendingBatchError("; ".join(batches.failed + ended))

    return EvaluationSummary(
        answered=answered,
        skipped=skipped,
        unfilled=plan.unfilled,
        render_failed=plan.render_failed,
        submitted=tuple(batches.submitted),
        collected=tuple(batches.collected),
        waiting=tuple(batches.waiting),
        ended=tuple(batches.ended),
    )


def _run_units(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    client: RecordingClient,
    workers: Workers | None,
    plan: RunPlan,
    units: Sequence[Unit],
) -> tuple[tuple[Unit, ...], tuple[Unit, ...]]:
    """Answer the units without an answer file; those answered, and skipped."""

    # The answer file is the unit's done mark, written whole by its job, so
    # there is nothing left to mark once the job returns. On threads, each
    # unit answers on a cassette of its own, so no two share a recording.
    job = partial(
        _answer, benchmark, texts, batch, run, client, plan.seeds, plan.subjects
    )
    result = run_items(
        units,
        partial(_is_answered, run),
        lambda unit: None,
        job,
        workers,
        _unit_name,
    )

    return tuple(unit for unit, _ in result.done), result.skipped


class _Batches:
    """The batch-path Subjects' batches over one run, and what each awaits."""

    def __init__(
        self,
        benchmark: Benchmark,
        texts: SubjectTexts,
        batch: Path,
        run: Path,
        client: RecordingClient,
        transport: BatchTransport,
        plan: RunPlan,
    ) -> None:
        """Hold no batch yet."""

        self._benchmark = benchmark
        self._texts = texts
        self._batch = batch
        self._run = run
        self._client = client
        self._transport = transport
        self._plan = plan
        self._subjects = [
            settings
            for settings in plan.subjects.values()
            if settings.path is CallPath.BATCH
        ]
        # Each in the order its batch was submitted, collected or found.
        self.submitted: list[PendingBatch] = []
        self.collected: list[PendingBatch] = []
        self.ended: list[EndedBatch] = []
        # What each batch collected with failed rows says, for the run's
        # stop.
        self.failed: list[str] = []
        # Pending when last settled, in the config's Subject order.
        self.waiting: list[PendingBatch] = []
        # The Subjects whose batch ended or had rows fail: what they still
        # miss goes out on the next run, not again in this one, so a batch
        # failing every time can't be paid for in a loop.
        self._held: set[str] = set()

    def settle(self) -> None:
        """Collect each finished batch, then submit what is still missing."""

        # Every Subject's file is read before any batch is asked about, so a
        # file refused stops the run before anything is kept or paid.
        found = [
            (settings, read_pending_batch(self._run, settings.name))
            for settings in self._subjects
        ]

        self.waiting = []
        for settings, pending in found:
            if pending is None:
                continue
            status = self._transport.status(pending.batch_id)
            if status is BatchStatus.IN_PROGRESS:
                self.waiting.append(pending)
            else:
                self._collect(settings, pending, status)

        # Every Subject's requests are read before the first submit, so a
        # run refused for any of them has paid for no batch.
        held = self._held_subjects()
        to_submit: list[tuple[str, list[BatchItem]]] = []
        for settings in self._subjects:
            if settings.name in held:
                continue
            with refusing(self._batch):
                items = _missing_items(
                    self._benchmark,
                    self._texts,
                    self._batch,
                    self._client,
                    settings,
                    self._plan,
                )
            # A Subject with every request recorded is answered from its
            # store, by the ordinary run.
            if items:
                to_submit.append((settings.name, items))

        if to_submit:
            with refusing(self._run):
                (self._run / _BATCHES).mkdir(exist_ok=True)

        for subject, items in to_submit:
            pending = _submit(self._run, self._transport, subject, items)
            self.submitted.append(pending)
            self.waiting.append(pending)

        order = list(self._plan.subjects)
        self.waiting.sort(key=lambda pending: order.index(pending.subject))

    def ready(self) -> tuple[Unit, ...]:
        """The run's units, less those waiting on their Subject's batch."""

        # Those answered already are skipped as ever. A held Subject's are
        # left too: some of its requests have no recording, and a
        # batch-path Subject is never called through the client.
        held = self._held_subjects()
        unanswered = set(self._plan.pending)

        return tuple(
            unit
            for unit in self._plan.units
            if unit.subject not in held or unit not in unanswered
        )

    def _held_subjects(self) -> set[str]:
        """The Subjects this run neither submits for nor answers, as yet."""

        return self._held | {pending.subject for pending in self.waiting}

    def wait(
        self, pending: PendingBatch, between: Callable[[PendingBatch], None]
    ) -> None:
        """Look at the batch until it has ended, calling `between` between."""

        while (
            self._transport.status(pending.batch_id) is BatchStatus.IN_PROGRESS
        ):
            between(pending)

    def _collect(
        self,
        settings: SubjectSettings,
        pending: PendingBatch,
        status: BatchStatus,
    ) -> None:
        """Keep the ended batch's rows into their cassettes; drop its file."""

        path = pending_batch_path(self._run, settings.name)
        # With no rows, every request is as missing as before it went.
        if status is not BatchStatus.FINISHED:
            _remove_pending_file(path)
            self._held.add(settings.name)
            self.ended.append(EndedBatch(pending, status))
            return

        rows = self._transport.rows(pending.batch_id, settings.provider)
        # Every row is placed before any is kept, so a batch with a row of
        # unknown place keeps nothing.
        held = set(pending.custom_ids)
        for row in rows:
            if row.custom_id not in held:
                raise PendingBatchError(
                    f"{path}: batch {pending.batch_id} returned a row the"
                    f" file doesn't hold: {row.custom_id}"
                )
        responses = {
            row.custom_id: row.outcome
            for row in rows
            if isinstance(row.outcome, LlmResponse)
        }
        # What a failed row is named by in the run's stop.
        names: dict[str, str] = {}

        for place, task in self._plan.parameters.tasks():
            unit = Unit(place, settings.name)
            ids = {
                condition: custom_id(unit, condition) for condition in Condition
            }
            names.update(
                (ids[condition], f"{_unit_name(unit)} condition {condition}")
                for condition in Condition
            )
            if not responses.keys() & set(ids.values()):
                continue
            with refusing(self._batch):
                requests = _unit_requests(
                    self._benchmark, self._texts, self._batch, settings, place
                )
            label = cassette_label(task.task_seed, settings)
            with self._client.cassette(label) as cassette:
                conditions = list(requests)
                # Only what is still missing, in condition order, so a
                # collect run again keeps each row once, at the attempt
                # index the run's calls read it at.
                for position in cassette.missing(requests.values()):
                    condition = conditions[position]
                    response = responses.get(ids[condition])
                    if response is not None:
                        cassette.keep(requests[condition], response)

        # A failed row kept nothing, so its request is missing again.
        _remove_pending_file(path)
        failed_rows = [
            f"{names[row.custom_id]}: {_row_error_text(row.outcome)}"
            for row in rows
            if isinstance(row.outcome, RowError)
        ]
        if failed_rows:
            self._held.add(settings.name)
            self.failed.append(
                f"subject {settings.name}'s batch {pending.batch_id} returned"
                f" rows that failed, and nothing is kept for them:"
                f" {'; '.join(failed_rows)}; its good rows are kept, and a"
                " rerun submits the failed ones again"
            )
        else:
            self.collected.append(pending)


def _remove_pending_file(path: Path) -> None:
    """Remove a batch's file once nothing more is to come of the batch."""

    try:
        path.unlink()
    except OSError as error:
        raise PendingBatchError(f"{path}: {error}") from error


def _row_error_text(error: RowError) -> str:
    """A failed row's error as a message gives it: status, then body."""

    if error.status is None:
        return error.body

    return f"status {error.status}: {error.body}"


def _missing_items(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    client: RecordingClient,
    settings: SubjectSettings,
    plan: RunPlan,
) -> list[BatchItem]:
    """The Subject's pending requests its cassettes hold no recording of."""

    items: list[BatchItem] = []
    for unit in plan.pending:
        if unit.subject != settings.name:
            continue
        requests = _unit_requests(benchmark, texts, batch, settings, unit.place)
        label = cassette_label(plan.seeds[unit.place], settings)
        with client.cassette(label) as cassette:
            missing = cassette.missing(requests.values())
        conditions = list(requests)
        items.extend(
            (custom_id(unit, conditions[i]), requests[conditions[i]])
            for i in missing
        )

    return items


def _unit_requests(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    settings: SubjectSettings,
    place: TaskPlace,
) -> dict[Condition, LlmRequest]:
    """The request the Subject sends under each condition, in their order."""

    # Built as the long-context Subject's reading builds its one call, so a
    # row kept into the cassette is the recording that call reads.
    inputs = task_inputs(benchmark, texts, batch, place)
    schema = answer_response_schema(benchmark.pack, inputs.question.asked)

    return {
        condition: long_context_request(
            settings,
            material,
            inputs.question.question,
            texts.answer_instruction,
            schema,
        )
        for condition, material in inputs.materials.items()
    }


def custom_id(unit: Unit, condition: Condition) -> str:
    """The id a request goes into a batch under: task, Subject, condition."""

    place = unit.place

    return (
        f"{cell_name(place.cell)}/{place.index}/{unit.subject}/"
        f"{condition.value}"
    )


def _submit(
    run: Path, transport: BatchTransport, subject: str, items: list[BatchItem]
) -> PendingBatch:
    """Submit the items as one batch, its id saved before this returns."""

    path = pending_batch_path(run, subject)
    batch_id = transport.submit(items)
    pending = PendingBatch(subject, batch_id, tuple(item[0] for item in items))
    form = written_form(_PendingFile(pending.batch_id, pending.custom_ids))
    # The batch is paid for, so a file that can't be written still leaves
    # its id with the user.
    try:
        write_whole(path, json.dumps(form, indent=2, ensure_ascii=False) + "\n")
    except OSError as error:
        raise PendingBatchError(
            f"{path}: subject {subject}'s batch {batch_id} was submitted, but"
            f" its file could not be written: {error}"
        ) from error

    return pending


def pending_batch_path(run: Path, subject: str) -> Path:
    """Where the run saves the Subject's batch until it is collected."""

    return run / _BATCHES / f"{subject}.json"


def read_pending_batch(run: Path, subject: str) -> PendingBatch | None:
    """The Subject's batch the run is waiting on; None if there is none."""

    path = pending_batch_path(run, subject)
    if not path.exists():
        return None

    try:
        form = cast(Json, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError) as error:
        raise PendingBatchError(f"{path}: {error}") from error
    except json.JSONDecodeError as error:
        raise PendingBatchError(f"{path}: not JSON: {error}") from error

    # The file holds no value, so it is read through no value classes.
    try:
        written = read_form(form, _PendingFile)
    except FormError as error:
        raise PendingBatchError(f"{path}: {error}") from error

    return PendingBatch(subject, written.batch_id, written.custom_ids)


def plan_run(
    benchmark: Benchmark,
    config: EvaluationConfig,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    *,
    places: CellsAndCount | None = None,
    subjects: Collection[str] | None = None,
) -> RunPlan:
    """Make every check a run makes before its first unit; what it answers."""

    # Before the batch is read, as a mistake in the command's own options.
    chosen_subjects = choose_subjects(config, subjects)

    # A published batch holds no Subject's answers, so a run inside it is
    # refused before anything is written or called.
    if run.resolve().is_relative_to(batch.resolve()):
        raise BatchRefusedError(
            f"{run}: is inside the batch {batch}; put the run beside it"
        )

    with refusing(batch):
        parameters = complete_batch(batch)
        chosen = _chosen_tasks(batch, parameters, places)

    # Before any unit starts, so a run that answers another batch is refused
    # before its answer files are read as this batch's.
    with refusing(run):
        _check_run_file(run, parameters)

    units = tuple(
        Unit(place, subject.name)
        for place in chosen.seeds
        for subject in chosen_subjects
    )
    by_name = {subject.name: subject for subject in chosen_subjects}

    # Before anything is written or paid, so a run that must stop for size
    # costs nothing.
    pending = tuple(unit for unit in units if not _is_answered(run, unit))
    with refusing(batch):
        _refuse_oversized(benchmark, texts, batch, pending, by_name)

    return RunPlan(
        parameters=parameters,
        subjects=by_name,
        seeds=chosen.seeds,
        units=units,
        pending=pending,
        unfilled=chosen.unfilled,
        render_failed=chosen.render_failed,
    )


def choose_subjects(
    config: EvaluationConfig, names: Collection[str] | None
) -> tuple[SubjectSettings, ...]:
    """The Subjects named, in the config's order; every one for None."""

    if names is None:
        return config.subjects

    listed = [subject.name for subject in config.subjects]
    for name in names:
        if name not in listed:
            raise UnknownSubjectError(
                f"no Subject {name!r}; the evaluation config lists"
                f" {', '.join(listed)}"
            )

    return tuple(
        subject for subject in config.subjects if subject.name in names
    )


def _chosen_tasks(
    batch: Path, parameters: BatchParameters, places: CellsAndCount | None
) -> _Chosen:
    """The tasks the run answers and those it leaves out, in batch order."""

    tasks = list(parameters.tasks())
    if places is not None:
        wanted = places.places(parameters)
        _refuse_foreign(batch, {place for place, _ in tasks}, wanted)
        chosen = set(wanted)
        tasks = [(place, task) for place, task in tasks if place in chosen]

    seeds: dict[TaskPlace, int] = {}
    unfilled, render_failed, unrendered = [], [], []
    for place, task in tasks:
        reason = left_out(batch, place)
        if reason is LeftOut.UNFILLED:
            unfilled.append(place)
        elif reason is LeftOut.RENDER_FAILED:
            render_failed.append(place)
        elif not is_done(batch, place, Pass.RENDER):
            unrendered.append(place)
        else:
            seeds[place] = task.task_seed

    # A task not yet rendered would be answered under the graph twin alone,
    # so the run waits for the render rather than score it on part of its
    # conditions.
    if unrendered:
        names = ", ".join(place_name(place) for place in unrendered)
        raise BatchRefusedError(
            f"{batch}: holds filled tasks without a render marker: {names};"
            " render the batch first"
        )

    return _Chosen(
        seeds=seeds,
        unfilled=tuple(unfilled),
        render_failed=tuple(render_failed),
    )


def left_out(batch: Path, place: TaskPlace) -> LeftOut | None:
    """Why no Subject answers the task at that place; None if one does."""

    # Unfilled first: the render pass never takes one, so it has no render
    # marker.
    if not is_filled(batch, place):
        return LeftOut.UNFILLED
    if is_render_failed(batch, place):
        return LeftOut.RENDER_FAILED

    return None


def _refuse_foreign(
    batch: Path, held: Collection[TaskPlace], wanted: Sequence[TaskPlace]
) -> None:
    """Refuse the places chosen that the batch doesn't hold, naming each."""

    foreign = [
        f"{place_name(place)}, which is not of the batch"
        for place in dict.fromkeys(wanted)
        if place not in held
    ]
    if foreign:
        raise BatchRefusedError(f"{batch}: can't evaluate {'; '.join(foreign)}")


def check_run_of(run: Path, parameters: BatchParameters) -> None:
    """Refuse a directory that holds no run, or a run of another batch."""

    # An evaluation run writes the file before its first unit, so a
    # directory without it has no answers to read.
    if not (run / _RUN_FILE).is_file():
        raise BatchRefusedError(f"{run}: holds no run; evaluate the batch")

    _check_run_file(run, parameters)


def _check_run_file(run: Path, parameters: BatchParameters) -> None:
    """Refuse a run whose earlier run named another batch."""

    path = run / _RUN_FILE
    if not path.exists():
        return

    differences = batch_differences(_read_run_file(path), parameters)
    if differences:
        raise BatchRefusedError(
            f"{run}: answers another batch: {'; '.join(differences)}"
        )


def _write_run_file(run: Path, parameters: BatchParameters) -> None:
    """Write which batch the run answers, unless an earlier run wrote it."""

    path = run / _RUN_FILE
    if not path.exists():
        form = written_form(parameters)
        write_whole(path, json.dumps(form, indent=2, ensure_ascii=False) + "\n")


def _read_run_file(path: Path) -> BatchParameters:
    """The batch an earlier run wrote that it answers."""

    try:
        form = cast(Json, json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise BatchRefusedError(f"{path}: not JSON: {error}") from error

    # The file holds no value, so it is read through no value classes.
    try:
        return read_form(form, BatchParameters)
    except FormError as error:
        raise BatchRefusedError(f"{path}: {error}") from error


def _remove_temporary_files(run: Path) -> None:
    """Remove what a stopped run left under the run's temporary names."""

    # Only the names the run writes, so a file of the user's that happens
    # to share the suffix stays.
    patterns = (_RUN_FILE, f"{_ANSWERS}/*/*/*.jsonl", f"{_BATCHES}/*.json")
    for pattern in patterns:
        for path in run.glob(pattern + _TEMPORARY):
            if path.is_file():
                path.unlink()


@dataclass(frozen=True)
class TaskInputs:
    """A task's key and question, and what each condition shows of it."""

    key: EvaluationKey
    question: FormulatedQuestion
    # In condition order.
    materials: dict[Condition, Material]


def task_inputs(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, place: TaskPlace
) -> TaskInputs:
    """The task's key, question and material under each condition."""

    # Read by place, so the run rebuilds no task.
    key = read_evaluation_key(benchmark, batch, place)
    graph = read_graph_twin(batch, place)
    dialogue = read_dialogue_twin(batch, place)

    return TaskInputs(
        key=key,
        question=read_question(batch, place),
        materials={
            condition: condition.material(
                texts, graph, dialogue, key.oracle_sessions
            )
            for condition in Condition
        },
    )


def _refuse_oversized(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    units: Sequence[Unit],
    subjects: dict[str, SubjectSettings],
) -> None:
    """Refuse the run if a unit's request is over its Subject's limit."""

    # A task's messages are the same for every Subject, so the units, which
    # come task by task, are measured a task at a time, holding one task's
    # material at once.
    over: list[str] = []
    for place, task_units in groupby(units, key=lambda unit: unit.place):
        inputs = task_inputs(benchmark, texts, batch, place)
        sizes = request_sizes(texts, inputs)
        for unit in task_units:
            limit = subjects[unit.subject].request_bytes
            over.extend(
                f"{_unit_name(unit)} {condition.value} is {size:,} bytes,"
                f" over {limit:,}"
                for condition, size in sizes.items()
                if size > limit
            )

    if over:
        raise BatchRefusedError(
            f"{batch}: holds requests over their Subject's byte limit: "
            + "; ".join(over)
        )


def request_sizes(
    texts: SubjectTexts, inputs: TaskInputs
) -> dict[Condition, int]:
    """Each condition's request size: its one user message's UTF-8 bytes."""

    return {
        condition: len(
            user_message(
                material, inputs.question.question, texts.answer_instruction
            ).encode("utf-8")
        )
        for condition, material in inputs.materials.items()
    }


def _answer(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    client: RecordingClient,
    seeds: dict[TaskPlace, int],
    subjects: dict[str, SubjectSettings],
    unit: Unit,
) -> None:
    """Have the unit's Subject answer its task, and write its answer file."""

    place = unit.place
    settings = subjects[unit.subject]

    inputs = task_inputs(benchmark, texts, batch, place)
    key, question = inputs.key, inputs.question
    schema = answer_response_schema(benchmark.pack, question.asked)

    records = []
    label = cassette_label(seeds[place], settings)
    with client.cassette(label) as cassette:
        subject: Subject = LongContextSubject(settings, cassette)
        for condition, material in inputs.materials.items():
            reading = subject.open_reading(material.preface)
            for session in material.sessions:
                reading.ingest(session)
            response = reading.answer(
                question.question, texts.answer_instruction, schema
            )
            records.append(
                AnswerRecord(
                    condition=condition,
                    response=response,
                    # Every call is sent under the answer's schema.
                    constrained=True,
                    score=score(response.text, key, benchmark.pack),
                )
            )

    write_whole(answer_path(run, unit), answer_file_text(records))


def cassette_label(task_seed: int, subject: SubjectSettings) -> str:
    """The label of the cassette a Subject answers the task of that seed on."""

    # One per task and Subject, so no two units share a recording and a
    # Subject added later shares none with those before it.
    return f"{task_seed}/evaluate/{subject.name}"


def answer_path(run: Path, unit: Unit) -> Path:
    """Where the run saves the unit's answer file."""

    place = unit.place
    cell, index = cell_name(place.cell), str(place.index)

    return run / _ANSWERS / cell / index / f"{unit.subject}.jsonl"


def _is_answered(run: Path, unit: Unit) -> bool:
    """Whether the unit's answer file exists: its done mark."""

    return answer_path(run, unit).is_file()


def _unit_name(unit: Unit) -> str:
    """The unit as a message names it: its task and its Subject."""

    return f"{place_name(unit.place)} subject {unit.subject}"


def write_whole(path: Path, text: str) -> None:
    """Write the text to the path, which never holds only part of it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + _TEMPORARY)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
