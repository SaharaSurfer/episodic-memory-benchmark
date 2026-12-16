from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path

from mbench.batch_directory import cell_name, place_name
from mbench.core.llm_client.batch_transport import (
    BatchItem,
    BatchStatus,
    BatchTransport,
    RowError,
)
from mbench.core.llm_client.client import LlmResponse
from mbench.core.llm_client.recording import RecordingClient
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    SubjectSettings,
)
from mbench.evaluation.run_directory import (
    AnswerRecord,
    LeftOut,
    PendingBatch,
    WalkedTask,
    check_earlier_run,
    is_answered,
    make_batches_directory,
    pending_name,
    read_pending_batch,
    remove_pending,
    remove_temporary_files,
    walk,
    write_answers,
    write_pending,
    write_run_file,
)
from mbench.evaluation.scoring import score
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.evaluation.units import EvaluationInputs, Unit
from mbench.pass_run import (
    BatchRefusedError,
    Workers,
    complete_batch,
    refusing,
    run_items,
)
from mbench.startup import Benchmark
from mbench.task import BatchParameters, CellsAndCount, TaskPlace


class UnknownSubjectError(ValueError):
    """A Subject named for a run that the evaluation config doesn't list."""


class PendingBatchError(Exception):
    """A pending batch whose rows stop the run; says which and why."""


@dataclass(frozen=True)
class EndedBatch:
    """A pending batch that ended with no rows, so none of its rows came."""

    pending: PendingBatch
    status: BatchStatus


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
class RunPlan:
    """What a run of the batch would answer, checked before its first unit."""

    # What each unit is asked from, the batch's parameters among it.
    inputs: EvaluationInputs
    # The Subjects that answer, by name, in the config's order.
    subjects: dict[str, SubjectSettings]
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
        write_run_file(run, plan.inputs.parameters)
        remove_temporary_files(run)

    run_units = partial(_run_units, run, client, workers, plan)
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

    batches = _Batches(run, client, transport, plan)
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
    job = partial(_answer, run, client, plan)
    result = run_items(
        units,
        partial(is_answered, run),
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
        run: Path,
        client: RecordingClient,
        transport: BatchTransport,
        plan: RunPlan,
    ) -> None:
        """Hold no batch yet."""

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
            with refusing(self._plan.inputs.batch):
                items = _missing_items(self._client, settings, self._plan)
            # A Subject with every request recorded is answered from its
            # store, by the ordinary run.
            if items:
                to_submit.append((settings.name, items))

        if to_submit:
            with refusing(self._run):
                make_batches_directory(self._run)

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

        # With no rows, every request is as missing as before it went.
        if status is not BatchStatus.FINISHED:
            remove_pending(self._run, settings.name)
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
                    f"{pending_name(self._run, settings.name)}: batch"
                    f" {pending.batch_id} returned a row the"
                    f" file doesn't hold: {row.custom_id}"
                )
        responses = {
            row.custom_id: row.outcome
            for row in rows
            if isinstance(row.outcome, LlmResponse)
        }
        # What a failed row is named by in the run's stop.
        names: dict[str, str] = {}

        inputs = self._plan.inputs
        for place, _ in inputs.parameters.tasks():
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
            with refusing(inputs.batch):
                calls = inputs.task(place).unit(settings)
            with self._client.cassette(calls.label) as cassette:
                # Only what is still missing, in condition order, so a
                # collect run again keeps each row once, at the attempt
                # index the run's calls read it at.
                for condition, request in calls.missing(cassette).items():
                    response = responses.get(ids[condition])
                    if response is not None:
                        cassette.keep(request, response)

        # A failed row kept nothing, so its request is missing again.
        remove_pending(self._run, settings.name)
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


def _row_error_text(error: RowError) -> str:
    """A failed row's error as a message gives it: status, then body."""

    if error.status is None:
        return error.body

    return f"status {error.status}: {error.body}"


def _missing_items(
    client: RecordingClient, settings: SubjectSettings, plan: RunPlan
) -> list[BatchItem]:
    """The Subject's pending requests its cassettes hold no recording of."""

    items: list[BatchItem] = []
    for unit in plan.pending:
        if unit.subject != settings.name:
            continue
        calls = plan.inputs.task(unit.place).unit(settings)
        with client.cassette(calls.label) as cassette:
            missing = calls.missing(cassette)
        items.extend(
            (custom_id(unit, condition), request)
            for condition, request in missing.items()
        )

    return items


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

    batch_id = transport.submit(items)
    pending = PendingBatch(subject, batch_id, tuple(item[0] for item in items))
    write_pending(run, pending)

    return pending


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
        chosen = _chosen_places(batch, parameters, places)

    # Before any unit starts, so a run that answers another batch is refused
    # before its answer files are taken as this batch's.
    with refusing(run):
        check_earlier_run(run, parameters)

    by_name = {subject.name: subject for subject in chosen_subjects}
    with refusing(batch):
        walked = [
            task
            for task in walk(batch, parameters, run, list(by_name))
            if chosen is None or task.place in chosen
        ]

    # A task not yet rendered would be answered under the graph twin alone,
    # so the run waits for the render rather than score it on part of its
    # conditions.
    unrendered = _left_out(walked, LeftOut.UNRENDERED)
    if unrendered:
        names = ", ".join(place_name(place) for place in unrendered)
        raise BatchRefusedError(
            f"{batch}: holds filled tasks without a render marker: {names};"
            " render the batch first"
        )

    # Before anything is written or paid, so a run that must stop for size
    # costs nothing.
    inputs = EvaluationInputs(benchmark, texts, batch, parameters)
    pending = tuple(
        unit for task in walked for unit, answered in task.units if not answered
    )
    with refusing(batch):
        _refuse_oversized(inputs, pending, by_name)

    return RunPlan(
        inputs=inputs,
        subjects=by_name,
        units=tuple(unit for task in walked for unit, _ in task.units),
        pending=pending,
        unfilled=_left_out(walked, LeftOut.UNFILLED),
        render_failed=_left_out(walked, LeftOut.RENDER_FAILED),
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


def _chosen_places(
    batch: Path, parameters: BatchParameters, places: CellsAndCount | None
) -> set[TaskPlace] | None:
    """The places the run may answer, each of the batch's; None for all."""

    if places is None:
        return None

    wanted = places.places(parameters)
    _refuse_foreign(batch, {place for place, _ in parameters.tasks()}, wanted)

    return set(wanted)


def _left_out(
    walked: Sequence[WalkedTask], reason: LeftOut
) -> tuple[TaskPlace, ...]:
    """The tasks walked that are left out for that reason, in their order."""

    return tuple(task.place for task in walked if task.left_out is reason)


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


def _refuse_oversized(
    inputs: EvaluationInputs,
    units: Sequence[Unit],
    subjects: dict[str, SubjectSettings],
) -> None:
    """Refuse the run if a unit's request is over its Subject's limit."""

    # The units come task by task, so a task's files are read once for its
    # units, holding one task's material at once.
    over: list[str] = []
    for place, task_units in groupby(units, key=lambda unit: unit.place):
        task = inputs.task(place)
        for unit in task_units:
            settings = subjects[unit.subject]
            limit = settings.request_bytes
            over.extend(
                f"{_unit_name(unit)} {condition.value} is {size:,} bytes,"
                f" over {limit:,}"
                for condition, size in task.unit(settings).sizes.items()
                if size > limit
            )

    if over:
        raise BatchRefusedError(
            f"{inputs.batch}: holds requests over their Subject's byte limit: "
            + "; ".join(over)
        )


def _answer(
    run: Path, client: RecordingClient, plan: RunPlan, unit: Unit
) -> None:
    """Have the unit's Subject answer its task, and write its answer file."""

    task = plan.inputs.task(unit.place)
    calls = task.unit(plan.subjects[unit.subject])

    with client.cassette(calls.label) as cassette:
        responses = calls.answers(cassette)
    pack = plan.inputs.benchmark.pack
    records = [
        AnswerRecord(
            condition=condition,
            response=response,
            # Every call is sent under the answer's schema.
            constrained=True,
            score=score(response.text, task.key, pack),
        )
        for condition, response in responses.items()
    ]

    write_answers(run, unit, records)


def _unit_name(unit: Unit) -> str:
    """The unit as a message names it: its task and its Subject."""

    return f"{place_name(unit.place)} subject {unit.subject}"
