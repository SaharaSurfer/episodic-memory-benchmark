from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path

from mbench.batch_directory import place_name
from mbench.core.llm_client.batch_transport import BatchTransport
from mbench.core.llm_client.client import (
    Blocked,
    LlmClientError,
    LlmRequest,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.evaluation.batch_path import (
    BatchOutcome,
    BatchPath,
    Ended,
    PathSubject,
    PendingBatchError,
    RowsFailed,
    UnitItems,
)
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    SubjectSettings,
)
from mbench.evaluation.run_directory import (
    AnswerRecord,
    BlockedRecord,
    LeftOut,
    PendingBatch,
    UnitRecord,
    WalkedTask,
    check_earlier_run,
    is_answered,
    read_pending_batches,
    remove_temporary_files,
    walk,
    write_answers,
    write_run_file,
)
from mbench.evaluation.scoring import score
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.evaluation.units import EvaluationInputs, Unit, custom_id
from mbench.pass_run import (
    BatchRefusedError,
    PassStoppedError,
    TaskFailedError,
    TaskInterruptedError,
    Workers,
    complete_batch,
    refusing,
    run_items,
)
from mbench.startup import Benchmark
from mbench.task import BatchParameters, CellsAndCount, TaskPlace


class UnknownSubjectError(ValueError):
    """A Subject named for a run that the evaluation config doesn't list."""


# Both hand their parts to the base class, as the pass's errors do. Neither
# is a pass's stop, so a caller's clause for one doesn't take the other.
class RunStoppedError(Exception):
    """A run that stopped short of its end; why, what is paid, how to go on."""

    def __init__(
        self, reason: str, hint: str | None, pending: tuple[PendingBatch, ...]
    ) -> None:
        """Hold why the run stopped, how to go on and the batches pending."""

        super().__init__(reason, hint, pending)
        self.reason = reason
        self.hint = hint
        self.pending = pending

    def __str__(self) -> str:
        """Why, how to go on, and each batch pending."""

        return _stop_message(self.reason, self.hint, self.pending)


# Still an interrupt, so no caller's clause for errors takes a Ctrl-C.
class RunInterruptedError(KeyboardInterrupt):
    """An interrupt that stopped a run; where, what is paid, how to go on."""

    def __init__(
        self, reason: str, hint: str | None, pending: tuple[PendingBatch, ...]
    ) -> None:
        """Hold where the run was stopped, how to go on and the batches."""

        super().__init__(reason, hint, pending)
        self.reason = reason
        self.hint = hint
        self.pending = pending

    def __str__(self) -> str:
        """Where, how to go on, and each batch pending."""

        return _stop_message(self.reason, self.hint, self.pending)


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
    # What became of each batch the run saw, its own or an earlier run's.
    # A pending batch's Subject's units without an answer file wait for it;
    # an ended batch's wait for the next run, which submits their requests
    # again.
    batches: BatchOutcome = BatchOutcome()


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

    # A Subject the config doesn't list is the caller's to check, so it is
    # raised as it is.
    names = [settings.name for settings in choose_subjects(config, subjects)]
    resume = f"the units answered stay in {run}, and a rerun answers the rest"
    # Strict replay leaves a batch pending alone, so a stop names none.
    read_pending = partial(
        read_pending_batches, run, () if client.strict else names
    )

    # Every stop names the batches pending, read from their files, which a
    # run writes as soon as a batch is paid for; a refusal names an earlier
    # run's too.
    try:
        return _evaluate_batch(
            benchmark,
            config,
            texts,
            batch,
            run,
            client,
            workers,
            places=places,
            subjects=subjects,
            transport=transport,
            between_polls=between_polls,
        )
    except TaskFailedError as error:
        raise RunStoppedError(str(error), resume, read_pending()) from error
    except (PassStoppedError, PendingBatchError) as error:
        raise RunStoppedError(str(error), None, read_pending()) from error
    except LlmClientError as error:
        raise RunStoppedError(
            f"the Batch API failed: {error}",
            f"every batch submitted is saved in {run}, and a rerun goes on"
            " from there",
            read_pending(),
        ) from error
    # A unit's answer file is its done mark, so a rerun is the resume.
    except TaskInterruptedError as interrupt:
        raise RunInterruptedError(
            str(interrupt), resume, read_pending()
        ) from interrupt
    # Outside the units, while the batches are submitted, collected or
    # waited on.
    except KeyboardInterrupt as interrupt:
        raise RunInterruptedError(
            "interrupted", resume, read_pending()
        ) from interrupt


def _evaluate_batch(
    benchmark: Benchmark,
    config: EvaluationConfig,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    client: RecordingClient,
    workers: Workers | None,
    *,
    places: CellsAndCount | None,
    subjects: Collection[str] | None,
    transport: BatchTransport | None,
    between_polls: Callable[[PendingBatch], None] | None,
) -> EvaluationSummary:
    """The run `evaluate_batch` makes, raising its stops as they come."""

    # With `between_polls`, the run waits on each pending batch, calling it
    # between looks, and collects the batch once it ends; without, a run
    # leaves a batch still running to a later one.
    plan = plan_run(
        benchmark, config, texts, batch, run, places=places, subjects=subjects
    )

    batched = [
        settings
        for settings in plan.subjects.values()
        if settings.path is CallPath.BATCH
    ]
    # A caller's mistake, so refused before anything is written.
    if batched and not client.strict and transport is None:
        raise ValueError(
            "a run that calls needs a batch transport for its batch-path"
            f" Subjects: {', '.join(settings.name for settings in batched)}"
        )

    # A run that can't write it is refused before any unit's work. What a
    # stopped run left half written goes only once the run is known to be
    # this batch's.
    with refusing(run):
        write_run_file(run, plan.inputs.parameters)
        remove_temporary_files(run)

    run_units = partial(_run_units, run, client, workers, plan)
    # Strict replay submits and polls nothing, so a batch-path Subject is
    # answered from the store like any other, and a pending batch is left
    # alone. A calling run with no transport has no batch-path Subject.
    if client.strict or transport is None:
        answered, skipped = run_units(plan.units)
        return _summary(plan, answered, skipped, BatchOutcome())

    path = BatchPath(run, client, transport, _path_subjects(plan, batched))
    ready = partial(_ready, plan)
    # Before the sync units, so a batch submitted runs while they are
    # answered.
    path.settle()
    answered, skipped = run_units(ready(path.blocked()))

    # A Subject's units wait on its batch alone, so the sync ones are
    # answered first, whatever the batch takes. Those answered above are
    # skipped again, not counted twice. A batch with failed rows stops the
    # run, so no other is waited on.
    while (
        between_polls is not None
        and path.outcome.waiting
        and not path.outcome.failed
    ):
        path.wait(between_polls)
        path.settle()
        newly, _ = run_units(ready(path.blocked()))
        answered += newly

    # Only now, so the units that could be answered were. The stop names
    # any batch that ended too, as its file is gone.
    outcome = path.outcome
    if outcome.failed:
        raise PendingBatchError(_rows_text(outcome))

    return _summary(plan, answered, skipped, outcome)


def _summary(
    plan: RunPlan,
    answered: tuple[Unit, ...],
    skipped: tuple[Unit, ...],
    batches: BatchOutcome,
) -> EvaluationSummary:
    """What the run did, with the tasks its plan left out."""

    return EvaluationSummary(
        answered=answered,
        skipped=skipped,
        unfilled=plan.unfilled,
        render_failed=plan.render_failed,
        batches=batches,
    )


def _ready(plan: RunPlan, blocked: Collection[str]) -> tuple[Unit, ...]:
    """The run's units, less the unanswered ones of a blocked Subject."""

    # Those answered already pass, to be skipped as ever.
    unanswered = set(plan.pending)

    return tuple(
        unit
        for unit in plan.units
        if unit.subject not in blocked or unit not in unanswered
    )


def _stop_message(
    reason: str, hint: str | None, pending: Sequence[PendingBatch]
) -> str:
    """A stop's text: why, how to go on, then each batch pending."""

    parts = [reason] if hint is None else [reason, hint]
    if pending:
        batches = ", ".join(
            f"subject {batch.subject}'s {batch.batch_id}" for batch in pending
        )
        parts.append(
            f"batches pending: {batches}; once they finish, a rerun collects"
            " them"
        )

    return "; ".join(parts)


def _rows_text(outcome: BatchOutcome) -> str:
    """What a stop for failed rows says: each one, then each batch ended."""

    failed = [
        f"subject {seen.pending.subject}'s batch {seen.pending.batch_id}"
        " returned rows that failed, and nothing is kept for them:"
        f" {'; '.join(f'{name}: {text}' for name, text in seen.end.rows)};"
        " its good rows are kept, and a rerun submits the failed ones again"
        for seen in outcome.seen
        if isinstance(seen.end, RowsFailed)
    ]
    ended = [
        f"subject {seen.pending.subject}'s batch {seen.pending.batch_id}"
        f" ended {seen.end.status} with no rows, and a rerun submits its"
        " requests again"
        for seen in outcome.seen
        if isinstance(seen.end, Ended)
    ]

    return "; ".join(failed + ended)


def _path_subjects(
    plan: RunPlan, subjects: Sequence[SubjectSettings]
) -> list[PathSubject]:
    """The batch-path Subjects, each with a handle on each unit of the batch."""

    # Every task of the batch, not only those chosen: a pending file from an
    # earlier run may hold any of them.
    owed = set(plan.pending)
    places = [place for place, _ in plan.inputs.parameters.tasks()]

    return [
        PathSubject(
            settings.name,
            settings.provider,
            tuple(
                _unit_items(plan.inputs, settings, unit, owed=unit in owed)
                for unit in (Unit(place, settings.name) for place in places)
            ),
        )
        for settings in subjects
    ]


def _unit_items(
    inputs: EvaluationInputs,
    settings: SubjectSettings,
    unit: Unit,
    *,
    owed: bool,
) -> UnitItems:
    """The unit's handle: its cassette, custom ids, names and requests."""

    ids = tuple(custom_id(unit, condition) for condition in Condition)

    return UnitItems(
        label=inputs.label(unit),
        ids=ids,
        names={
            ids[at]: f"{_unit_name(unit)} condition {condition}"
            for at, condition in enumerate(Condition)
        },
        owed=owed,
        requests=partial(_unit_requests, inputs, settings, unit.place),
    )


def _unit_requests(
    inputs: EvaluationInputs, settings: SubjectSettings, place: TaskPlace
) -> tuple[LlmRequest, ...]:
    """The unit's five requests, in condition order, its task read for them."""

    with refusing(inputs.batch):
        return tuple(inputs.task(place).unit(settings).requests.values())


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

    # A block is kept as its reading's outcome, so no rerun sends it again.
    with client.cassette(calls.label, keeps_blocks=True) as cassette:
        outcomes = calls.answers(cassette)
    pack = plan.inputs.benchmark.pack
    records: list[UnitRecord] = []
    for condition, outcome in outcomes.items():
        if isinstance(outcome, Blocked):
            records.append(BlockedRecord(condition, outcome))
            continue
        records.append(
            AnswerRecord(
                condition=condition,
                response=outcome,
                # Every call is sent under the answer's schema.
                constrained=True,
                score=score(outcome.text, task.key, pack),
            )
        )

    write_answers(run, unit, records)


def _unit_name(unit: Unit) -> str:
    """The unit as a message names it: its task and its Subject."""

    return f"{place_name(unit.place)} subject {unit.subject}"
