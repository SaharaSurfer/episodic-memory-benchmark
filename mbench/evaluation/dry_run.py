from collections.abc import Collection
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from mbench.core.llm_client.recording import (
    BrokenCassetteError,
    RecordingClient,
)
from mbench.evaluation.evaluation_config import EvaluationConfig
from mbench.evaluation.round_report import NONE, table_text, task_name
from mbench.evaluation.run import (
    LeftOut,
    cassette_label,
    plan_run,
    request_sizes,
    task_inputs,
)
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.evaluation.subjects import (
    answer_response_schema,
    long_context_request,
)
from mbench.pass_run import BatchRefusedError
from mbench.startup import Benchmark
from mbench.task import CellsAndCount, TaskPlace


@dataclass(frozen=True)
class SubjectEstimate:
    """What a run would call for one Subject, before anything is paid."""

    subject: str
    # Units whose answer file exists, so the run makes none of their calls.
    units_done: int
    # Of the pending units' calls: those their cassettes hold a recording
    # of, and those the run would pay for.
    calls_recorded: int
    calls_to_make: int
    # The UTF-8 size of the calls to make, summed.
    bytes_to_send: int
    # The largest of the pending units' requests; None with none pending.
    largest_request: int | None
    # The Subject's limit, which no request it is sent may pass.
    request_limit: int


@dataclass(frozen=True)
class DryRun:
    """What a run of the batch would call, and the tasks it would leave out."""

    # In the config's order.
    subjects: tuple[SubjectEstimate, ...]
    # Each in batch order.
    unfilled: tuple[TaskPlace, ...]
    render_failed: tuple[TaskPlace, ...]


@dataclass
class _Tally:
    """One Subject's counts, as the pending units are gone through."""

    done: int = 0
    recorded: int = 0
    to_make: int = 0
    sent: int = 0
    # No request is empty, so 0 is "none pending".
    largest: int = 0


def dry_run(
    benchmark: Benchmark,
    config: EvaluationConfig,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    store: Path,
    *,
    places: CellsAndCount | None = None,
    subjects: Collection[str] | None = None,
) -> DryRun:
    """What evaluating the batch into the run would call; writes nothing."""

    # Strict replay's client: it reads a cassette without cutting a torn
    # line, makes no store, and has no inner client to call.
    client = RecordingClient(None, store)
    plan = plan_run(
        benchmark, config, texts, batch, run, places=places, subjects=subjects
    )

    tallies = {name: _Tally() for name in plan.subjects}
    pending = set(plan.pending)
    for unit in plan.units:
        if unit not in pending:
            tallies[unit.subject].done += 1

    # A task's material is the same for every Subject, so it is read once
    # for the units of the task, which come together.
    for place, units in groupby(plan.pending, key=lambda unit: unit.place):
        inputs = task_inputs(benchmark, texts, batch, place)
        schema = answer_response_schema(benchmark.pack, inputs.question.asked)
        # Measured as the fit check measures, so the two never disagree.
        sizes = list(request_sizes(texts, inputs).values())
        for unit in units:
            settings = plan.subjects[unit.subject]
            requests = [
                long_context_request(
                    settings,
                    material,
                    inputs.question.question,
                    texts.answer_instruction,
                    schema,
                )
                for material in inputs.materials.values()
            ]
            label = cassette_label(plan.seeds[place], settings)
            try:
                with client.cassette(label) as cassette:
                    missing = cassette.missing(requests)
            except BrokenCassetteError as error:
                raise BatchRefusedError(str(error)) from error

            tally = tallies[unit.subject]
            tally.recorded += len(requests) - len(missing)
            tally.to_make += len(missing)
            tally.sent += sum(sizes[position] for position in missing)
            tally.largest = max(tally.largest, *sizes)

    return DryRun(
        subjects=tuple(
            SubjectEstimate(
                subject=name,
                units_done=tally.done,
                calls_recorded=tally.recorded,
                calls_to_make=tally.to_make,
                bytes_to_send=tally.sent,
                largest_request=tally.largest or None,
                request_limit=plan.subjects[name].request_bytes,
            )
            for name, tally in tallies.items()
        ),
        unfilled=plan.unfilled,
        render_failed=plan.render_failed,
    )


def dry_run_text(estimate: DryRun) -> str:
    """The dry run as text tables: per Subject, then the tasks left out."""

    header = [
        "Subject",
        "units done",
        "calls recorded",
        "calls to make",
        "bytes to send",
        "largest request",
        "limit",
    ]
    rows = [
        [
            subject.subject,
            str(subject.units_done),
            str(subject.calls_recorded),
            str(subject.calls_to_make),
            f"{subject.bytes_to_send:,}",
            NONE
            if subject.largest_request is None
            else f"{subject.largest_request:,}",
            f"{subject.request_limit:,}",
        ]
        for subject in estimate.subjects
    ]

    return (
        "What a run would call, per Subject (sizes in UTF-8 bytes)\n"
        + table_text(header, rows, label_columns=1)
        + _left_out_table(estimate)
    )


def _left_out_table(estimate: DryRun) -> str:
    """The tasks no Subject would answer, each with why."""

    left = [
        *((place, LeftOut.UNFILLED) for place in estimate.unfilled),
        *((place, LeftOut.RENDER_FAILED) for place in estimate.render_failed),
    ]
    if not left:
        return "Tasks left out: none\n"

    header = ["Task", "why"]
    rows = [[task_name(place), reason.value] for place, reason in left]

    return "Tasks left out, with why\n" + table_text(
        header, rows, label_columns=len(header)
    )
