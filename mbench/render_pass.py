from collections.abc import Sequence
from functools import partial
from pathlib import Path

from mbench.batch_directory import (
    BatchRefusedError,
    Pass,
    batch_file,
    compare,
    metadata,
    place_name,
    rebuild_regeneration_log,
    remove_temporary_files,
    unbuilt,
    write_dialogue,
    write_render_report,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Stage,
)
from mbench.pass_run import Workers, run_pass
from mbench.rendering.dialogue_twin import dialogue_lines
from mbench.rendering.renderer import Renderer, RenderFailed, RenderInput
from mbench.saved_task import Agreement, Comparison
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskParameters, TaskPlace
from mbench.task_builder import Task, build_task


class RebuildMismatchError(ValueError):
    """A task whose rebuild isn't the task saved; names the fields."""

    def __init__(self, comparison: Comparison) -> None:
        """Hold how the rebuild stands to the saved task."""

        super().__init__(comparison)
        self.comparison = comparison

    def __str__(self) -> str:
        """How the rebuild stands, with the names of the differing fields."""

        comparison = self.comparison
        if comparison.agreement is Agreement.NO_LONGER_BUILDS:
            return "the saved task no longer builds"
        if comparison.agreement is Agreement.NOW_BUILDS:
            return "the saved task was unfilled and now builds"

        named = [
            f"{part}.{name}"
            for part, names in (
                ("target_spec", comparison.target_spec),
                ("evaluation_key", comparison.evaluation_key),
                ("metadata", comparison.metadata),
            )
            for name in names
        ]
        return f"the rebuild differs from the saved task in {', '.join(named)}"


# The render number every cassette label holds: raising it would ask for a
# fresh render without touching the recordings of this one.
_RENDER_NUMBER = 0


def render_batch(
    benchmark: Benchmark,
    batch: Path,
    places: Sequence[TaskPlace] | None,
    renderer: Renderer,
    client: RecordingClient,
    workers: Workers | None = None,
) -> None:
    """Render each place's task to its dialogue twin, marking each rendered."""

    # Refused before anything is written or called, so no work is paid for a
    # run that would stop.
    parameters = _complete_batch(batch)
    places = _places_to_render(batch, parameters, places)
    remove_temporary_files(batch)

    job = partial(_render, benchmark, batch, renderer, client)
    run_pass(batch, Pass.RENDER, places, job, workers)

    # Only once the run has returned: a run that raised leaves the log as
    # the last finished pass wrote it, as a stopped build leaves none.
    rebuild_regeneration_log(batch, parameters)


def _complete_batch(batch: Path) -> BatchParameters:
    """The batch the directory holds, refused unless its build is complete."""

    # The regeneration log is rebuilt from every build report, so a batch
    # whose build stopped part-way is never rendered.
    found = batch_file(batch)
    if found is None:
        raise BatchRefusedError(f"{batch}: holds no batch")
    if not found.complete:
        raise BatchRefusedError(
            f"{batch}: holds a batch whose build is not complete;"
            " resume the build first"
        )

    # A complete batch whose build marker was deleted asks for that task's
    # build again, which a resumed build does; until then no task is
    # skipped in silence.
    parameters = found.parameters
    unmarked = unbuilt(batch, parameters)
    if unmarked:
        names = ", ".join(place_name(place) for place in unmarked)
        raise BatchRefusedError(
            f"{batch}: holds tasks without a build marker: {names};"
            " resume the build first"
        )

    return parameters


def _places_to_render(
    batch: Path, parameters: BatchParameters, given: Sequence[TaskPlace] | None
) -> list[TaskPlace]:
    """The places to render in batch order: those given, else every one fit."""

    order = [place for place, _ in parameters.tasks()]

    # Unfilled tasks are never taken, so a rebuild never meets one that now
    # builds.
    if given is None:
        return [place for place in order if _unfit(batch, place) is None]

    # Every place refused is named at once, the batch's in batch order.
    wanted = set(given)
    refused = []
    for place in order:
        why = _unfit(batch, place) if place in wanted else None
        if why is not None:
            refused.append(f"{place_name(place)}, which is {why}")
    held = set(order)
    for place in dict.fromkeys(given):
        if place not in held:
            refused.append(f"{place_name(place)}, which is not of the batch")
    if refused:
        raise BatchRefusedError(f"{batch}: can't render {'; '.join(refused)}")

    return [place for place in order if place in wanted]


def _unfit(batch: Path, place: TaskPlace) -> str | None:
    """Why the batch's task at that place can't be rendered; None if it can."""

    # Read through the metadata alone: a task ended on a backbone is filled.
    if metadata(batch, place).ended_on_scenario_seed is None:
        return "unfilled"

    return None


def _render(
    benchmark: Benchmark,
    batch: Path,
    renderer: Renderer,
    client: RecordingClient,
    place: TaskPlace,
) -> None:
    """Render the batch's task at that place and write its files."""

    rebuild = metadata(batch, place).quick_rebuild
    # A throwaway log: the build's records are saved in its report already.
    task = build_task(
        benchmark,
        rebuild.parameters,
        RegenerationLog[TaskParameters](),
        draws=rebuild.draws,
    )

    # Compared inside the batch directory, so only how the two agree and the
    # names of the fields reach here, never a value of the key.
    comparison = compare(benchmark, batch, place, rebuild, task)
    if comparison.agreement is not Agreement.MATCHES:
        raise RebuildMismatchError(comparison)
    if not isinstance(task, Task):
        raise ValueError(f"{place_name(place)} is unfilled")
    merged_log = task.challenge.merged_log

    # Handed the merged log, never the challenge, so no renderer sees the
    # target, the origins or the key.
    render_input = RenderInput(
        merged_log=merged_log,
        pack=benchmark.pack,
        scenario_seed=rebuild.parameters.key.seed,
    )
    label = f"{rebuild.parameters.task_seed}/render/{_RENDER_NUMBER}"
    with client.cassette(label) as cassette:
        rendering = renderer(render_input, cassette)

    # The renderer's bug: a failure no retry led to has no reason to log.
    if isinstance(rendering, RenderFailed) and not rendering.retries:
        raise ValueError("a render failure with no retry to give its reason")

    # Stamped with the task, as the build stamps its own records.
    records = [
        RegenerationRecord.of(rebuild.parameters, retry)
        for retry in rendering.retries
    ]

    if isinstance(rendering, RenderFailed):
        # The task keeps its build and returns, so the run marks it done and
        # no run renders it again; its leaving the dataset is selection, so
        # it is logged as a record that changes content.
        records.append(
            RegenerationRecord(
                task=rebuild.parameters,
                stage=Stage.RENDERING,
                level=Level.TASK,
                reason=rendering.retries[-1].reason,
                outcome=Outcome.FAILED,
                changes_content=True,
            )
        )

        write_render_report(
            batch,
            place,
            rebuild.parameters,
            rendering.models,
            records,
            render_failed=True,
        )
        return

    # Built before anything is written, so a rendering of the wrong length
    # leaves the task as the build left it.
    lines = dialogue_lines(merged_log.sessions, rendering.sessions)
    write_render_report(
        batch,
        place,
        rebuild.parameters,
        rendering.models,
        records,
        render_failed=False,
    )
    write_dialogue(batch, place, lines)
