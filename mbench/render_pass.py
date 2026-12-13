from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from mbench.batch_directory import (
    Pass,
    batch_file,
    is_filled,
    not_done,
    place_name,
    rebuild_regeneration_log,
    remove_temporary_files,
    write_render,
)
from mbench.checked_rebuild import CheckedRebuild, Rebuild, checked_rebuild
from mbench.config import Cell
from mbench.core.llm_client.recording import RecordingClient
from mbench.pass_run import (
    BatchRefusedError,
    Workers,
    refusing,
    run_pass,
    stopping,
)
from mbench.rendering.dialogue_twin import dialogue_lines
from mbench.rendering.renderer import (
    Renderer,
    RenderFailed,
    RenderInput,
    regeneration_records,
)
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskParameters, TaskPlace


@dataclass(frozen=True)
class RenderSummary:
    """What a render did, each by its tasks' places in batch order."""

    rendered: tuple[TaskPlace, ...]
    # Saved with no dialogue, which no run renders again.
    render_failed: tuple[TaskPlace, ...]
    # Rendered, or failed, by an earlier run, so this one left them alone.
    skipped: tuple[TaskPlace, ...]
    # The batch's tasks left out as unfilled; none when places were given,
    # since a given unfilled place is refused.
    unfilled: tuple[TaskPlace, ...]


@dataclass(frozen=True)
class CellsAndCount:
    """The batch's tasks to render, as cells and a count of tasks in each."""

    # None keeps the batch's own. A cell the batch doesn't hold, or a count
    # above the batch's, chooses places it doesn't hold, which are refused.
    cells: tuple[Cell, ...] | None
    tasks_per_cell: int | None


@dataclass(frozen=True)
class _Chosen:
    """The places a render takes, and the unfilled ones it leaves out."""

    places: tuple[TaskPlace, ...]
    unfilled: tuple[TaskPlace, ...]


def render_batch(
    benchmark: Benchmark,
    batch: Path,
    places: CellsAndCount | Sequence[TaskPlace] | None,
    renderer: Renderer,
    client: RecordingClient,
    workers: Workers | None = None,
    *,
    rebuild: Rebuild = checked_rebuild,
) -> RenderSummary:
    """Render each place's task to its dialogue twin; what was rendered."""

    # Refused before anything is written or called, so no work is paid for a
    # run that would stop.
    with refusing(batch):
        parameters = _complete_batch(batch)
        given = (
            _places_of(parameters, places)
            if isinstance(places, CellsAndCount)
            else places
        )
        chosen = _places_to_render(batch, parameters, given)
        remove_temporary_files(batch)

    job = partial(_render, benchmark, batch, renderer, client, rebuild)
    result = run_pass(batch, Pass.RENDER, chosen.places, job, workers)

    # Only once the run has returned: a run that raised leaves the log as
    # the last finished pass wrote it, as a stopped build leaves none.
    with stopping(batch):
        rebuild_regeneration_log(batch, parameters)

    return RenderSummary(
        rendered=tuple(place for place, rendered in result.done if rendered),
        render_failed=tuple(
            place for place, rendered in result.done if not rendered
        ),
        skipped=result.skipped,
        unfilled=chosen.unfilled,
    )


def render_input(benchmark: Benchmark, rebuilt: CheckedRebuild) -> RenderInput:
    """What a renderer is handed for the rebuilt task."""

    # Handed the merged log, never the challenge, so no renderer sees the
    # target, the origins or the key.
    return RenderInput(
        merged_log=rebuilt.merged_log,
        pack=benchmark.pack,
        scenario_seed=rebuilt.parameters.key.seed,
    )


def cassette_label(benchmark: Benchmark, parameters: TaskParameters) -> str:
    """The label of the cassette the task of those parameters renders on."""

    # The render number every label holds: raising it would ask for a fresh
    # render without touching the recordings of this one. One for every
    # task until the benchmark carries a number per task.
    number = 0

    return f"{parameters.task_seed}/render/{number}"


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
    built = Pass.RENDER.before
    assert built is not None, "the render pass follows none"
    unmarked = not_done(batch, parameters, built)
    if unmarked:
        names = ", ".join(place_name(place) for place in unmarked)
        raise BatchRefusedError(
            f"{batch}: holds tasks without a build marker: {names};"
            " resume the build first"
        )

    return parameters


def _places_of(
    parameters: BatchParameters, choice: CellsAndCount
) -> list[TaskPlace]:
    """The places the cells and count choose, in or out of the batch."""

    chosen = replace(
        parameters,
        cells=parameters.cells if choice.cells is None else choice.cells,
        tasks_per_cell=parameters.tasks_per_cell
        if choice.tasks_per_cell is None
        else choice.tasks_per_cell,
    )

    return [place for place, _ in chosen.tasks()]


def _places_to_render(
    batch: Path, parameters: BatchParameters, given: Sequence[TaskPlace] | None
) -> _Chosen:
    """The places to render in batch order: those given, else every one fit."""

    order = [place for place, _ in parameters.tasks()]

    # Unfilled tasks are never taken, so a rebuild never meets one that now
    # builds.
    if given is None:
        unfit = {place for place in order if _unfit(batch, place) is not None}
        return _Chosen(
            places=tuple(place for place in order if place not in unfit),
            unfilled=tuple(place for place in order if place in unfit),
        )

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

    return _Chosen(
        places=tuple(place for place in order if place in wanted), unfilled=()
    )


def _unfit(batch: Path, place: TaskPlace) -> str | None:
    """Why the batch's task at that place can't be rendered; None if it can."""

    if not is_filled(batch, place):
        return "unfilled"

    return None


def _render(
    benchmark: Benchmark,
    batch: Path,
    renderer: Renderer,
    client: RecordingClient,
    rebuild: Rebuild,
    place: TaskPlace,
) -> bool:
    """Render the batch's task at that place, write its files; if rendered."""

    rebuilt = rebuild(benchmark, batch, place)
    parameters = rebuilt.parameters

    label = cassette_label(benchmark, parameters)
    with client.cassette(label) as cassette:
        rendering = renderer(render_input(benchmark, rebuilt), cassette)

    # A failed render has no dialogue, so the run marks the task done with
    # its build kept and no run renders it again. A rendered one's lines are
    # built before anything is written, so a rendering of the wrong length
    # leaves the task as the build left it.
    lines = (
        None
        if isinstance(rendering, RenderFailed)
        else dialogue_lines(rebuilt.merged_log.sessions, rendering.sessions)
    )

    write_render(
        batch,
        place,
        parameters,
        rendering.models,
        regeneration_records(parameters, rendering),
        lines,
    )

    return lines is not None
