from collections.abc import Sequence
from functools import partial
from pathlib import Path

from mbench.batch_directory import (
    Pass,
    SavedTaskError,
    batch_file,
    is_done,
    metadata,
    place_name,
    remove_temporary_files,
    write_dialogue,
    write_render_report,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.core.regeneration_log import RegenerationLog
from mbench.pass_run import Workers, run_pass
from mbench.rendering.dialogue_twin import dialogue_lines
from mbench.rendering.renderer import Rendered, Renderer, RenderInput
from mbench.startup import Benchmark
from mbench.task import TaskParameters, TaskPlace
from mbench.task_builder import Task, build_task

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

    remove_temporary_files(batch)
    # By default every filled task the build has marked, in batch order.
    if places is None:
        places = _filled_and_built(batch)

    job = partial(_render, benchmark, batch, renderer, client)
    run_pass(batch, Pass.RENDER, places, job, workers)


def _filled_and_built(batch: Path) -> list[TaskPlace]:
    """The batch's filled tasks marked built, in batch order."""

    found = batch_file(batch)
    if found is None:
        raise SavedTaskError(f"{batch}: no batch here")

    # Read through the metadata alone: a task ended on a backbone is filled.
    return [
        place
        for place, _ in found.parameters.tasks()
        if is_done(batch, place, Pass.BUILD)
        and metadata(batch, place).ended_on_scenario_seed is not None
    ]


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
    if not isinstance(task, Task):
        raise ValueError(f"{place_name(place)} no longer builds")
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
    if not isinstance(rendering, Rendered) or rendering.retries:
        raise NotImplementedError("only a rendering with no retry is saved")

    # Built before anything is written, so a rendering of the wrong length
    # leaves the task as the build left it.
    lines = dialogue_lines(merged_log.sessions, rendering.sessions)
    write_render_report(batch, place, rendering.models)
    write_dialogue(batch, place, lines)
