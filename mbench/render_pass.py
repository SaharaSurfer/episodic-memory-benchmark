from collections.abc import Sequence
from functools import partial
from pathlib import Path

from mbench.batch_directory import (
    BatchRefusedError,
    Pass,
    batch_file,
    metadata,
    not_done,
    place_name,
    rebuild_regeneration_log,
    remove_temporary_files,
    write_render,
)
from mbench.challenge.construction import construct_challenge
from mbench.checked_rebuild import (
    ChallengeConstruction,
    ScenarioGeneration,
    checked_rebuild,
    generate_backbone,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.pass_run import Workers, run_pass
from mbench.rendering.dialogue_twin import dialogue_lines
from mbench.rendering.renderer import (
    Renderer,
    RenderFailed,
    RenderInput,
    regeneration_records,
)
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskPlace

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
    *,
    generation: ScenarioGeneration = generate_backbone,
    construction: ChallengeConstruction = construct_challenge,
) -> None:
    """Render each place's task to its dialogue twin, marking each rendered."""

    # Refused before anything is written or called, so no work is paid for a
    # run that would stop.
    parameters = _complete_batch(batch)
    places = _places_to_render(batch, parameters, places)
    remove_temporary_files(batch)

    job = partial(
        _render, benchmark, batch, renderer, client, generation, construction
    )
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
    generation: ScenarioGeneration,
    construction: ChallengeConstruction,
    place: TaskPlace,
) -> None:
    """Render the batch's task at that place and write its files."""

    rebuilt = checked_rebuild(benchmark, batch, place, generation, construction)
    parameters = rebuilt.parameters

    # Handed the merged log, never the challenge, so no renderer sees the
    # target, the origins or the key.
    render_input = RenderInput(
        merged_log=rebuilt.merged_log,
        pack=benchmark.pack,
        scenario_seed=parameters.key.seed,
    )
    label = f"{parameters.task_seed}/render/{_RENDER_NUMBER}"
    with client.cassette(label) as cassette:
        rendering = renderer(render_input, cassette)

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
