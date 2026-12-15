import json
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path

from mbench.batch_directory import (
    Pass,
    cell_name,
    close_batch,
    mark_done,
    open_batch,
)
from mbench.build_pass import BuildSummary, CompleteAlready, write_batch
from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.saved_task import Metadata
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskPlace
from mbench.task_builder import TaskBuilder
from mbench.written_form import written_form

# The simplest cell: one version, asked with no time, no lures, no hop.
SIMPLEST = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=1,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    ),
)
# A cell whose tasks no backbone takes in the batch tests.
REFUSED = Cell(num_sessions=8, spec=replace(SIMPLEST.spec, versions=2))

# A dated cell of four versions asked through a hop, with two lures: its
# tasks fill the path, the lookalikes and the versions.
DATED_HOP_LURES = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=4,
        mode=Mode.DATED,
        lures=2,
        status=Status.ANSWERABLE,
        hops=1,
    ),
)
# A conflicting task, whose gold is a set of two amounts.
CONFLICTING = (
    replace(SIMPLEST, spec=replace(SIMPLEST.spec, status=Status.CONFLICTING)),
    1,
)
# An absent task with counted lures, so its absence has lure relations.
ABSENT = (
    replace(
        DATED_HOP_LURES,
        spec=replace(DATED_HOP_LURES.spec, status=Status.ABSENT),
    ),
    3,
)


def refusing_one_cell(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """Construction, finding no candidate for the refused cell only."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)
    if spec == REFUSED.spec:
        return NoCandidateLeft(outcome.report)

    return outcome


def mixed_cells(level: int) -> tuple[Cell, Cell]:
    """SIMPLEST and REFUSED at the level: a mixed batch's two cells."""

    return (
        replace(SIMPLEST, num_sessions=level),
        replace(REFUSED, num_sessions=level),
    )


def write_mixed_batch(
    benchmark: Benchmark,
    out: Path,
    seed: int,
    resume: bool = False,
    level: int = SIMPLEST.num_sessions,
) -> BuildSummary | CompleteAlready:
    """Write a batch of a filled cell and an unfilled one, two tasks each."""

    # A batch read under a config opens only its levels, so a caller may
    # write it at another than SIMPLEST's.
    return write_batch(
        benchmark,
        BatchParameters(seed, mixed_cells(level), 2),
        out,
        builder=TaskBuilder(construction=refusing_one_cell),
        resume=resume,
    )


def metadata_batch(
    path: Path,
    parameters: BatchParameters,
    unfilled: Collection[TaskPlace] = (),
    render_failed: Collection[TaskPlace] = (),
) -> Path:
    """A complete batch of the parameters, its task files metadata alone."""

    # A report reads only the batch's parameters, its markers and each
    # task's metadata, so nothing is built.
    open_batch(path, parameters)
    for place, task in parameters.tasks():
        metadata = Metadata(
            cell=place.cell,
            index=place.index,
            batch_seed=parameters.batch_seed,
            task_seed=task.task_seed,
            first_scenario_seed=1,
            ended_on_scenario_seed=None if place in unfilled else 1,
            backbone_draws=1,
        )
        task_file = path / "tasks" / cell_name(place.cell) / str(place.index)
        task_file.mkdir(parents=True)
        (task_file / "task.json").write_text(
            json.dumps({"metadata": written_form(metadata)})
        )
        mark_done(path, place, Pass.BUILD)
        # A render marker with no dialogue is a failed render.
        if place in render_failed:
            mark_done(path, place, Pass.RENDER)
    close_batch(path)

    return path
