import multiprocessing
import signal
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from mbench.batch_directory import (
    BatchFile,
    Pass,
    batch_file,
    cell_name,
    close_batch,
    is_filled,
    not_done,
    open_batch,
    rebuild_regeneration_log,
    remove_temporary_files,
    reopen_batch,
    write_task,
)
from mbench.challenge.construction import construct_challenge
from mbench.config import BenchmarkConfig, Cell
from mbench.core.regeneration_log import RegenerationLog
from mbench.pass_run import (
    BatchRefusedError,
    RunResult,
    Workers,
    refusing,
    run_pass,
    stopping,
)
from mbench.startup import Benchmark, reload_benchmark
from mbench.task import (
    BatchParameters,
    TaskParameters,
    TaskPlace,
    task_parameters,
)
from mbench.task_builder import (
    ChallengeConstruction,
    ScenarioGeneration,
    Task,
    build_task,
    generate_backbone,
)


@dataclass(frozen=True)
class BuildSummary:
    """What a build did, each by its tasks' places in batch order."""

    built: tuple[TaskPlace, ...]
    # Built by an earlier run, so this one left them alone.
    skipped: tuple[TaskPlace, ...]
    # Of the batch's every task, built now or before, those no backbone took.
    unfilled: tuple[TaskPlace, ...]


@dataclass(frozen=True)
class CompleteAlready:
    """A resume that found the batch complete: it did nothing."""


def write_batch(
    benchmark: Benchmark,
    batch: BatchParameters,
    out: Path,
    generation: ScenarioGeneration = generate_backbone,
    construction: ChallengeConstruction = construct_challenge,
    resume: bool = False,
    jobs: int = 1,
) -> BuildSummary | CompleteAlready:
    """Build each cell's tasks and save them; what was built, if anything."""

    # Refused before anything is written, so two batches never mix. A resume
    # goes on with the batch the directory holds, which must be this one.
    with refusing(out):
        if out.exists() and not out.is_dir():
            raise BatchRefusedError(f"{out}: is no directory")
        if resume:
            found = _batch_to_resume(out, batch)
            if found.complete:
                if not not_done(out, found.parameters, Pass.BUILD):
                    return CompleteAlready()
                # A deleted marker asks for its task's build again. Renamed
                # before any other write, so a resume stopped part-way
                # leaves an ordinary partial batch.
                reopen_batch(out)
            remove_temporary_files(out)
        else:
            if out.exists() and any(out.iterdir()):
                raise BatchRefusedError(f"{out}: holds files already")
            open_batch(out, batch)

    # The run skips a task once its marker exists, so a resume builds only
    # the rest, and stops at the first task to raise, so the ones before it
    # stay whole.
    places = [place for place, _ in batch.tasks()]
    job = partial(_build, out, batch.batch_seed)
    builder = _Builder(benchmark, generation, construction)
    # A batch of no task has no worker to give a slot, so it runs as one job.
    result: RunResult[bool]
    if jobs == 1 or not places:
        with _building(builder):
            result = run_pass(out, Pass.BUILD, places, job, None)
    # More jobs build in worker processes, each handed the callables, which
    # must then pickle: the real ones do, a test's closure doesn't.
    else:
        size = min(jobs, len(places))
        with _spawning_pool(size, builder.worker_start()) as pool:
            result = run_pass(out, Pass.BUILD, places, job, Workers(pool, size))

    with stopping(out):
        summary = _summary(out, places, result)
        # Before the batch is marked whole, so a complete batch's log always
        # reads.
        rebuild_regeneration_log(out, batch)
        close_batch(out)

    return summary


def _summary(
    out: Path, places: list[TaskPlace], result: RunResult[bool]
) -> BuildSummary:
    """What the build's run did, with the batch's unfilled tasks."""

    # A skipped task was built by an earlier run, so only its metadata says
    # whether it is filled; a built one's job said.
    filled = dict(result.done)
    for place in result.skipped:
        filled[place] = is_filled(out, place)

    return BuildSummary(
        built=tuple(place for place, _ in result.done),
        skipped=result.skipped,
        unfilled=tuple(place for place in places if not filled[place]),
    )


@dataclass(frozen=True)
class _Builder:
    """What a task is built with, but its place: one per process."""

    benchmark: Benchmark
    generation: ScenarioGeneration
    construction: ChallengeConstruction

    def worker_start(self) -> "_WorkerStart":
        """What a worker starts from to build as this builder does."""

        return _WorkerStart(
            self.benchmark.config, self.generation, self.construction
        )


# The builder of the process the job runs in: set for one job's run, or as a
# worker process starts.
_builder: _Builder | None = None


@contextmanager
def _building(builder: _Builder) -> Iterator[None]:
    """Build with the builder in this process while inside."""

    global _builder
    previous, _builder = _builder, builder
    try:
        yield
    finally:
        _builder = previous


def _build(out: Path, seed: int, place: TaskPlace) -> bool:
    """Build the batch's task at that place and write its files; if filled."""

    assert _builder is not None, "a job in a process with no builder"
    builder = _builder

    # A log of its own, so the task's file holds the records it logged,
    # whatever process built the tasks before it.
    regeneration_log = RegenerationLog[TaskParameters]()
    task = build_task(
        builder.benchmark,
        task_parameters(seed, place.cell, place.index),
        regeneration_log,
        builder.generation,
        builder.construction,
    )
    write_task(
        builder.benchmark, out, seed, place, task, regeneration_log.records
    )

    return isinstance(task, Task)


@dataclass(frozen=True)
class _WorkerStart:
    """What a worker process starts from: all of it pickles."""

    config: BenchmarkConfig
    generation: ScenarioGeneration
    construction: ChallengeConstruction


def _start_worker(start: _WorkerStart) -> None:
    """Load the benchmark of a worker process once, as it starts."""

    global _builder
    # Ignored from its spawn on (see `_SpawningPool`); set again here, so a
    # worker ignores an interrupt however it was spawned.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _builder = _Builder(
        reload_benchmark(start.config), start.generation, start.construction
    )


class _SpawningPool(ProcessPoolExecutor):
    """A process pool whose workers can't die of an interrupt as they spawn."""

    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        """Hand the job on, ignoring an interrupt while a worker spawns."""

        # A worker is spawned as a job is handed to it; one that inherits the
        # ignored interrupt can't die of the terminal's Ctrl-C while it
        # starts, which would break the pool.
        with _interrupts_ignored():
            return super().submit(fn, *args, **kwargs)


def _spawning_pool(size: int, start: _WorkerStart) -> _SpawningPool:
    """A pool of that many worker processes, each started from the start."""

    # Spawned, never forked, so a worker holds nothing of the parent's state
    # but what it is given.
    return _SpawningPool(
        size,
        multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(start,),
    )


@contextmanager
def _interrupts_ignored() -> Iterator[None]:
    """Ignore an interrupt while inside, in this process and any it spawns."""

    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _batch_to_resume(out: Path, batch: BatchParameters) -> BatchFile:
    """The batch the directory holds, refused unless it is the one named."""

    found = batch_file(out)
    if found is None:
        raise BatchRefusedError(f"{out}: holds no batch to resume")

    saved = found.parameters
    differences = [
        f"its {name} {verb} {there}, not {here}"
        for name, verb, there, here in (
            ("seed", "is", saved.batch_seed, batch.batch_seed),
            (
                "cells",
                "are",
                _cell_names(saved.cells),
                _cell_names(batch.cells),
            ),
            (
                "tasks per cell",
                "are",
                saved.tasks_per_cell,
                batch.tasks_per_cell,
            ),
        )
        if there != here
    ]
    if differences:
        raise BatchRefusedError(
            f"{out}: holds another batch: {'; '.join(differences)}"
        )

    return found


def _cell_names(cells: Iterable[Cell]) -> str:
    """The cells as a message lists them, by their directories' names."""

    return ", ".join(cell_name(cell) for cell in cells)
