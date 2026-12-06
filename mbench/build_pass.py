import multiprocessing
import signal
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    wait,
)
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from mbench.batch_directory import (
    BatchFile,
    Pass,
    batch_file,
    cell_name,
    close_batch,
    is_done,
    open_batch,
    place_name,
    read_regeneration_log,
    remove_temporary_files,
    write_regeneration_log,
    write_task,
)
from mbench.challenge.construction import construct_challenge
from mbench.config import BenchmarkConfig, Cell
from mbench.core.regeneration_log import RegenerationLog
from mbench.startup import Benchmark, reload_benchmark
from mbench.task import BatchParameters, TaskParameters, TaskPlace
from mbench.task_builder import (
    ChallengeConstruction,
    ScenarioGeneration,
    build_task,
    generate_backbone,
)


class BatchRefusedError(ValueError):
    """A batch that can't be written to its directory; names the directory."""


# Both errors hand their parts to the base class, so each pickles whole.
class TaskFailedError(Exception):
    """A task that raised as it was built or saved; names it and the cause."""

    def __init__(self, place: TaskPlace, cause: Exception) -> None:
        """Hold the task's place and the error it raised."""

        super().__init__(place, cause)
        self.place = place
        self.cause = cause

    def __str__(self) -> str:
        """The task's name, then the error's type and message."""

        return (
            f"{place_name(self.place)}: {type(self.cause).__name__}:"
            f" {self.cause}"
        )


class TaskInterruptedError(KeyboardInterrupt):
    """An interrupt that came while a task was built or saved; names it."""

    def __init__(self, place: TaskPlace) -> None:
        """Hold the place of the task the interrupt stopped."""

        super().__init__(place)
        self.place = place

    def __str__(self) -> str:
        """The task's name, and that it was interrupted."""

        return f"{place_name(self.place)}: interrupted"


def write_batch(
    benchmark: Benchmark,
    batch: BatchParameters,
    out: Path,
    generation: ScenarioGeneration = generate_backbone,
    construction: ChallengeConstruction = construct_challenge,
    resume: bool = False,
    jobs: int = 1,
) -> bool:
    """Build each cell's tasks and save them; whether all were saved already."""

    # Refused before anything is written, so two batches never mix. A resume
    # goes on with the batch the directory holds, which must be this one.
    if out.exists() and not out.is_dir():
        raise BatchRefusedError(f"{out}: is no directory")
    if resume:
        if _batch_to_resume(out, batch).complete:
            return True
        remove_temporary_files(out)
    else:
        if out.exists() and any(out.iterdir()):
            raise BatchRefusedError(f"{out}: holds files already")
        open_batch(out, batch)

    # A task is built once its marker exists, so a resume skips it.
    to_build = [
        (place, parameters)
        for place, parameters in batch.tasks()
        if not is_done(out, place, Pass.BUILD)
    ]
    if jobs == 1:
        # The first task to raise stops the batch, so none after it is
        # built, and the ones before it stay whole.
        for place, parameters in to_build:
            _save_task(
                benchmark,
                out,
                batch.batch_seed,
                place,
                parameters,
                generation,
                construction,
            )
    # More jobs build in worker processes, each handed the callables, which
    # must then pickle: the real ones do, a test's closure doesn't.
    elif to_build:
        _save_in_workers(
            _WorkerStart(benchmark.config, generation, construction),
            out,
            batch.batch_seed,
            to_build,
            jobs,
        )

    # Put together from the report files, never from the records in memory,
    # so its bytes don't depend on which run or process built which task.
    write_regeneration_log(out, batch)
    # Read back before the batch is marked whole, so a complete batch's log
    # always reads: two tasks may log one value under two enumerations, which
    # no one task's file shows.
    read_regeneration_log(out)
    close_batch(out)

    return False


def _save_task(
    benchmark: Benchmark,
    out: Path,
    seed: int,
    place: TaskPlace,
    parameters: TaskParameters,
    generation: ScenarioGeneration,
    construction: ChallengeConstruction,
) -> None:
    """Build the batch's task at that place and save it, or name it raising."""

    try:
        # A log of its own, so the task's file holds the records it logged,
        # whatever process built the tasks before it.
        regeneration_log = RegenerationLog[TaskParameters]()
        task = build_task(
            benchmark, parameters, regeneration_log, generation, construction
        )
        write_task(benchmark, out, seed, place, task, regeneration_log.records)
    except Exception as error:
        raise TaskFailedError(place, error) from error
    except KeyboardInterrupt as interrupt:
        raise TaskInterruptedError(place) from interrupt


@dataclass(frozen=True)
class _WorkerStart:
    """What a worker process starts from: all of it pickles."""

    config: BenchmarkConfig
    generation: ScenarioGeneration
    construction: ChallengeConstruction


# A worker process's benchmark and callables, set once as it starts.
_worker: tuple[Benchmark, _WorkerStart] | None = None


def _start_worker(start: _WorkerStart) -> None:
    """Load the benchmark of a worker process once, as it starts."""

    global _worker
    # Ignored from its spawn on (see `_save_in_workers`); set again here, so
    # a worker ignores an interrupt however it was spawned.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _worker = (reload_benchmark(start.config), start)


def _save_in_worker(
    out: Path, seed: int, place: TaskPlace, parameters: TaskParameters
) -> None:
    """Build and save the task, in a worker process that has started."""

    assert _worker is not None, "a worker that has not started"
    benchmark, start = _worker
    _save_task(
        benchmark,
        out,
        seed,
        place,
        parameters,
        start.generation,
        start.construction,
    )


@contextmanager
def _interrupts_ignored() -> Iterator[None]:
    """Ignore an interrupt while inside, in this process and any it spawns."""

    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _save_in_workers(
    start: _WorkerStart,
    out: Path,
    seed: int,
    to_build: Sequence[tuple[TaskPlace, TaskParameters]],
    jobs: int,
) -> None:
    """Build and save the tasks in that many worker processes at most."""

    # Each running task's position in the batch's order.
    running: dict[Future[None], int] = {}
    failures: dict[int, TaskFailedError] = {}
    interrupted = False
    started = 0

    # Spawned, never forked, so a worker holds nothing of the parent's
    # state but what it is given.
    with ProcessPoolExecutor(
        min(jobs, len(to_build)),
        multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(start,),
    ) as pool:
        while True:
            # A task starts only when a job is free, and none after an error
            # or an interrupt: the ones running finish, and stay whole.
            while (
                len(running) < jobs
                and started < len(to_build)
                and not (failures or interrupted)
            ):
                place, parameters = to_build[started]
                # A worker is spawned as a task is handed to it; one that
                # inherits the ignored interrupt can't die of the terminal's
                # Ctrl-C while it starts, which would break the pool.
                with _interrupts_ignored():
                    future = pool.submit(
                        _save_in_worker, out, seed, place, parameters
                    )
                running[future] = started
                started += 1
            if not running:
                break

            # An interrupt only stops new tasks starting. A future leaves
            # `running` once its outcome is kept, so one that came between
            # the two is kept again on the next pass.
            try:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    error = future.exception()
                    if isinstance(error, TaskFailedError):
                        failures[running[future]] = error
                    elif error is not None:
                        raise error
                    del running[future]
            except KeyboardInterrupt:
                interrupted = True

    # The first failure in the batch's order, whichever finished first, so
    # the message is the one job's would be.
    if failures:
        raise failures[min(failures)]
    # Every task before the first not started is written, as with one job.
    # An interrupt that came once every task had started stopped nothing:
    # those finished, and the batch is closed as if it never came.
    if interrupted and started < len(to_build):
        place, _ = to_build[started]
        raise TaskInterruptedError(place)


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
