from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

from mbench.batch_directory import (
    Pass,
    SavedTaskError,
    is_done,
    mark_done,
    place_name,
    remove_later,
)
from mbench.task import TaskPlace


class PassStoppedError(Exception):
    """A pass that stopped short of its end; says why and how to go on."""


class BatchRefusedError(PassStoppedError):
    """A batch directory a pass can't work on as asked; nothing started."""


# Both errors hand their parts to the base class, so each pickles whole.
class TaskFailedError(PassStoppedError):
    """A task whose job raised; names it and the cause."""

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
    """An interrupt that came while a task's job ran; names it."""

    def __init__(self, place: TaskPlace) -> None:
        """Hold the place of the task the interrupt stopped."""

        super().__init__(place)
        self.place = place

    def __str__(self) -> str:
        """The task's name, and that it was interrupted."""

        return f"{place_name(self.place)}: interrupted"


@dataclass(frozen=True)
class RunResult[T]:
    """What a run did: each place done, with its job's value, and skipped."""

    # Both in the order of the places the run was given.
    done: tuple[tuple[TaskPlace, T], ...]
    # Done for the pass already, so the run left them alone.
    skipped: tuple[TaskPlace, ...]


def refusing(batch: Path) -> AbstractContextManager[None]:
    """Raise what reading or writing the batch raises as a refusal."""

    # Only before any task starts, so no task's work is lost.
    return _raising_as(batch, BatchRefusedError)


def stopping(batch: Path) -> AbstractContextManager[None]:
    """Raise what reading or writing the batch raises as a stopped pass."""

    return _raising_as(batch, PassStoppedError)


@contextmanager
def _raising_as(batch: Path, stopped: type[PassStoppedError]) -> Iterator[None]:
    """Raise a saved task's error or a file's as that kind of stop."""

    try:
        yield
    except SavedTaskError as error:
        raise stopped(str(error)) from error
    except OSError as error:
        raise stopped(_os_message(batch, error)) from error


def _os_message(batch: Path, error: OSError) -> str:
    """The file the error names, else the batch, and what went wrong."""

    return f"{error.filename or batch}: {error.strerror or error}"


@dataclass(frozen=True)
class Workers:
    """An executor, and how many jobs the run may hand it at once."""

    executor: Executor
    slots: int

    def __post_init__(self) -> None:
        """Refuse a slot count with no slot, which would run nothing."""

        if self.slots < 1:
            raise ValueError(f"{self.slots} slots: at least one is needed")


def run_pass[T](
    batch: Path,
    pass_: Pass,
    places: Sequence[TaskPlace],
    job: Callable[[TaskPlace], T],
    workers: Workers | None,
) -> RunResult[T]:
    """Run the job on each place not yet done for the pass, marking each."""

    # No job has started yet, so an interrupt here needs to name no place.
    to_do = [place for place in places if not is_done(batch, place, pass_)]
    skipped = tuple(place for place in places if place not in to_do)
    # A place done again asks for every later pass again, so what those
    # wrote goes before any job, which may raise, starts. A place this run
    # never reaches had its later passes' files stale already: the pass
    # before them isn't done for it.
    with refusing(batch):
        for place in to_do:
            remove_later(batch, place, pass_)
    # One job at a time goes through the same loop, so it keeps the same
    # rules wherever an interrupt lands.
    if workers is None:
        workers = Workers(_CallingThread(), 1)

    # Each running job's position in `to_do`.
    running: dict[Future[T], int] = {}
    # Each finished job's value, by its position in `to_do`.
    values: dict[int, T] = {}
    stopped: dict[int, TaskFailedError | TaskInterruptedError] = {}
    interrupted = False
    started = 0

    # A place is marked only once its job has returned, so every run resumes
    # the last: a job that raises stays unmarked, and every place before the
    # first not started is done.
    while True:
        # An interrupt only stops new jobs starting, wherever it lands: the
        # ones running finish and are marked. A future leaves `running` once
        # its outcome is kept, so one whose marking an interrupt cut short is
        # kept again the next time round. One that lands inside `submit`
        # loses that future: its place counts as not started, and its job,
        # if it runs, goes unmarked and is done again on a resume. A caller
        # whose executor must not be interrupted there makes it ignore the
        # interrupt.
        try:
            while (
                len(running) < workers.slots
                and started < len(to_do)
                and not (stopped or interrupted)
            ):
                future = workers.executor.submit(_run_job, job, to_do[started])
                running[future] = started
                started += 1
            if not running:
                break

            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                error = future.exception()
                if isinstance(error, TaskFailedError | TaskInterruptedError):
                    stopped[running[future]] = error
                elif error is not None:
                    # Not a job's error, such as a broken pool.
                    raise error
                else:
                    with stopping(batch):
                        mark_done(batch, to_do[running[future]], pass_)
                    values[running[future]] = future.result()
                del running[future]
        except KeyboardInterrupt:
            interrupted = True

    # The first job to stop in batch order, whichever finished first, so the
    # error is the one a single job would have raised.
    if stopped:
        raise stopped[min(stopped)]

    # An interrupt that came once every place had started stopped nothing.
    if interrupted and started < len(to_do):
        raise TaskInterruptedError(to_do[started])

    return RunResult(
        done=tuple((to_do[index], values[index]) for index in sorted(values)),
        skipped=skipped,
    )


class _CallingThread(Executor):
    """An executor that runs each job in the calling thread as it is handed."""

    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        """Run the job now; the future holds its result or its error."""

        future: Future[T] = Future()
        # Whatever it raises, as a pool's worker would keep it.
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)
        return future


def _run_job[T](job: Callable[[TaskPlace], T], place: TaskPlace) -> T:
    """Run the job on the place, its error or interrupt naming the place."""

    try:
        return job(place)
    except Exception as error:
        raise TaskFailedError(place, error) from error
    except KeyboardInterrupt as interrupt:
        raise TaskInterruptedError(place) from interrupt
