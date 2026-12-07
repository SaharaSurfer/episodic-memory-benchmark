from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from dataclasses import dataclass
from pathlib import Path

from mbench.batch_directory import (
    Pass,
    is_done,
    mark_done,
    place_name,
    remove_later,
)
from mbench.task import TaskPlace


# Both errors hand their parts to the base class, so each pickles whole.
class TaskFailedError(Exception):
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
class Workers:
    """An executor, and how many jobs the run may hand it at once."""

    executor: Executor
    slots: int

    def __post_init__(self) -> None:
        """Refuse a slot count with no slot, which would run nothing."""

        if self.slots < 1:
            raise ValueError(f"{self.slots} slots: at least one is needed")


def run_pass(
    batch: Path,
    pass_: Pass,
    places: Sequence[TaskPlace],
    job: Callable[[TaskPlace], None],
    workers: Workers | None,
) -> None:
    """Run the job on each place not yet done for the pass, marking each."""

    # No job has started yet, so an interrupt here needs to name no place.
    to_do = [place for place in places if not is_done(batch, place, pass_)]
    # A place done again asks for every later pass again, so what those
    # wrote goes before any job, which may raise, starts. A place this run
    # never reaches had its later passes' files stale already: the pass
    # before them isn't done for it.
    for place in to_do:
        remove_later(batch, place, pass_)
    # One job at a time goes through the same loop, so it keeps the same
    # rules wherever an interrupt lands.
    if workers is None:
        workers = Workers(_CallingThread(), 1)

    # Each running job's position in `to_do`.
    running: dict[Future[None], int] = {}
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
                    mark_done(batch, to_do[running[future]], pass_)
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


def _run_job(job: Callable[[TaskPlace], None], place: TaskPlace) -> None:
    """Run the job on the place, its error or interrupt naming the place."""

    try:
        job(place)
    except Exception as error:
        raise TaskFailedError(place, error) from error
    except KeyboardInterrupt as interrupt:
        raise TaskInterruptedError(place) from interrupt
