from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

from mbench.batch_directory import (
    Pass,
    SavedTaskError,
    batch_file,
    is_done,
    mark_done,
    not_done,
    place_name,
    remove_later,
)
from mbench.task import BatchParameters, TaskPlace


class PassStoppedError(Exception):
    """A pass that stopped short of its end; says why and how to go on."""


class BatchRefusedError(PassStoppedError):
    """A batch directory a pass can't work on as asked; nothing started."""


# Both errors hand their parts to the base class, so each pickles whole.
# Each names its item as the run's caller does; a pass's item is a place.
class TaskFailedError(PassStoppedError):
    """An item whose job raised; names it and the cause."""

    def __init__(self, item: object, name: str, cause: Exception) -> None:
        """Hold the item, its name and the error its job raised."""

        super().__init__(item, name, cause)
        self.item = item
        self.name = name
        self.cause = cause

    @property
    def place(self) -> object:
        """The item, which for a pass is the task's place."""

        return self.item

    def __str__(self) -> str:
        """The item's name, then the error's type and message."""

        return f"{self.name}: {type(self.cause).__name__}: {self.cause}"


class TaskInterruptedError(KeyboardInterrupt):
    """An interrupt that came while an item's job ran; names it."""

    def __init__(self, item: object, name: str) -> None:
        """Hold the item the interrupt stopped, and its name."""

        super().__init__(item, name)
        self.item = item
        self.name = name

    @property
    def place(self) -> object:
        """The item, which for a pass is the task's place."""

        return self.item

    def __str__(self) -> str:
        """The item's name, and that it was interrupted."""

        return f"{self.name}: interrupted"


@dataclass(frozen=True)
class RunResult[I, T]:
    """What a run did: each item done, with its job's value, and skipped."""

    # Both in the order of the items the run was given.
    done: tuple[tuple[I, T], ...]
    # Done already, so the run left them alone.
    skipped: tuple[I, ...]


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


def complete_batch(batch: Path) -> BatchParameters:
    """The batch the directory holds, refused unless its build is complete."""

    # Every pass after the build reads what the whole build wrote, such as
    # the regeneration log rebuilt from every build report, so a batch whose
    # build stopped part-way is taken by none.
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
    unmarked = not_done(batch, parameters, Pass.BUILD)
    if unmarked:
        names = ", ".join(place_name(place) for place in unmarked)
        raise BatchRefusedError(
            f"{batch}: holds tasks without a build marker: {names};"
            " resume the build first"
        )

    return parameters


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
) -> RunResult[TaskPlace, T]:
    """Run the job on each place not yet done for the pass, marking each."""

    # No job has started yet, so an interrupt here needs to name no place.
    pending = {place for place in places if not is_done(batch, place, pass_)}
    # A place done again asks for every later pass again, so what those
    # wrote goes before any job, which may raise, starts. A place this run
    # never reaches had its later passes' files stale already: the pass
    # before them isn't done for it.
    with refusing(batch):
        for place in places:
            if place in pending:
                remove_later(batch, place, pass_)

    def mark(place: TaskPlace) -> None:
        """Mark the place done for the pass, a file's error stopping it."""

        with stopping(batch):
            mark_done(batch, place, pass_)

    # Done as the markers read before any removal.
    return run_items(
        places,
        lambda place: place not in pending,
        mark,
        job,
        workers,
        place_name,
    )


def run_items[I, T](
    items: Sequence[I],
    is_item_done: Callable[[I], bool],
    mark: Callable[[I], None],
    job: Callable[[I], T],
    workers: Workers | None,
    name: Callable[[I], str],
) -> RunResult[I, T]:
    """Run the job on each item not yet done, marking each as it returns."""

    # No job has started yet, so an interrupt here needs to name no item.
    to_do = [item for item in items if not is_item_done(item)]
    skipped = tuple(item for item in items if item not in to_do)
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

    # An item is marked only once its job has returned, so every run resumes
    # the last: a job that raises stays unmarked, and every item before the
    # first not started is done.
    while True:
        # An interrupt only stops new jobs starting, wherever it lands: the
        # ones running finish and are marked. A future leaves `running` once
        # its outcome is kept, so one whose marking an interrupt cut short is
        # kept again the next time round. One that lands inside `submit`
        # loses that future: its item counts as not started, and its job,
        # if it runs, goes unmarked and is done again on a resume. A caller
        # whose executor must not be interrupted there makes it ignore the
        # interrupt.
        try:
            while (
                len(running) < workers.slots
                and started < len(to_do)
                and not (stopped or interrupted)
            ):
                item = to_do[started]
                # Named here, so a worker process needs no naming function.
                future = workers.executor.submit(
                    _run_job, job, item, name(item)
                )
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
                    mark(to_do[running[future]])
                    values[running[future]] = future.result()
                del running[future]
        except KeyboardInterrupt:
            interrupted = True

    # The first job to stop in the items' order, whichever finished first,
    # so the error is the one a single job would have raised.
    if stopped:
        raise stopped[min(stopped)]

    # An interrupt that came once every item had started stopped nothing.
    if interrupted and started < len(to_do):
        item = to_do[started]
        raise TaskInterruptedError(item, name(item))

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


def _run_job[I, T](job: Callable[[I], T], item: I, name: str) -> T:
    """Run the job on the item, its error or interrupt naming the item."""

    try:
        return job(item)
    except Exception as error:
        raise TaskFailedError(item, name, error) from error
    except KeyboardInterrupt as interrupt:
        raise TaskInterruptedError(item, name) from interrupt
