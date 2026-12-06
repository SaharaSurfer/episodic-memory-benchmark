from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from pathlib import Path

from mbench.batch_directory import Pass, is_done, mark_done, place_name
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


def run_pass(
    batch: Path,
    pass_: Pass,
    places: Sequence[TaskPlace],
    job: Callable[[TaskPlace], None],
    executor: Executor | None,
) -> None:
    """Run the job on each place not yet done for the pass, marking each."""

    if executor is not None:
        raise NotImplementedError("a run on an executor")

    # A place is marked only once its job has returned, so every run resumes
    # the last: the first to raise stops the run, unmarked, and those before
    # it stay done.
    for place in places:
        if is_done(batch, place, pass_):
            continue
        _run_job(job, place)
        mark_done(batch, place, pass_)


def _run_job(job: Callable[[TaskPlace], None], place: TaskPlace) -> None:
    """Run the job on the place, its error or interrupt naming the place."""

    try:
        job(place)
    except Exception as error:
        raise TaskFailedError(place, error) from error
    except KeyboardInterrupt as interrupt:
        raise TaskInterruptedError(place) from interrupt
