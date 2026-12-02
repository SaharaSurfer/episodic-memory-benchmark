from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from enum import StrEnum, auto
from time import perf_counter


class Step(StrEnum):
    """A step of making a viewer export, in the order the steps run."""

    BACKBONE = auto()
    CHALLENGE = auto()


class Stopwatch:
    """The milliseconds spent on each step, a step's runs summed."""

    def __init__(self) -> None:
        """Start with no step timed."""

        self.spent: dict[Step, float] = {}

    @contextmanager
    def step(
        self, step: Step, excluding: Step | None = None
    ) -> Generator[None]:
        """Add the block's time to the step's, less that of a step inside."""

        start, inner = perf_counter(), self._spent_on(excluding)
        try:
            yield
        finally:
            ms = (perf_counter() - start) * 1000
            ms -= self._spent_on(excluding) - inner
            self.spent[step] = self._spent_on(step) + ms

    def _spent_on(self, step: Step | None) -> float:
        """The milliseconds spent on the step so far, 0 for none."""

        return self.spent.get(step, 0.0) if step is not None else 0.0

    def timed[**P, R](self, step: Step, work: Callable[P, R]) -> Callable[P, R]:
        """The work, its every run timed as the step."""

        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            """Do the work, timing it."""

            with self.step(step):
                return work(*args, **kwargs)

        return run


def server_timing(spent: Mapping[Step, float], cached: bool) -> str:
    """A Server-Timing header value for the steps' times, in step order."""

    # A kept answer gives the times it took when it was made, marked so.
    desc = ';desc="cached"' if cached else ""

    return ", ".join(
        f"{step};dur={spent[step]:.1f}{desc}" for step in Step if step in spent
    )
