import pytest

from mbench.core.regeneration_log import RegenerationLog
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import task_parameters
from mbench.task_builder import Task, UnfilledTask, build_task
from tests.rendering.built_tasks import BATCH_SEED, PLACES


@pytest.fixture(scope="session")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="session")
def built(benchmark: Benchmark) -> dict[str, Task]:
    """The task at each of PLACES by name, built once for the test session."""

    return {
        name: _filled(
            build_task(
                benchmark,
                task_parameters(BATCH_SEED, place.cell, place.index),
                RegenerationLog(),
            )
        )
        for name, place in PLACES.items()
    }


def _filled(outcome: Task | UnfilledTask) -> Task:
    """The task, which every one of PLACES fills."""

    assert isinstance(outcome, Task)

    return outcome
