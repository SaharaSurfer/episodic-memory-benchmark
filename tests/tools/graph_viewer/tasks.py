from dataclasses import replace

from mbench.challenge.spec import Status
from mbench.config import Cell
from mbench.startup import Benchmark
from mbench.task import TaskParameters, task_parameters
from mbench.task_builder import Task, TaskBuilder
from tests.packs.finance.tasks import BATCH_SEED, WORKED_EXAMPLE


def filled_task(benchmark: Benchmark, parameters: TaskParameters) -> Task:
    """The task the parameters build, failing if it is left unfilled."""

    task = TaskBuilder().build(benchmark, parameters)
    assert isinstance(task, Task), task

    return task


def worked_example_as(
    benchmark: Benchmark, status: Status, index: int = 0
) -> Task:
    """A task of the worked example's cell under another status, by index."""

    sessions = benchmark.config.grid.num_sessions[0]
    cell = Cell(sessions, replace(WORKED_EXAMPLE, status=status))

    return filled_task(benchmark, task_parameters(BATCH_SEED, cell, index))
