from collections.abc import Iterator
from dataclasses import dataclass

from mbench.challenge.spec import ChallengeSpec
from mbench.config import Cell
from mbench.core.records.seeds import fork_seed
from mbench.scenario.key import ScenarioKey


@dataclass(frozen=True)
class TaskParameters:
    """A task's cell and seeds: logged whole, given whole to no phase."""

    # Scenario generation's only input from the task.
    key: ScenarioKey
    # Challenge construction's only input from the cell.
    spec: ChallengeSpec
    # Drives challenge construction's draws and the session dates.
    task_seed: int

    @property
    def cell(self) -> Cell:
        """The grid cell the task was built for."""

        return Cell(self.key.num_sessions, self.spec)


@dataclass(frozen=True)
class TaskPlace:
    """Where a task sits in its batch: its cell, and its index there."""

    cell: Cell
    # The task's index in its cell, from 0.
    index: int


@dataclass(frozen=True)
class BatchParameters:
    """What decides a batch's every task, and the order they come in."""

    batch_seed: int
    # In the order the batch was given them, which is the batch's order.
    cells: tuple[Cell, ...]
    tasks_per_cell: int

    def tasks(self) -> Iterator[tuple[TaskPlace, TaskParameters]]:
        """Each task's place and parameters in the batch's order, by cell."""

        for cell in self.cells:
            for index in range(self.tasks_per_cell):
                yield (
                    TaskPlace(cell, index),
                    task_parameters(self.batch_seed, cell, index),
                )


def task_parameters(batch_seed: int, cell: Cell, index: int) -> TaskParameters:
    """The parameters of a batch's task of that index, from 0, in the cell."""

    spec = cell.spec
    task_seed = fork_seed(
        batch_seed,
        cell.num_sessions,
        spec.versions,
        spec.mode.value,
        spec.lures,
        spec.status.value,
        spec.hops,
        index,
    )

    return seeded_task(cell, task_seed)


def seeded_task(cell: Cell, task_seed: int) -> TaskParameters:
    """The parameters of the cell's task with that task seed."""

    # Forked from the task seed, so every task, in any cell, starts on a
    # backbone of its own.
    return task_on(cell, fork_seed(task_seed, "scenario"), task_seed)


def task_on(cell: Cell, scenario_seed: int, task_seed: int) -> TaskParameters:
    """The cell's task with that task seed, on that scenario seed's backbone."""

    return TaskParameters(
        ScenarioKey(scenario_seed, cell.num_sessions), cell.spec, task_seed
    )
