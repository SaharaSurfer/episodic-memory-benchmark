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
