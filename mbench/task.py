from dataclasses import dataclass

from mbench.challenge.spec import ChallengeSpec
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
