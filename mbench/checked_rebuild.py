from dataclasses import dataclass
from pathlib import Path

from mbench.batch_directory import compare, metadata
from mbench.challenge.construction import construct_challenge
from mbench.core.records.log import Log
from mbench.core.regeneration_log import RegenerationLog
from mbench.saved_task import Agreement, Comparison
from mbench.startup import Benchmark
from mbench.task import TaskParameters, TaskPlace
from mbench.task_builder import ChallengeConstruction as ChallengeConstruction
from mbench.task_builder import ScenarioGeneration as ScenarioGeneration
from mbench.task_builder import Task, build_task
from mbench.task_builder import generate_backbone as generate_backbone


class RebuildMismatchError(ValueError):
    """A task whose rebuild isn't the task saved; names the fields."""

    def __init__(self, comparison: Comparison) -> None:
        """Hold how the rebuild stands to the saved task."""

        super().__init__(comparison)
        self.comparison = comparison

    def __str__(self) -> str:
        """How the rebuild stands, with the names of the differing fields."""

        comparison = self.comparison
        if comparison.agreement is Agreement.NO_LONGER_BUILDS:
            return "the saved task no longer builds"
        if comparison.agreement is Agreement.NOW_BUILDS:
            return "the saved task was unfilled and now builds"

        named = [
            f"{part}.{name}"
            for part, names in (
                ("target_spec", comparison.target_spec),
                ("evaluation_key", comparison.evaluation_key),
                ("metadata", comparison.metadata),
            )
            for name in names
        ]
        return f"the rebuild differs from the saved task in {', '.join(named)}"


@dataclass(frozen=True)
class CheckedRebuild:
    """What a saved task's matching rebuild hands on: none of its key."""

    parameters: TaskParameters
    merged_log: Log


def checked_rebuild(
    benchmark: Benchmark,
    batch: Path,
    place: TaskPlace,
    generation: ScenarioGeneration = generate_backbone,
    construction: ChallengeConstruction = construct_challenge,
) -> CheckedRebuild:
    """The batch's saved task at that place rebuilt quickly, if it matches."""

    rebuild = metadata(batch, place).quick_rebuild
    # A throwaway log: the build's records are saved in its report already.
    task = build_task(
        benchmark,
        rebuild.parameters,
        RegenerationLog[TaskParameters](),
        generation,
        construction,
        draws=rebuild.draws,
    )

    # Compared inside the batch directory, so only how the two agree and the
    # names of the fields reach here, never a value of the key.
    comparison = compare(benchmark, batch, place, rebuild, task)
    if comparison.agreement is not Agreement.MATCHES:
        raise RebuildMismatchError(comparison)
    assert isinstance(task, Task), "a quick rebuild that matches is filled"

    # The merged log alone leaves, never the challenge, so no caller holds
    # the target, the origins or the key.
    return CheckedRebuild(rebuild.parameters, task.challenge.merged_log)
