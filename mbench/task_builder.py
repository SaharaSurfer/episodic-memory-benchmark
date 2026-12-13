from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.challenge.construction import (
    Challenge,
    ConstructionReport,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.config import BenchmarkConfig, Tiers
from mbench.core.records.log import Log
from mbench.core.records.seeds import fork_seed
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskParameters

# Scenario generation as the task builder calls it: a key, never a cell.
type ScenarioGeneration = Callable[
    [ScenarioKey, LoadedPack, Tiers], tuple[Log, GenerationReport]
]

# Challenge construction as the task builder calls it: the cell's spec and
# the task seed, never the key.
type ChallengeConstruction = Callable[
    [Log, LoadedPack, BenchmarkConfig, ChallengeSpec, int],
    Challenge | NoCandidateLeft,
]


class RedrawReason(StrEnum):
    """Why the task builder drew another backbone, a stable code."""

    # Challenge construction found no candidate that could take the cell.
    NO_CANDIDATE_LEFT = auto()


@dataclass(frozen=True)
class BackboneDraw:
    """One backbone a task was tried on, and how construction fared on it."""

    # The backbone's covariates, its key among them.
    generation: GenerationReport
    construction: ConstructionReport


@dataclass(frozen=True)
class Task:
    """A challenge on a backbone, and every backbone drawn to get there."""

    parameters: TaskParameters
    base_log: Log
    challenge: Challenge
    # In draw order; the last is the backbone the challenge is built on.
    draws: tuple[BackboneDraw, ...]


@dataclass(frozen=True)
class UnfilledTask:
    """A task no backbone up to its cap of draws could take."""

    parameters: TaskParameters
    draws: tuple[BackboneDraw, ...]


def generate_backbone(
    key: ScenarioKey, pack: LoadedPack, tiers: Tiers
) -> tuple[Log, GenerationReport]:
    """The base log and generation report, drawn with the Uniform chooser."""

    base_log, _, report = generate(key, pack, tiers, Uniform())

    return base_log, report


@dataclass(frozen=True)
class TaskBuilder:
    """How a task is built: its scenario generation and challenge construction.

    The defaults are production's; a test hands in its own to script either.
    """

    generation: ScenarioGeneration = generate_backbone
    construction: ChallengeConstruction = construct_challenge

    def build(
        self,
        benchmark: Benchmark,
        parameters: TaskParameters,
        draws: int | None = None,
    ) -> Task | UnfilledTask:
        """The task the parameters decide, or unfilled after that many draws."""

        config, pack = benchmark.config, benchmark.pack
        # A caller may ask for fewer draws than the config's; the caller, not
        # this method, bounds how many it asks for.
        cap = config.challenge.backbone_draws if draws is None else draws
        if cap < 1:
            raise ValueError(f"backbone draws need 1 or more, not {cap}")
        drawn: list[BackboneDraw] = []

        for draw in range(cap):
            # Only the key reaches scenario generation and only the cell and
            # task seed reach challenge construction, so neither sees the
            # other's half.
            key = _backbone_key(parameters, draw)
            base_log, report = self.generation(key, pack, config.tiers)
            outcome = self.construction(
                base_log, pack, config, parameters.spec, parameters.task_seed
            )
            drawn.append(BackboneDraw(report, outcome.report))

            if isinstance(outcome, Challenge):
                return Task(parameters, base_log, outcome, tuple(drawn))

        return UnfilledTask(parameters, tuple(drawn))


def regeneration_records(
    task: Task | UnfilledTask,
) -> tuple[RegenerationRecord[TaskParameters], ...]:
    """The task's regeneration records, in the order its build made them."""

    parameters = task.parameters
    last = len(task.draws) - 1
    records: list[RegenerationRecord[TaskParameters]] = []

    for number, draw in enumerate(task.draws):
        # The draw's construction retries happened before it was judged, so
        # they come before its backbone record.
        records.extend(
            RegenerationRecord(parameters, retry)
            for retry in draw.construction.retries
        )
        if number > 0:
            # Only a filled task's last draw took the cell.
            built = isinstance(task, Task) and number == last
            records.append(_redraw_record(parameters, built))

    return tuple(records)


def build_batch(
    benchmark: Benchmark,
    batch: BatchParameters,
    builder: TaskBuilder = TaskBuilder(),
) -> tuple[tuple[Task | UnfilledTask, ...], RegenerationLog[TaskParameters]]:
    """Each cell's tasks, cell by cell, and the batch's regeneration log."""

    tasks = tuple(
        builder.build(benchmark, parameters) for _, parameters in batch.tasks()
    )

    regeneration_log = RegenerationLog[TaskParameters]()
    for task in tasks:
        for record in regeneration_records(task):
            regeneration_log.add(record)

    return tasks, regeneration_log


def _backbone_key(parameters: TaskParameters, draw: int) -> ScenarioKey:
    """The key of the task's backbone draw of that number, from 0."""

    if draw == 0:
        return parameters.key

    # Forked from the task seed, so a redraw differs between two tasks that
    # share a scenario seed.
    seed = fork_seed(parameters.task_seed, "backbone", draw)

    return ScenarioKey(seed, parameters.key.num_sessions)


def _redraw_record(
    parameters: TaskParameters, built: bool
) -> RegenerationRecord[TaskParameters]:
    """The regeneration-log record of one backbone drawn after the first."""

    retry = Retry(
        stage=Stage.TASK_BUILDER,
        level=Level.BACKBONE,
        reason=RedrawReason.NO_CANDIDATE_LEFT,
        outcome=Outcome.SUCCEEDED if built else Outcome.FAILED,
        # A new backbone changes everything the task holds.
        changes_content=True,
    )

    return RegenerationRecord(parameters, retry)
