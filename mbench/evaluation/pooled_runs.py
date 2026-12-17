from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mbench.evaluation.evaluation_config import CallPath, EvaluationConfig
from mbench.evaluation.run_directory import (
    AnswerRecord,
    BlockedRecord,
    EndedBatch,
    LeftOut,
    check_run_of,
    read_answers,
    read_ended_batches,
    walk,
)
from mbench.evaluation.units import Unit
from mbench.pass_run import BatchRefusedError, complete_batch, refusing
from mbench.task import BatchParameters, TaskParameters, TaskPlace


@dataclass(frozen=True)
class BatchRun:
    """A batch and an evaluation run of it, pooled with any others given."""

    batch: Path
    run: Path


@dataclass(frozen=True)
class LeftOutTask:
    """A task of a batch that no Subject answers, and why."""

    batch: Path
    place: TaskPlace
    reason: LeftOut


@dataclass(frozen=True)
class RenderedTask:
    """A task of a batch that the Subjects answer, so it has a dialogue twin."""

    batch: Path
    place: TaskPlace
    parameters: TaskParameters


@dataclass(frozen=True)
class RunUnit:
    """A unit of a run, named with the run that owes it."""

    run: Path
    unit: Unit


@dataclass(frozen=True)
class PooledAnswer:
    """One record of a run, with the task it answers and who answered."""

    # The place of its batch among those given: two batches' places may
    # coincide.
    batch_at: int
    place: TaskPlace
    subject: str
    record: AnswerRecord


@dataclass(frozen=True)
class PooledBlock:
    """One blocked record of a run, with the task it was and who read it."""

    # As a pooled answer's.
    batch_at: int
    place: TaskPlace
    subject: str
    record: BlockedRecord


@dataclass(frozen=True)
class PooledBatch:
    """A batch that ended in a run, with the place of its pair."""

    # As a pooled answer's: the custom ids are matched within a pair.
    batch_at: int
    batch: EndedBatch


@dataclass(frozen=True)
class PooledRuns:
    """What the pairs' runs hold: answers, tasks left out and units owed."""

    # In the order given.
    pairs: tuple[BatchRun, ...]
    # In the pairs' order, then batch order, then the config's Subject order.
    answers: tuple[PooledAnswer, ...]
    # Apart from the answers, so no count over answer classes meets one;
    # in the answers' order.
    blocked: tuple[PooledBlock, ...]
    # Each in the pairs' order, then batch order.
    left_out: tuple[LeftOutTask, ...]
    rendered: tuple[RenderedTask, ...]
    # Within a task, in the config's Subject order.
    not_answered: tuple[RunUnit, ...]
    # Every unit the pairs' runs owe: those answered and those not yet.
    units: int
    # The batches' `num_sessions` levels, smallest first.
    levels: tuple[int, ...]


def read_runs(
    config: EvaluationConfig, pairs: Sequence[BatchRun]
) -> PooledRuns:
    """The config's Subjects' answers in the pairs' runs, each run checked."""

    names = [subject.name for subject in config.subjects]
    answers: list[PooledAnswer] = []
    blocked: list[PooledBlock] = []
    left_out: list[LeftOutTask] = []
    rendered: list[RenderedTask] = []
    not_answered: list[RunUnit] = []
    units = 0
    levels: set[int] = set()
    batches: dict[BatchParameters, Path] = {}
    for at, pair in enumerate(pairs):
        parameters = _parameters(pair, batches)
        levels.update(cell.num_sessions for cell in parameters.cells)

        with refusing(pair.batch):
            walked = walk(pair.batch, parameters, pair.run, names)
        for task in walked:
            if task.left_out is not None:
                left_out.append(
                    LeftOutTask(pair.batch, task.place, task.left_out)
                )
                continue
            rendered.append(RenderedTask(pair.batch, task.place, task.task))

            for unit, answered in task.units:
                units += 1
                if not answered:
                    not_answered.append(RunUnit(pair.run, unit))
                    continue
                for record in read_answers(pair.run, unit):
                    if isinstance(record, BlockedRecord):
                        blocked.append(
                            PooledBlock(at, unit.place, unit.subject, record)
                        )
                    else:
                        answers.append(
                            PooledAnswer(at, unit.place, unit.subject, record)
                        )

    return PooledRuns(
        pairs=tuple(pairs),
        answers=tuple(answers),
        blocked=tuple(blocked),
        left_out=tuple(left_out),
        rendered=tuple(rendered),
        not_answered=tuple(not_answered),
        units=units,
        levels=tuple(sorted(levels)),
    )


def read_ended(
    config: EvaluationConfig, pairs: Sequence[BatchRun]
) -> tuple[PooledBatch, ...]:
    """The batch-path Subjects' ended batches in the pairs' runs."""

    # In the pairs' order, then the config's Subject order, then by id.
    return tuple(
        PooledBatch(at, ended)
        for at, pair in enumerate(pairs)
        for subject in config.subjects
        if subject.path is CallPath.BATCH
        for ended in read_ended_batches(pair.run, subject.name)
    )


def _parameters(
    pair: BatchRun, batches: dict[BatchParameters, Path]
) -> BatchParameters:
    """The pair's batch's parameters, recorded in batches; its run checked."""

    with refusing(pair.batch):
        parameters = complete_batch(pair.batch)
    # The same tasks under two directories, a copy say, would count each
    # answer twice and pair a task with itself.
    earlier = batches.setdefault(parameters, pair.batch)
    if earlier != pair.batch:
        raise BatchRefusedError(
            f"{pair.batch}: is the batch {earlier} again; its answers would"
            " count twice"
        )
    with refusing(pair.run):
        check_run_of(pair.run, parameters)

    return parameters
