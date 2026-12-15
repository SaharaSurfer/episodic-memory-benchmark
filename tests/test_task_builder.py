from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto

import pytest
from hypothesis import event, given, settings

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell, Tiers, parse_config
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.packs.spec import LoadedPack
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskParameters, task_parameters
from mbench.task_builder import (
    RedrawReason,
    Task,
    TaskBuilder,
    UnfilledTask,
    build_batch,
    generate_backbone,
    regeneration_records,
)
from tests.benchmark_config import LEVEL, SMALL
from tests.challenge.writer import PACK, Writer
from tests.packs.base.values import HIGH, LOW
from tests.scenario.scripted import SEEDS, UNIFORM_TIERS

CONFIG = parse_config(SMALL)
BENCHMARK = Benchmark(CONFIG, PACK)

CAP = CONFIG.challenge.backbone_draws

# Two versions on one pair: a backbone of one version per pair has no
# candidate for it.
TWO_VERSIONS = ChallengeSpec(
    versions=2,
    mode=Mode.LATEST,
    lures=0,
    status=Status.ANSWERABLE,
    hops=0,
)

PARAMETERS = TaskParameters(
    key=ScenarioKey(seed=3, num_sessions=LEVEL),
    spec=TWO_VERSIONS,
    task_seed=11,
)


def _no_candidate() -> Log:
    """A telescope whose magnification was said once."""

    writer = Writer()
    writer.install(1, magnification=LOW)

    return writer.log


def _one_candidate() -> Log:
    """A telescope whose magnification went from low to high in session 2."""

    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)

    return writer.log


@dataclass
class ScriptedGeneration:
    """Scenario generation that hands out base logs in order, one per call."""

    base_logs: Sequence[Log]
    # The key each call was given, in call order.
    keys: list[ScenarioKey] = field(default_factory=list)

    def __call__(
        self, key: ScenarioKey, pack: LoadedPack, tiers: Tiers
    ) -> tuple[Log, GenerationReport]:
        """The next base log, with a report on the key it was given."""

        index = len(self.keys)
        self.keys.append(key)
        report = GenerationReport(key, sessions=(), live_caps={})

        return self.base_logs[min(index, len(self.base_logs) - 1)], report


def _build(
    generation: ScriptedGeneration,
    parameters: TaskParameters = PARAMETERS,
    benchmark: Benchmark = BENCHMARK,
    draws: int | None = None,
) -> tuple[Task | UnfilledTask, tuple[RegenerationRecord[TaskParameters], ...]]:
    builder = TaskBuilder(generation=generation)
    task = builder.build(benchmark, parameters, draws=draws)

    return task, regeneration_records(task)


def test_a_backbone_with_a_candidate_gives_a_task_on_its_first_draw() -> None:
    generation = ScriptedGeneration([_one_candidate()])

    task, records = _build(generation)

    assert isinstance(task, Task)
    assert task.parameters == PARAMETERS
    assert task.base_log == _one_candidate()
    assert len(task.draws) == 1
    assert generation.keys == [PARAMETERS.key]
    assert records == ()


def test_no_candidate_left_draws_a_new_backbone_and_builds_on_it() -> None:
    generation = ScriptedGeneration([_no_candidate(), _one_candidate()])

    task, records = _build(generation)

    assert isinstance(task, Task)
    assert task.base_log == _one_candidate()
    assert len(task.draws) == 2
    assert task.draws[0].construction.stratum is None
    assert task.draws[1].construction == task.challenge.report


def test_a_redraw_writes_one_record_that_changes_content() -> None:
    generation = ScriptedGeneration([_no_candidate(), _one_candidate()])

    _, records = _build(generation)

    (record,) = records
    assert record.task == PARAMETERS
    assert record.retry == Retry(
        stage=Stage.TASK_BUILDER,
        level=Level.BACKBONE,
        reason=RedrawReason.NO_CANDIDATE_LEFT,
        outcome=Outcome.SUCCEEDED,
        changes_content=True,
    )


def test_a_task_never_given_a_candidate_is_unfilled_at_the_cap() -> None:
    generation = ScriptedGeneration([_no_candidate()])

    task, records = _build(generation)

    assert isinstance(task, UnfilledTask)
    assert task.parameters == PARAMETERS
    assert len(generation.keys) == CAP
    assert len(task.draws) == CAP
    assert all(draw.construction.stratum is None for draw in task.draws)
    # The first draw is no retry; each one after it is, and fails.
    assert len(records) == CAP - 1
    assert all(record.retry.outcome is Outcome.FAILED for record in records)
    assert all(record.retry.changes_content for record in records)


def test_the_cap_is_the_configs() -> None:
    challenge = replace(CONFIG.challenge, backbone_draws=2)
    benchmark = replace(BENCHMARK, config=replace(CONFIG, challenge=challenge))
    generation = ScriptedGeneration([_no_candidate()])

    task, _ = _build(generation, benchmark=benchmark)

    assert isinstance(task, UnfilledTask)
    assert len(generation.keys) == 2


# One draw, fewer than the config's cap and more: the caller bounds them.
@pytest.mark.parametrize("draws", [1, CAP - 1, CAP + 1])
def test_a_task_with_no_candidate_stops_at_the_draws_asked(draws: int) -> None:
    generation = ScriptedGeneration([_no_candidate()])

    task, records = _build(generation, draws=draws)

    assert isinstance(task, UnfilledTask)
    assert len(task.draws) == draws
    # One record per redraw: every draw but the first.
    assert len(records) == draws - 1


def test_no_draws_are_refused() -> None:
    with pytest.raises(ValueError, match="1 or more"):
        _build(ScriptedGeneration([_one_candidate()]), draws=0)


def test_each_draw_keeps_its_own_generation_report() -> None:
    generation = ScriptedGeneration([_no_candidate()])

    task, _ = _build(generation)

    # Every draw has a key of its own, so matching keys means matching reports.
    assert [draw.generation.key for draw in task.draws] == generation.keys


def test_a_redraw_keeps_the_sessions_and_takes_a_new_seed_each_time() -> None:
    generation = ScriptedGeneration([_no_candidate()])

    _build(generation)

    keys = generation.keys
    assert all(key.num_sessions == PARAMETERS.key.num_sessions for key in keys)
    assert len(set(keys)) == CAP


def test_redraw_seeds_follow_the_task_seed_not_the_scenario_seed() -> None:
    other_key = replace(PARAMETERS, key=replace(PARAMETERS.key, seed=4))
    other_task_seed = replace(PARAMETERS, task_seed=12)

    redraws = {}
    for parameters in (PARAMETERS, other_key, other_task_seed):
        generation = ScriptedGeneration([_no_candidate()])
        _build(generation, parameters)
        redraws[parameters] = generation.keys[1:]

    assert redraws[PARAMETERS] == redraws[other_key]
    assert redraws[PARAMETERS] != redraws[other_task_seed]


# Arcs of the synthetic behaviour over 8 sessions, split by the tiers.
UNIFORM_BENCHMARK = Benchmark(replace(CONFIG, tiers=UNIFORM_TIERS), PACK)


@given(seed=SEEDS, task_seed=SEEDS)
@settings(max_examples=20, deadline=None)
def test_equal_task_parameters_give_equal_tasks(
    seed: int, task_seed: int
) -> None:
    # Two versions often need a redraw here, so redraw seeds are compared too.
    parameters = TaskParameters(
        ScenarioKey(seed, LEVEL), TWO_VERSIONS, task_seed
    )

    first, second = (
        TaskBuilder().build(UNIFORM_BENCHMARK, parameters) for _ in range(2)
    )

    # Shows in the statistics how often the redraw path ran.
    event(f"backbone draws: {len(first.draws)}")
    assert first == second


def test_a_task_is_built_on_a_real_backbone_once_the_first_fails() -> None:
    parameters = TaskParameters(
        ScenarioKey(3, LEVEL), TWO_VERSIONS, task_seed=3
    )

    def first_cut_short(
        key: ScenarioKey, pack: LoadedPack, tiers: Tiers
    ) -> tuple[Log, GenerationReport]:
        """Real generation, the first draw cut to its first session."""

        base_log, report = generate_backbone(key, pack, tiers)
        if key != parameters.key:
            return base_log, report

        # Each pair then holds one value, written in the only session, which
        # takes one write per pair: no top-up fits, so no real backbone has
        # to be searched for one that fails the cell.
        first = tuple(
            accepted
            for accepted in base_log.accepted
            if accepted.command.session == 1
        )
        return Log(first, {1: base_log.sessions[1]}), report

    task = TaskBuilder(generation=first_cut_short).build(
        UNIFORM_BENCHMARK, parameters
    )

    assert isinstance(task, Task)
    assert len(task.draws) > 1


ONE_VERSION_CELL = Cell(LEVEL, replace(TWO_VERSIONS, versions=1))
TWO_VERSIONS_CELL = Cell(LEVEL, TWO_VERSIONS)


def test_a_batch_builds_each_cells_tasks_in_order() -> None:
    generation = ScriptedGeneration([_one_candidate()])

    tasks, _ = build_batch(
        BENCHMARK,
        BatchParameters(7, (TWO_VERSIONS_CELL, ONE_VERSION_CELL), 2),
        TaskBuilder(generation=generation),
    )

    assert [task.parameters for task in tasks] == [
        task_parameters(7, cell, index)
        for cell in (TWO_VERSIONS_CELL, ONE_VERSION_CELL)
        for index in range(2)
    ]


def test_an_unfilled_task_does_not_stop_the_batch() -> None:
    # The first task's every draw has no candidate; the next tasks build.
    generation = ScriptedGeneration(
        [_no_candidate()] * CAP + [_one_candidate()]
    )

    tasks, log = build_batch(
        BENCHMARK,
        BatchParameters(7, (TWO_VERSIONS_CELL,), 3),
        TaskBuilder(generation=generation),
    )

    assert [type(task) for task in tasks] == [UnfilledTask, Task, Task]
    assert len(log.records) == CAP - 1
    assert {record.task for record in log.records} == {tasks[0].parameters}


class ScriptedReason(StrEnum):
    """Reasons construction does not give yet, one per scripted retry."""

    FIRST = auto()
    SECOND = auto()
    THIRD = auto()


def _retry(reason: ScriptedReason) -> Retry:
    return Retry(
        stage=Stage.CHALLENGE_CONSTRUCTION,
        level=Level.SESSION,
        reason=reason,
        outcome=Outcome.FAILED,
        changes_content=False,
    )


@dataclass
class RetryingConstruction:
    """Real construction, each call's report given the next scripted retries."""

    retries: Sequence[tuple[Retry, ...]]
    calls: int = 0

    def __call__(
        self,
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """The real outcome, its report holding this call's retries."""

        outcome = construct_challenge(base, pack, config, spec, task_seed)
        report = replace(outcome.report, retries=self.retries[self.calls])
        self.calls += 1

        return replace(outcome, report=report)


def _redraw(outcome: Outcome) -> RegenerationRecord[TaskParameters]:
    return RegenerationRecord(
        PARAMETERS,
        Retry(
            stage=Stage.TASK_BUILDER,
            level=Level.BACKBONE,
            reason=RedrawReason.NO_CANDIDATE_LEFT,
            outcome=outcome,
            changes_content=True,
        ),
    )


def test_each_draws_retries_come_before_its_redraw() -> None:
    generation = ScriptedGeneration(
        [_no_candidate(), _no_candidate(), _one_candidate()]
    )
    first_draw = (_retry(ScriptedReason.FIRST), _retry(ScriptedReason.SECOND))
    second_draw = (_retry(ScriptedReason.THIRD),)
    third_draw = (_retry(ScriptedReason.FIRST),)
    construction = RetryingConstruction([first_draw, second_draw, third_draw])
    builder = TaskBuilder(generation, construction)

    task = builder.build(BENCHMARK, PARAMETERS)

    assert isinstance(task, Task)
    # The first draw is no redraw; only the last, which took the cell,
    # succeeded.
    assert regeneration_records(task) == (
        *(RegenerationRecord(PARAMETERS, retry) for retry in first_draw),
        *(RegenerationRecord(PARAMETERS, retry) for retry in second_draw),
        _redraw(Outcome.FAILED),
        *(RegenerationRecord(PARAMETERS, retry) for retry in third_draw),
        _redraw(Outcome.SUCCEEDED),
    )


def test_an_unfilled_tasks_retries_come_before_its_failed_redraws() -> None:
    generation = ScriptedGeneration([_no_candidate()])
    first_draw = (_retry(ScriptedReason.FIRST),)
    second_draw = (_retry(ScriptedReason.SECOND),)
    construction = RetryingConstruction([first_draw, second_draw])
    builder = TaskBuilder(generation, construction)

    task = builder.build(BENCHMARK, PARAMETERS, draws=2)

    assert isinstance(task, UnfilledTask)
    assert regeneration_records(task) == (
        RegenerationRecord(PARAMETERS, first_draw[0]),
        RegenerationRecord(PARAMETERS, second_draw[0]),
        _redraw(Outcome.FAILED),
    )
