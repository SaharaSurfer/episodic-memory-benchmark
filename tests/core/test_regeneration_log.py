from enum import Enum, StrEnum, auto

import pytest

from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Retry,
    Stage,
)


class Refusal(StrEnum):
    """A stage's own reasons, as challenge construction will declare them."""

    NO_LEGAL_SESSION = auto()
    DOWNSTREAM_REPLAY = auto()


class Filter(StrEnum):
    """Another enumeration of the same stage, one value shared with Refusal."""

    NO_LEGAL_SESSION = auto()


class Draw(StrEnum):
    """Another stage's reasons."""

    NO_CANDIDATE_LEFT = auto()


def _record(
    task: str = "task-1",
    stage: Stage = Stage.CHALLENGE_CONSTRUCTION,
    level: Level = Level.SESSION,
    reason: Enum = Refusal.NO_LEGAL_SESSION,
    outcome: Outcome = Outcome.SUCCEEDED,
) -> RegenerationRecord[str]:
    return RegenerationRecord(
        task=task,
        stage=stage,
        level=level,
        reason=reason,
        outcome=outcome,
        changes_content=True,
    )


def test_the_log_returns_its_records_in_the_order_added() -> None:
    log = RegenerationLog[str]()
    first = _record(task="task-2")
    second = _record(task="task-1", level=Level.TARGET)
    third = _record(task="task-2", outcome=Outcome.FAILED)

    log.add(first)
    log.add(second)
    log.add(third)

    assert log.records == (first, second, third)


def _three_session_retries_and_a_backbone_draw() -> RegenerationLog[str]:
    log = RegenerationLog[str]()
    # Two sessions of one task refused for one reason: equal records, each
    # one retry, so both must be counted.
    log.add(_record(reason=Refusal.NO_LEGAL_SESSION))
    log.add(_record(reason=Refusal.NO_LEGAL_SESSION))
    log.add(_record(reason=Refusal.DOWNSTREAM_REPLAY))
    log.add(
        _record(
            stage=Stage.TASK_BUILDER,
            level=Level.BACKBONE,
            reason=Draw.NO_CANDIDATE_LEFT,
        )
    )

    return log


def test_records_are_counted_by_stage_and_level() -> None:
    log = _three_session_retries_and_a_backbone_draw()

    assert log.count_by_stage_and_level() == {
        (Stage.CHALLENGE_CONSTRUCTION, Level.SESSION): 3,
        (Stage.TASK_BUILDER, Level.BACKBONE): 1,
    }


def test_records_are_counted_by_stage_level_and_reason() -> None:
    log = _three_session_retries_and_a_backbone_draw()

    assert log.count_by_stage_level_and_reason() == {
        (
            Stage.CHALLENGE_CONSTRUCTION,
            Level.SESSION,
            Refusal.NO_LEGAL_SESSION,
        ): 2,
        (
            Stage.CHALLENGE_CONSTRUCTION,
            Level.SESSION,
            Refusal.DOWNSTREAM_REPLAY,
        ): 1,
        (Stage.TASK_BUILDER, Level.BACKBONE, Draw.NO_CANDIDATE_LEFT): 1,
    }


def test_two_reasons_of_one_value_at_one_level_are_refused() -> None:
    log = RegenerationLog[str]()
    kept = _record(reason=Refusal.NO_LEGAL_SESSION)
    log.add(kept)

    with pytest.raises(ValueError, match="no_legal_session"):
        log.add(_record(reason=Filter.NO_LEGAL_SESSION))

    assert log.records == (kept,)


def test_one_value_in_two_enumerations_is_counted_apart_at_two_levels() -> None:
    log = RegenerationLog[str]()
    log.add(_record(reason=Refusal.NO_LEGAL_SESSION))
    log.add(_record(level=Level.TARGET, reason=Filter.NO_LEGAL_SESSION))

    assert log.count_by_stage_level_and_reason() == {
        (
            Stage.CHALLENGE_CONSTRUCTION,
            Level.SESSION,
            Refusal.NO_LEGAL_SESSION,
        ): 1,
        (
            Stage.CHALLENGE_CONSTRUCTION,
            Level.TARGET,
            Filter.NO_LEGAL_SESSION,
        ): 1,
    }


def test_a_retry_stamped_with_a_task_is_the_record_of_its_fields() -> None:
    retry = Retry(
        stage=Stage.CHALLENGE_CONSTRUCTION,
        level=Level.TARGET,
        reason=Refusal.DOWNSTREAM_REPLAY,
        outcome=Outcome.FAILED,
        changes_content=True,
    )

    assert RegenerationRecord.of("task-3", retry) == RegenerationRecord(
        task="task-3",
        stage=Stage.CHALLENGE_CONSTRUCTION,
        level=Level.TARGET,
        reason=Refusal.DOWNSTREAM_REPLAY,
        outcome=Outcome.FAILED,
        changes_content=True,
    )
