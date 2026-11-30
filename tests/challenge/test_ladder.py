from collections.abc import Callable
from enum import Enum

import pytest

from mbench.challenge._ladder import (
    LEVELS,
    Skipped,
    Stopped,
    alternatives,
    fall_back,
    settled,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import (
    DecoyFailure,
    FarHolderFailure,
    LureUpdateFailure,
    NearEditFailure,
    PlacementRefusal,
    TargetFailure,
)
from mbench.core.regeneration_log import Level, Outcome, Retry


def _records(recorder: Recorder) -> list[tuple[Level, Enum, Outcome]]:
    """Each retry the recorder was told of, as its level, reason, outcome."""

    return [
        (retry.level, retry.reason, retry.outcome)
        for retry in recorder.freeze(None).retries
    ]


def _given[T](result: T) -> Callable[[], T]:
    """A try that gives the result."""

    return lambda: result


def _never() -> str:
    """A try past the end of the ladder, which no caller reaches."""

    raise AssertionError("tried past a kept or stopped try")


NOT_NEAR = NearEditFailure.NOT_NEAR
SAME_ZONE = NearEditFailure.SAME_ZONE


def test_alternatives_all_failed_record_each_failure_failed() -> None:
    recorder = Recorder()

    kept = alternatives(
        recorder, Level.BINDING, [_given(NOT_NEAR), _given(SAME_ZONE)]
    )

    assert kept is None
    assert _records(recorder) == [
        (Level.BINDING, NOT_NEAR, Outcome.FAILED),
        (Level.BINDING, SAME_ZONE, Outcome.FAILED),
    ]


def test_alternatives_kept_settle_the_last_failure_succeeded() -> None:
    recorder = Recorder()

    kept = alternatives(
        recorder,
        Level.BINDING,
        [_given(NOT_NEAR), _given(SAME_ZONE), _given("kept"), _never],
    )

    assert kept == "kept"
    assert _records(recorder) == [
        (Level.BINDING, NOT_NEAR, Outcome.FAILED),
        (Level.BINDING, SAME_ZONE, Outcome.SUCCEEDED),
    ]


def test_alternatives_kept_at_once_record_nothing() -> None:
    recorder = Recorder()

    assert alternatives(recorder, Level.BINDING, [_given(0)]) == 0
    assert _records(recorder) == []


def test_alternatives_skipped_record_nothing_and_go_on() -> None:
    recorder = Recorder()

    kept = alternatives(
        recorder,
        Level.BINDING,
        [_given(NOT_NEAR), _given(Skipped.SKIPPED), _given("kept")],
    )

    assert kept == "kept"
    assert _records(recorder) == [
        (Level.BINDING, NOT_NEAR, Outcome.SUCCEEDED),
    ]


def test_alternatives_stopped_end_the_tries_settled_failed() -> None:
    recorder = Recorder()

    kept = alternatives(
        recorder,
        Level.BINDING,
        [_given(NOT_NEAR), _given(Stopped(None)), _never],
    )

    assert kept is None
    assert _records(recorder) == [
        (Level.BINDING, NOT_NEAR, Outcome.FAILED),
    ]


def test_alternatives_record_after_the_tries_own_records() -> None:
    recorder = Recorder()

    def refused_inside() -> NearEditFailure:
        """A try whose session level recorded a retry of its own."""

        recorder.retried(
            Level.SESSION,
            PlacementRefusal.PREDICATE,
            Outcome.FAILED,
            changes_content=True,
        )
        return NOT_NEAR

    alternatives(recorder, Level.BINDING, [refused_inside, _given("kept")])

    assert _records(recorder) == [
        (Level.SESSION, PlacementRefusal.PREDICATE, Outcome.FAILED),
        (Level.BINDING, NOT_NEAR, Outcome.SUCCEEDED),
    ]


@pytest.mark.parametrize(
    ("given", "outcome"), [("kept", Outcome.SUCCEEDED), (None, Outcome.FAILED)]
)
def test_fall_back_records_once_after_the_attempt_with_its_outcome(
    given: str | None, outcome: Outcome
) -> None:
    recorder = Recorder()
    fell_back = FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER

    def attempt() -> str | None:
        """A fallback whose own tries recorded one failure."""

        recorder.retried(
            Level.BINDING, NOT_NEAR, Outcome.FAILED, changes_content=True
        )
        return given

    assert fall_back(recorder, Level.BINDING, fell_back, attempt) == given
    assert _records(recorder) == [
        (Level.BINDING, NOT_NEAR, Outcome.FAILED),
        (Level.BINDING, fell_back, outcome),
    ]


def test_every_record_changes_content() -> None:
    recorder = Recorder()

    alternatives(recorder, Level.BINDING, [_given(NOT_NEAR), _given(1)])
    fall_back(
        recorder,
        Level.TARGET,
        TargetFailure.PLACEMENT_FAILED,
        _given(None),
    )

    retries: tuple[Retry, ...] = recorder.freeze(None).retries
    assert len(retries) == 2
    assert all(retry.changes_content for retry in retries)


def test_a_reason_recorded_at_another_level_is_refused() -> None:
    with pytest.raises(AssertionError):
        settled(Recorder(), Level.TARGET, [NOT_NEAR], placed=False)


REASONS: tuple[type[Enum], ...] = (
    PlacementRefusal,
    TargetFailure,
    NearEditFailure,
    FarHolderFailure,
    LureUpdateFailure,
    DecoyFailure,
)


def test_every_reason_is_at_one_level() -> None:
    assert set(LEVELS) == set(REASONS)


@pytest.mark.parametrize("level", list(Level))
def test_no_two_reasons_at_a_level_share_a_value(level: Level) -> None:
    # Two members of one value would count as one in the regeneration log.
    values = [
        member.value
        for reasons, at in LEVELS.items()
        if at is level
        for member in reasons
    ]

    assert len(values) == len(set(values))
