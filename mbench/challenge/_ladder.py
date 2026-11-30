from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from mbench.challenge._partial_log import DryRun
from mbench.challenge._placed import ConflictStep
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import (
    DecoyFailure,
    FarHolderFailure,
    LureUpdateFailure,
    NearEditFailure,
    PlacementRefusal,
    TargetFailure,
)
from mbench.core.regeneration_log import Level, Outcome

# The refusal ladder climbs in `Level`'s order: another session for the
# step, another binding for its recipe, the whole target placed anew after
# its restarts, a new backbone. The last level is the task builder's own;
# the placement records the three below it.

# Per enum of reasons, the one level its members are recorded at.
LEVELS: Mapping[type[Enum], Level] = {
    PlacementRefusal: Level.SESSION,
    NearEditFailure: Level.BINDING,
    FarHolderFailure: Level.BINDING,
    LureUpdateFailure: Level.BINDING,
    DecoyFailure: Level.BINDING,
    TargetFailure: Level.TARGET,
}

# A far holder's tries fail as a near edit's do, under reasons of their own.
FAR_FAILURES: Mapping[NearEditFailure, FarHolderFailure] = {
    NearEditFailure.UNPLACED: FarHolderFailure.HOLDER_UNPLACED,
    NearEditFailure.NO_SLOT_LEFT: FarHolderFailure.HOLDER_NO_SLOT_LEFT,
}

# Why a decoy conflict falls back past a step, by the step it falls to.
CLIMBED: Mapping[ConflictStep, DecoyFailure] = {
    ConflictStep.ANY_FAR_PAIR: DecoyFailure.FELL_TO_ANY_FAR_PAIR,
    ConflictStep.AGREEING: DecoyFailure.FELL_BACK_TO_AGREEING,
}


@dataclass(frozen=True)
class Kept[T]:
    """A point that took the step: the run to keep, and what it placed."""

    # A fork of the run the point was tried on, when the kind went on past
    # the step on a copy of its own.
    run: DryRun
    value: T


class Skipped(Enum):
    """A try no check saw: it had nothing to draw, so it records nothing."""

    SKIPPED = auto()


@dataclass(frozen=True)
class Stopped[W]:
    """A try that ends its level's tries at once, for the kind's own reason."""

    why: W


def alternatives[T](
    recorder: Recorder,
    level: Level,
    tries: Iterable[Callable[[], T | Enum | Skipped | Stopped[Any]]],
) -> T | None:
    """The first kept try's value, each failure recorded once all are done."""

    # A try gives what it kept, which is never an enum's member, or why it
    # failed. Each runs only once those before it failed, so its own records
    # come first: the level's follow them all.
    failed: list[Enum] = []
    kept: T | None = None

    for attempt in tries:
        tried = attempt()
        if tried is Skipped.SKIPPED:
            continue
        if isinstance(tried, Stopped):
            break
        if isinstance(tried, Enum):
            failed.append(tried)
            continue
        kept = tried
        break

    settled(recorder, level, failed, placed=kept is not None)

    return kept


def fall_back[T](
    recorder: Recorder,
    level: Level,
    reason: Enum,
    attempt: Callable[[], T | None],
) -> T | None:
    """The fallback's value, recorded once after it ran, by whether it kept."""

    kept = attempt()
    _record(
        recorder,
        level,
        reason,
        Outcome.FAILED if kept is None else Outcome.SUCCEEDED,
    )

    return kept


def settled(
    recorder: Recorder, level: Level, failed: Sequence[Enum], placed: bool
) -> None:
    """Each failed try as a retry at the level, the last settled by placed."""

    for index, reason in enumerate(failed):
        # A retry succeeds if the try after it is kept: only the last can.
        succeeded = placed and index == len(failed) - 1
        _record(
            recorder,
            level,
            reason,
            Outcome.SUCCEEDED if succeeded else Outcome.FAILED,
        )


def _record(
    recorder: Recorder, level: Level, reason: Enum, outcome: Outcome
) -> None:
    """One retry at the level, which must be its reason's."""

    assert LEVELS[type(reason)] is level, (reason, level)

    recorder.retried(
        level,
        reason,
        outcome,
        # Another point, binding, recipe or attempt moves or changes the
        # injections, which the challenge holds.
        changes_content=True,
    )
