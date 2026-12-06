from collections import Counter
from dataclasses import dataclass
from enum import Enum, StrEnum, auto


class Stage(StrEnum):
    """The part of the pipeline that retried or rebuilt something."""

    # Placement's refusal ladder and its restarts.
    CHALLENGE_CONSTRUCTION = auto()
    # The loop that draws a new backbone when no candidate is left.
    TASK_BUILDER = auto()
    # The rendering ladder: a turn regenerated, a session re-rendered, a
    # task render-failed.
    RENDERING = auto()


class Level(StrEnum):
    """How much a retry redoes: a turn up to a backbone, or a whole task."""

    # Another wording of one turn of a session's dialogue.
    TURN = auto()
    # Another session, or position in one, for the same step; or another
    # rendering of a session's whole dialogue.
    SESSION = auto()
    # Another binding for the same recipe, where the recipe leaves it free.
    BINDING = auto()
    # The whole target's placement, rerun or given up.
    TARGET = auto()
    # A new base log for the same task.
    BACKBONE = auto()
    # The task given up by rendering: it keeps its build and leaves the
    # dataset.
    TASK = auto()


class Outcome(StrEnum):
    """Whether the retry gave what it was tried for."""

    SUCCEEDED = auto()
    FAILED = auto()


@dataclass(frozen=True)
class Retry:
    """One retry or rebuild as the stage saw it, before it names a task."""

    stage: Stage
    level: Level
    # Each stage owns its reasons, so the core takes any enumeration's member.
    # Two enumerations may share a value, and members of two StrEnums with
    # one value are equal, so a reason is only ever kept with its type: one
    # kept by value alone would count as, or read back as, the other.
    reason: Enum
    outcome: Outcome
    # True when the retry changes what the dataset contains (a new target or
    # backbone, or a task render-failed), false when it changes only
    # wording: only the true ones can bias which tasks the dataset keeps.
    changes_content: bool


@dataclass(frozen=True)
class RegenerationRecord[Task]:
    """One retry or rebuild: where it happened, why, and what it gave."""

    task: Task
    stage: Stage
    level: Level
    # As a Retry's fields.
    reason: Enum
    outcome: Outcome
    changes_content: bool

    @classmethod
    def of(cls, task: Task, retry: Retry) -> "RegenerationRecord[Task]":
        """The record of a retry, stamped with the task it happened in."""

        return cls(
            task=task,
            stage=retry.stage,
            level=retry.level,
            reason=retry.reason,
            outcome=retry.outcome,
            changes_content=retry.changes_content,
        )


class RegenerationLog[Task]:
    """Every retry and rebuild of a batch, kept in the order they happened."""

    def __init__(self) -> None:
        """Start with no record."""

        self._records: list[RegenerationRecord[Task]] = []
        # The enumeration each reason logged at a stage and level came from.
        self._reason_types: dict[tuple[Stage, Level, Enum], type[Enum]] = {}

    def add(self, record: RegenerationRecord[Task]) -> None:
        """Append a record, refusing a reason that would count as another."""

        # Members of two StrEnums with one value are equal and hash alike, so
        # counting would merge them; the caller's bug is raised, not hidden.
        key = (record.stage, record.level, record.reason)
        known = self._reason_types.setdefault(key, type(record.reason))
        if known is not type(record.reason):
            raise ValueError(
                f"{record.reason.value} at {record.stage} {record.level} is "
                f"already a {known.__name__}, not a "
                f"{type(record.reason).__name__}"
            )

        self._records.append(record)

    @property
    def records(self) -> tuple[RegenerationRecord[Task], ...]:
        """The records in the order added, as a copy no caller can edit."""

        return tuple(self._records)

    def count_by_stage_and_level(self) -> Counter[tuple[Stage, Level]]:
        """How many records each stage wrote at each level."""

        return Counter((r.stage, r.level) for r in self._records)

    def count_by_stage_level_and_reason(
        self,
    ) -> Counter[tuple[Stage, Level, Enum]]:
        """How many records each stage wrote at each level for each reason."""

        return Counter((r.stage, r.level, r.reason) for r in self._records)
