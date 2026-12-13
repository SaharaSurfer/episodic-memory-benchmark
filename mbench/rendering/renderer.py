from dataclasses import dataclass
from typing import Protocol

from mbench.core.llm_client.client import LlmClient
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class RenderInput:
    """All a renderer may see of a task: none of its challenge or its key."""

    merged_log: Log
    pack: LoadedPack
    # The seed of the backbone the task ended on.
    scenario_seed: int


@dataclass(frozen=True)
class Rendered:
    """A task's dialogue: one string of turns per session, no header."""

    # In session order.
    sessions: tuple[str, ...]
    retries: tuple[Retry, ...]
    # The distinct model ids that served the calls, sorted.
    models: tuple[str, ...]


@dataclass(frozen=True)
class RenderFailed:
    """A task whose sessions failed at the rendering ladder's caps."""

    # Never empty: the last is the retry that left the task failed.
    retries: tuple[Retry, ...]
    models: tuple[str, ...]

    def __post_init__(self) -> None:
        """Refuse a failure with no retry, which has no reason to log."""

        if not self.retries:
            raise ValueError(
                "a render failure with no retry to give its reason"
            )


type Rendering = Rendered | RenderFailed


class Renderer(Protocol):
    """What renders a task's dialogue, its batch-wide settings bound."""

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendering:
        """The task's rendering, every call made through the client."""
        ...


def regeneration_records[T](
    task: T, rendering: Rendering
) -> tuple[RegenerationRecord[T], ...]:
    """What the task's rendering adds to the regeneration log, in order."""

    # Stamped with the task, as the build stamps its own records.
    records = [RegenerationRecord(task, retry) for retry in rendering.retries]

    # The task keeps its build and has no dialogue; its leaving the dataset
    # is selection, so it is logged as a record that changes content.
    if isinstance(rendering, RenderFailed):
        # Every field named rather than carried over from the last retry,
        # so a field a retry gains is decided for this record too.
        given_up = Retry(
            stage=Stage.RENDERING,
            level=Level.TASK,
            reason=rendering.retries[-1].reason,
            outcome=Outcome.FAILED,
            changes_content=True,
        )
        records.append(RegenerationRecord(task, given_up))

    return tuple(records)
