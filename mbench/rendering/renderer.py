from dataclasses import dataclass
from typing import Protocol

from mbench.core.llm_client.client import LlmClient
from mbench.core.records.log import Log
from mbench.core.regeneration_log import Retry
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


type Rendering = Rendered | RenderFailed


class Renderer(Protocol):
    """What renders a task's dialogue, its batch-wide settings bound."""

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendering:
        """The task's rendering, every call made through the client."""
        ...
