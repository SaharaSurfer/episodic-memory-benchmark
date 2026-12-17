from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Protocol

from mbench.core.llm_client.client import LlmRequest, LlmResponse

# What a batch is submitted as: each request under the custom id its row
# comes back with.
type BatchItem = tuple[str, LlmRequest]


class BatchStatus(StrEnum):
    """Where a submitted batch stands."""

    IN_PROGRESS = auto()
    # Its rows can be fetched; some of them may still be errors.
    FINISHED = auto()
    FAILED = auto()
    EXPIRED = auto()
    CANCELLED = auto()


@dataclass(frozen=True)
class BilledCost:
    """What the provider charged for a batch, as the batch's usage holds it."""

    # Dollars, for the whole batch: a row reports no cost of its own.
    cost: float
    input_tokens: int
    output_tokens: int
    # Whether the batch ran on a key of the user's own; None where unsaid.
    is_byok: bool | None


@dataclass(frozen=True)
class BatchState:
    """Where a batch stands, and its billed cost if the batch reports one."""

    status: BatchStatus
    billed: BilledCost | None = None


@dataclass(frozen=True)
class RowError:
    """A row that has no response: its HTTP status, if it had one, and body."""

    status: int | None
    body: str


@dataclass(frozen=True)
class BatchRow:
    """One row of a finished batch: its custom id, and response or error."""

    custom_id: str
    outcome: LlmResponse | RowError


class BatchTransport(Protocol):
    """Anything that runs requests as a batch: the Batch API, or a fake."""

    def submit(self, items: Sequence[BatchItem]) -> str:
        """Submit the requests, all of one model and provider; the batch id."""
        ...

    def status(self, batch_id: str) -> BatchState:
        """Where the batch stands, and what it was billed if it says."""
        ...

    def rows(self, batch_id: str, provider: str) -> tuple[BatchRow, ...]:
        """A finished batch's rows, read as served by the provider pinned."""
        ...


def batch_pin(items: Sequence[BatchItem]) -> tuple[str, str]:
    """The model and provider every item shares, or the batch's refusal."""

    if not items:
        raise ValueError("a batch needs at least one request")

    pins = {(request.model, request.provider) for _, request in items}
    if len(pins) > 1:
        listed = ", ".join(f"{m} on {p}" for m, p in sorted(pins))
        raise ValueError(f"a batch takes one model and provider, not {listed}")

    # Rows come back unordered, matched only by their custom id.
    counts = Counter(custom_id for custom_id, _ in items)
    repeated = sorted(i for i, count in counts.items() if count > 1)
    if repeated:
        raise ValueError(f"custom ids repeat in the batch: {repeated}")

    [pin] = pins
    return pin
