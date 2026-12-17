from collections.abc import Callable, Iterable, Sequence

from mbench.core.llm_client.batch_transport import (
    BatchItem,
    BatchRow,
    BatchState,
    BatchStatus,
    BilledCost,
    RowError,
    batch_pin,
)
from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    LlmResponse,
)

# What a finished batch answers a request with: a response, or a row error.
type RowResponder = Callable[[LlmRequest], LlmResponse | RowError]


class FakeBatchTransport:
    """A transport holding what it is sent until a test finishes a batch."""

    def __init__(self) -> None:
        """Hold no batch yet."""

        # Each batch's items, by id, in the order they were submitted.
        self.batches: dict[str, tuple[BatchItem, ...]] = {}
        self._statuses: dict[str, BatchStatus] = {}
        self._rows: dict[str, tuple[BatchRow, ...]] = {}
        self._billed: dict[str, BilledCost | None] = {}

    def submit(self, items: Sequence[BatchItem]) -> str:
        """Keep the items as a batch in progress; its id."""

        # Refused as the real transport refuses it.
        batch_pin(items)

        batch_id = f"batch-{len(self.batches) + 1}"
        self.batches[batch_id] = tuple(items)
        self._statuses[batch_id] = BatchStatus.IN_PROGRESS

        return batch_id

    def status(self, batch_id: str) -> BatchState:
        """Where the batch stands and its bill, as a test last set them."""

        self._known(batch_id)

        return BatchState(self._statuses[batch_id], self._billed.get(batch_id))

    def rows(self, batch_id: str, provider: str) -> tuple[BatchRow, ...]:
        """The rows a test finished the batch with; none if it ended without."""

        self._known(batch_id)
        # The API answers a batch still running with a conflict, and one
        # that ended without results with an empty page.
        if self._statuses[batch_id] is BatchStatus.IN_PROGRESS:
            raise LlmClientError(409, f"batch {batch_id} has not finished")

        return self._rows.get(batch_id, ())

    def finish(
        self,
        batch_id: str,
        rows: Iterable[BatchRow],
        billed: BilledCost | None = None,
    ) -> None:
        """Finish the batch with the rows, in the order the API sends them."""

        self._known(batch_id)
        self._statuses[batch_id] = BatchStatus.FINISHED
        self._rows[batch_id] = tuple(rows)
        self._billed[batch_id] = billed

    def end(
        self,
        batch_id: str,
        status: BatchStatus,
        billed: BilledCost | None = None,
    ) -> None:
        """End the batch with no rows: failed, expired or cancelled."""

        self._known(batch_id)
        if status in (BatchStatus.IN_PROGRESS, BatchStatus.FINISHED):
            raise ValueError(f"a batch ends without rows, not {status}")
        self._statuses[batch_id] = status
        self._billed[batch_id] = billed

    def _known(self, batch_id: str) -> None:
        """Fail as the API does for an id it never gave."""

        if batch_id not in self.batches:
            raise LlmClientError(404, f"no batch {batch_id}")


def rows_answering(
    items: Iterable[BatchItem], respond: RowResponder
) -> tuple[BatchRow, ...]:
    """A row for each item, answered by the responder."""

    return tuple(
        BatchRow(custom_id, respond(request)) for custom_id, request in items
    )
