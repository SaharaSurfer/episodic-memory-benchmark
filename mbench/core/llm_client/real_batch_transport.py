import json
from collections.abc import Mapping, Sequence
from typing import Any, Final

import httpx
from openrouter.components import BatchObjectUsage, ChatResult, Request
from openrouter.utils import Retries, RetryConfig, retry

from mbench.core.llm_client.batch_transport import (
    BatchItem,
    BatchRow,
    BatchState,
    BatchStatus,
    BilledCost,
    RowError,
    batch_pin,
)
from mbench.core.llm_client.client import LlmClientError
from mbench.core.llm_client.real_client import (
    API_URL,
    RETRIES,
    SDK_ERRORS,
    TIMEOUT_MS,
    api_key,
    call_arguments,
    client_error_of,
    openrouter_sdk,
    reported,
    response_of,
)

ENDPOINT: Final = "/v1/chat/completions"

# A submit is not safe to repeat: one the server accepted before the
# connection dropped or a 5XX came back would run, and bill, a second batch.
# A rate limit refuses the batch outright, so waiting it out is safe.
SUBMIT_RETRIES = RetryConfig(
    "backoff",
    RETRIES.backoff,
    retry_connection_errors=False,
    status_codes_override=["429"],
)

# The API's statuses as this seam reads them. Cancelling has not ended yet.
_STATUSES: Mapping[str, BatchStatus] = {
    "validating": BatchStatus.IN_PROGRESS,
    "in_progress": BatchStatus.IN_PROGRESS,
    "finalizing": BatchStatus.IN_PROGRESS,
    "cancelling": BatchStatus.IN_PROGRESS,
    "completed": BatchStatus.FINISHED,
    "failed": BatchStatus.FAILED,
    "expired": BatchStatus.EXPIRED,
    "cancelled": BatchStatus.CANCELLED,
}


class RealBatchTransport:
    """The transport that runs batches on OpenRouter's Batch API."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        retrying: bool = True,
    ) -> None:
        """Read the key from the environment; send through the transport."""

        key = api_key()
        # The SDK reads a row's body into a type without its cost, so rows
        # are fetched on the SDK's HTTP client, keyed as the SDK keys it.
        self._http = httpx.Client(
            transport=transport,
            follow_redirects=True,
            headers={"Authorization": f"Bearer {key}"},
            timeout=TIMEOUT_MS / 1000,
        )
        self._retrying = retrying
        # Kept whole, as the real client keeps its own.
        self._sdk = openrouter_sdk(key, self._http, retrying)
        self._batch = self._sdk.batch

    def submit(self, items: Sequence[BatchItem]) -> str:
        """Submit the requests, all of one model and provider; the batch id."""

        model, provider = batch_pin(items)

        try:
            created = self._batch.create_batches(
                endpoint=ENDPOINT,
                model=model,
                # A provider in a row's body does not pin the batch.
                provider={"only": [provider], "allow_fallbacks": False},
                requests=[
                    Request(custom_id=custom_id, body=call_arguments(request))
                    for custom_id, request in items
                ],
                retries=SUBMIT_RETRIES if self._retrying else None,
            )
        except SDK_ERRORS as error:
            failure = client_error_of(error)
        else:
            return created.id

        # Raised outside the handler, as the real client's are, so no SDK
        # error holding the key's header is chained to it.
        raise failure

    def status(self, batch_id: str) -> BatchState:
        """Where the batch stands, as the API's status reads here; its bill."""

        try:
            batch = self._batch.get_batches(id=batch_id)
        except SDK_ERRORS as error:
            failure = client_error_of(error)
        else:
            if batch.status not in _STATUSES:
                raise ValueError(f"batch status never seen: {batch.status!r}")
            return BatchState(_STATUSES[batch.status], _billed(batch.usage))

        raise failure

    def rows(self, batch_id: str, provider: str) -> tuple[BatchRow, ...]:
        """A finished batch's rows, read as served by the provider pinned."""

        rows: list[BatchRow] = []
        cursor: str | None = None
        while True:
            page = self._page(batch_id, cursor)
            rows += [_row_of(row, provider) for row in page["data"]]

            # A page may stop short of the limit, so only the cursor ends it.
            cursor = page["next_cursor"]
            if not page["has_more"] or cursor is None:
                return tuple(rows)

    def _page(self, batch_id: str, cursor: str | None) -> Mapping[str, Any]:
        """One page of the batch's rows, or the client error it failed with."""

        def fetch() -> httpx.Response:
            """The page's response, read whole."""

            return self._http.get(
                f"{API_URL}/batches/{batch_id}/results",
                params={} if cursor is None else {"cursor": cursor},
            )

        try:
            response: httpx.Response = (
                # The config's own statuses replace the 5XX given here, the
                # SDK's default for a read.
                retry(fetch, Retries(RETRIES, ["5XX"]))
                if self._retrying
                else fetch()
            )
        except httpx.RequestError as error:
            failure = client_error_of(error)
        else:
            page = _page_of(response)
            if page is not None:
                return page
            failure = LlmClientError(response.status_code, response.text)

        raise failure


def _billed(usage: BatchObjectUsage | None) -> BilledCost | None:
    """The batch's billed cost; None where its usage holds no cost."""

    if usage is None:
        return None
    cost = reported(usage.cost)
    if cost is None:
        return None

    return BilledCost(
        cost=cost,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        is_byok=usage.is_byok,
    )


def _page_of(response: httpx.Response) -> Mapping[str, Any] | None:
    """The page a success holds, or None for anything else."""

    if not response.is_success:
        return None
    try:
        page = response.json()
    except ValueError:
        return None

    if not (
        isinstance(page, dict)
        and isinstance(page.get("data"), list)
        and all(_is_row(row) for row in page["data"])
        and isinstance(page.get("has_more"), bool)
        and isinstance(page.get("next_cursor"), str | None)
    ):
        return None

    return page


def _is_row(row: object) -> bool:
    """Whether a page's item is a row this transport can read."""

    if not (isinstance(row, dict) and isinstance(row.get("custom_id"), str)):
        return False

    response = row.get("response")
    return row.get("error") is not None or (
        isinstance(response, dict)
        and isinstance(response.get("status_code"), int)
        and "body" in response
    )


def _row_of(row: Mapping[str, Any], provider: str) -> BatchRow:
    """The row's response, read as a sync result is, or its error."""

    custom_id: str = row["custom_id"]
    error = row.get("error")
    if error is not None:
        return BatchRow(custom_id, RowError(None, _written(error)))

    status: int = row["response"]["status_code"]
    body = row["response"]["body"]
    if not 200 <= status < 300 or not isinstance(body, dict):
        return BatchRow(custom_id, RowError(status, _written(body)))

    try:
        # A row's body may leave out the fingerprint a sync result must
        # carry, though it never reads it.
        result = ChatResult.model_validate({"system_fingerprint": None, **body})
    except ValueError:
        # As the real client's, a success it cannot read is a failure.
        return BatchRow(custom_id, RowError(status, _written(body)))

    return BatchRow(custom_id, response_of(provider, result))


def _written(value: object) -> str:
    """The JSON value written compactly, as an error body arrives."""

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
