import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import httpx
import pytest

from mbench.core.llm_client.batch_transport import (
    BatchRow,
    BatchState,
    BatchStatus,
    BilledCost,
    RowError,
)
from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Message,
    ResponseSchema,
    Role,
    Usage,
)
from mbench.core.llm_client.real_batch_transport import RealBatchTransport
from mbench.core.llm_client.real_client import MissingApiKeyError, RealClient

SENTINEL_KEY = "sk-or-v1-sentinel-5f0c2a9e"

CLOSED = LlmRequest(
    model="openai/gpt-6-luna",
    provider="openai",
    messages=(Message(Role.USER, "Which account? Café."),),
    sampling={"seed": 7},
    response_schema=ResponseSchema(
        name="answer",
        schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    ),
)
FULL = LlmRequest(
    model="openai/gpt-6-luna",
    provider="openai",
    messages=(Message(Role.USER, "The sessions, then the question."),),
    sampling={},
    response_schema=None,
)

# A handler of canned HTTP: given the request, the response it gets.
type Answer = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def api_key_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", SENTINEL_KEY)


def _transport(
    *answers: httpx.Response | Answer, retrying: bool = False
) -> tuple[RealBatchTransport, list[httpx.Request]]:
    """A transport answered by the answers in turn, and what it sent."""

    seen: list[httpx.Request] = []
    pending = list(answers)

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        given = pending.pop(0)
        return given if isinstance(given, httpx.Response) else given(request)

    return (
        RealBatchTransport(
            transport=httpx.MockTransport(answer), retrying=retrying
        ),
        seen,
    )


# What the SDK requires of a batch object; the rest is the caller's.
def _batch(status: str = "validating") -> dict[str, Any]:
    return {
        "id": "batch_abc123",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "model": "openai/gpt-6-luna",
        "completion_window": "24h",
        "status": status,
        "created_at": 1765000000,
        "finalized_at": None,
        "provider": None,
        "expires_at": None,
        "request_counts": {"total": 2, "completed": 0, "failed": 0},
        "usage": None,
        "results": None,
        "error": None,
    }


def _completion(text: str, usage: dict[str, Any]) -> dict[str, Any]:
    # No `system_fingerprint`: a batch row's body may leave it out.
    return {
        "id": "gen-batch-1",
        "created": 1765000000,
        "model": "openai/gpt-6-luna-20260923",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "native_finish_reason": "stop",
                "logprobs": None,
                "message": {
                    "role": "assistant",
                    "content": text,
                    "refusal": None,
                },
            }
        ],
        "usage": usage,
    }


def _good_row(custom_id: str, text: str, usage: dict[str, Any]) -> Any:
    return {
        "id": f"batch_req_{custom_id}",
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "request_id": "req-1",
            "body": _completion(text, usage),
        },
        "error": None,
    }


def _page(rows: list[Any], cursor: str | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": rows,
            "has_more": cursor is not None,
            "next_cursor": cursor,
        },
    )


def test_submit_sends_one_model_its_pin_the_endpoint_and_each_row() -> None:
    transport, seen = _transport(httpx.Response(202, json=_batch()))

    batch_id = transport.submit(
        [("t1/luna/closed", CLOSED), ("t1/luna/full", FULL)]
    )

    [sent] = seen
    assert (sent.method, sent.url.path) == ("POST", "/api/v1/batches")
    assert sent.headers["Authorization"] == f"Bearer {SENTINEL_KEY}"
    body = json.loads(sent.content)
    assert body == {
        "endpoint": "/v1/chat/completions",
        "model": "openai/gpt-6-luna",
        "completion_window": "24h",
        "provider": {"only": ["openai"], "allow_fallbacks": False},
        "requests": [
            {
                "custom_id": "t1/luna/closed",
                "body": {
                    "seed": 7,
                    "model": "openai/gpt-6-luna",
                    "messages": [
                        {"role": "user", "content": "Which account? Café."}
                    ],
                    "provider": {
                        "only": ["openai"],
                        "allow_fallbacks": False,
                        "require_parameters": True,
                    },
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "answer",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {"answer": {"type": "string"}},
                                "required": ["answer"],
                            },
                        },
                    },
                },
            },
            {
                "custom_id": "t1/luna/full",
                "body": {
                    "model": "openai/gpt-6-luna",
                    "messages": [
                        {
                            "role": "user",
                            "content": "The sessions, then the question.",
                        }
                    ],
                    "provider": {"only": ["openai"], "allow_fallbacks": False},
                },
            },
        ],
    }
    # OpenRouter reads the body as a stream and refuses one whose requests
    # come before the batch's own fields.
    assert list(body)[-1] == "requests"
    assert batch_id == "batch_abc123"


# Both paths must send one body, so a recording answers either.
def test_a_rows_body_is_what_the_sync_call_sends_but_the_stream_flag() -> None:
    sync_seen: list[httpx.Request] = []

    def answer_sync(request: httpx.Request) -> httpx.Response:
        sync_seen.append(request)
        return httpx.Response(
            200,
            json={
                "system_fingerprint": None,
                **_completion(
                    "{}",
                    {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                ),
            },
        )

    client = RealClient(
        transport=httpx.MockTransport(answer_sync), retrying=False
    )
    client.complete(CLOSED)
    transport, seen = _transport(httpx.Response(202, json=_batch()))
    transport.submit([("t1/luna/closed", CLOSED)])

    sync_body = json.loads(sync_seen[0].content)
    # The SDK adds it to a sync call; a batch refuses a streamed row.
    assert sync_body.pop("stream") is False
    [row] = json.loads(seen[0].content)["requests"]
    assert row["body"] == sync_body


@pytest.mark.parametrize(
    ("items", "refusal"),
    [
        ([], "at least one request"),
        (
            [("a", CLOSED), ("b", replace(FULL, model="openai/gpt-6.2-sol"))],
            "one model and provider, not openai/gpt-6-luna on openai,"
            " openai/gpt-6.2-sol on openai",
        ),
        (
            [("a", CLOSED), ("b", replace(FULL, provider="azure"))],
            "one model and provider",
        ),
        (
            [("a", CLOSED), ("b", FULL), ("a", FULL)],
            r"repeat in the batch: \['a'\]",
        ),
    ],
    ids=["empty", "two_models", "two_providers", "repeated_id"],
)
def test_a_batch_that_is_not_one_pinned_list_is_refused_before_any_call(
    items: list[tuple[str, LlmRequest]], refusal: str
) -> None:
    transport, seen = _transport()

    with pytest.raises(ValueError, match=refusal):
        transport.submit(items)

    assert seen == []


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("validating", BatchStatus.IN_PROGRESS),
        ("in_progress", BatchStatus.IN_PROGRESS),
        ("finalizing", BatchStatus.IN_PROGRESS),
        ("cancelling", BatchStatus.IN_PROGRESS),
        ("completed", BatchStatus.FINISHED),
        ("failed", BatchStatus.FAILED),
        ("expired", BatchStatus.EXPIRED),
        ("cancelled", BatchStatus.CANCELLED),
    ],
)
def test_a_batchs_status_is_read_from_its_object(
    status: str, expected: BatchStatus
) -> None:
    transport, seen = _transport(httpx.Response(200, json=_batch(status)))

    assert transport.status("batch_abc123") == BatchState(expected)
    [sent] = seen
    assert (sent.method, sent.url.path) == (
        "GET",
        "/api/v1/batches/batch_abc123",
    )


# A row's usage has no cost; only the batch's, for the whole batch, has.
def test_a_batchs_billed_cost_is_read_from_its_objects_usage() -> None:
    batch = _batch("completed") | {
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 34,
            "total_tokens": 1234,
            "cost": 0.000617,
            "is_byok": False,
        }
    }
    transport, _ = _transport(httpx.Response(200, json=batch))

    assert transport.status("batch_abc123") == BatchState(
        BatchStatus.FINISHED, BilledCost(0.000617, 1200, 34, is_byok=False)
    )


def test_is_byok_left_out_of_the_usage_is_read_as_unsaid() -> None:
    usage = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
    batch = _batch("expired") | {"usage": usage | {"cost": 0.25}}
    transport, _ = _transport(httpx.Response(200, json=batch))

    assert transport.status("batch_abc123").billed == BilledCost(
        0.25, 5, 1, is_byok=None
    )


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        {
            "prompt_tokens": 5,
            "completion_tokens": 1,
            "total_tokens": 6,
            "cost": None,
            "is_byok": False,
        },
    ],
    ids=["no_usage", "no_cost", "null_cost"],
)
def test_a_batch_whose_usage_holds_no_cost_reports_no_billed_cost(
    usage: dict[str, Any] | None,
) -> None:
    batch = _batch("completed") | {"usage": usage}
    transport, _ = _transport(httpx.Response(200, json=batch))

    assert transport.status("batch_abc123") == BatchState(BatchStatus.FINISHED)


# A status no reading covers could be terminal, so it is not waited on.
def test_a_status_never_seen_is_an_error_naming_it() -> None:
    transport, _ = _transport(httpx.Response(200, json=_batch("archived")))

    with pytest.raises(ValueError, match="'archived'"):
        transport.status("batch_abc123")


def test_rows_are_read_page_by_page_as_a_sync_result_is() -> None:
    usage = {
        "prompt_tokens": 310,
        "completion_tokens": 90,
        "total_tokens": 400,
        "cost": 0.000021,
        "prompt_tokens_details": {"cached_tokens": 24},
        "completion_tokens_details": {"reasoning_tokens": 64},
    }
    transport, seen = _transport(
        _page([_good_row("t1/luna/full", '{"answer": "A"}', usage)], "cur-2"),
        _page(
            [
                _good_row(
                    "t1/luna/closed",
                    "",
                    {
                        "prompt_tokens": 5,
                        "completion_tokens": 0,
                        "total_tokens": 5,
                    },
                )
            ]
        ),
    )

    rows = transport.rows("batch_abc123", "openai")

    assert rows == (
        BatchRow(
            "t1/luna/full",
            LlmResponse(
                text='{"answer": "A"}',
                model="openai/gpt-6-luna-20260923",
                provider="openai",
                usage=Usage(
                    input_tokens=310,
                    output_tokens=90,
                    cost=0.000021,
                    reasoning_tokens=64,
                    cached_input_tokens=24,
                ),
            ),
        ),
        BatchRow(
            "t1/luna/closed",
            LlmResponse(
                text="",
                model="openai/gpt-6-luna-20260923",
                provider="openai",
                usage=Usage(input_tokens=5, output_tokens=0, cost=None),
            ),
        ),
    )
    assert [(s.method, s.url.path, dict(s.url.params)) for s in seen] == [
        ("GET", "/api/v1/batches/batch_abc123/results", {}),
        ("GET", "/api/v1/batches/batch_abc123/results", {"cursor": "cur-2"}),
    ]
    assert seen[0].headers["Authorization"] == f"Bearer {SENTINEL_KEY}"


ERROR = {
    "type": "invalid_request_error",
    "message": "max_tokens is greater than the model limit",
    "param": "max_tokens",
    "error_type": "invalid_request",
}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {"id": "r", "custom_id": "c", "response": None, "error": ERROR},
            RowError(
                None,
                '{"type":"invalid_request_error","message":"max_tokens is'
                ' greater than the model limit","param":"max_tokens",'
                '"error_type":"invalid_request"}',
            ),
        ),
        (
            {
                "id": "r",
                "custom_id": "c",
                "response": {
                    "status_code": 400,
                    "request_id": None,
                    "body": {"error": {"message": "bad schema"}},
                },
                "error": None,
            },
            RowError(400, '{"error":{"message":"bad schema"}}'),
        ),
        (
            {
                "id": "r",
                "custom_id": "c",
                "response": {
                    "status_code": 200,
                    "request_id": None,
                    "body": {"id": "gen-1"},
                },
                "error": None,
            },
            RowError(200, '{"id":"gen-1"}'),
        ),
    ],
    ids=["error", "failed_status", "unreadable_success"],
)
def test_a_row_without_a_readable_response_comes_back_as_an_error(
    row: Any, expected: RowError
) -> None:
    transport, _ = _transport(_page([row]))

    assert transport.rows("batch_abc123", "openai") == (
        BatchRow("c", expected),
    )


def test_a_page_that_is_not_a_page_of_rows_is_a_client_error() -> None:
    transport, _ = _transport(httpx.Response(200, json={"data": "none"}))

    with pytest.raises(LlmClientError) as raised:
        transport.rows("batch_abc123", "openai")

    assert (raised.value.status, raised.value.body) == (200, '{"data":"none"}')


def _quoting_headers(kind: type[httpx.TransportError]) -> Answer:
    """A dropped connection whose message quotes the request's headers."""

    def refuse(request: httpx.Request) -> httpx.Response:
        raise kind(f"refused, sent {dict(request.headers)}")

    return refuse


# A dropped connection may follow an accepted submit, and a second one would
# run and bill the batch twice.
@pytest.mark.parametrize(
    ("refusal", "status"),
    [
        (
            httpx.Response(502, json={"error": {"code": 502, "message": "x"}}),
            502,
        ),
        (httpx.Response(500, text="oops"), 500),
        (_quoting_headers(httpx.ConnectError), "connection"),
    ],
    ids=["documented_status", "undocumented_status", "dropped"],
)
def test_a_retrying_transport_submits_once_even_if_the_server_fails(
    refusal: httpx.Response | Answer, status: int | str
) -> None:
    transport, seen = _transport(refusal, retrying=True)

    with pytest.raises(LlmClientError) as raised:
        transport.submit([("a", CLOSED)])

    assert raised.value.status == status
    assert len(seen) == 1


# Reading is safe to repeat, so the client's retries cover it.
def test_a_retrying_transport_reads_rows_after_the_server_recovers() -> None:
    transport, seen = _transport(
        httpx.Response(503, headers={"retry-after-ms": "1"}, json={}),
        _page([]),
        retrying=True,
    )

    assert transport.rows("batch_abc123", "openai") == ()
    assert len(seen) == 2


def test_a_real_transport_built_without_a_key_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")

    with pytest.raises(MissingApiKeyError, match="OPENROUTER_API_KEY"):
        RealBatchTransport()


def _texts_along_the_chain(error: BaseException) -> list[str]:
    texts: list[str] = [repr(vars(error))]
    link: BaseException | None = error
    while link is not None:
        texts += [str(link), repr(link)]
        link = link.__cause__ or link.__context__

    return texts


def _submit(transport: RealBatchTransport) -> object:
    return transport.submit([("a", CLOSED)])


def _status(transport: RealBatchTransport) -> object:
    return transport.status("batch_abc123")


def _rows(transport: RealBatchTransport) -> object:
    return transport.rows("batch_abc123", "openai")


OPERATIONS = pytest.mark.parametrize(
    "operation", [_submit, _status, _rows], ids=["submit", "status", "rows"]
)


@OPERATIONS
def test_a_dropped_operation_raises_its_kind_and_never_shows_the_key(
    operation: Callable[[RealBatchTransport], object],
) -> None:
    transport, seen = _transport(_quoting_headers(httpx.ConnectError))

    with pytest.raises(LlmClientError) as raised:
        operation(transport)

    assert seen[0].headers["Authorization"] == f"Bearer {SENTINEL_KEY}"
    assert (raised.value.status, raised.value.body) == (
        "connection",
        "ConnectError",
    )
    assert [
        t for t in _texts_along_the_chain(raised.value) if SENTINEL_KEY in t
    ] == []


@OPERATIONS
def test_a_refused_operation_gives_its_status_and_body_and_never_the_key(
    operation: Callable[[RealBatchTransport], object],
) -> None:
    transport, _ = _transport(
        httpx.Response(
            402,
            headers={"x-request-id": "req-77"},
            json={"error": {"code": 402, "message": "Insufficient credits"}},
        )
    )

    with pytest.raises(LlmClientError) as raised:
        operation(transport)

    assert (raised.value.status, raised.value.body) == (
        402,
        '{"error":{"code":402,"message":"Insufficient credits"}}',
    )
    assert [
        t
        for t in _texts_along_the_chain(raised.value)
        if SENTINEL_KEY in t or "req-77" in t
    ] == []


def test_no_returned_value_holds_the_key() -> None:
    transport, _ = _transport(
        httpx.Response(202, json=_batch()),
        httpx.Response(200, json=_batch("completed")),
        _page(
            [
                _good_row(
                    "a",
                    "{}",
                    {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                ),
                {"id": "r", "custom_id": "b", "response": None, "error": ERROR},
            ]
        ),
    )

    returned = [
        transport.submit([("a", CLOSED)]),
        transport.status("batch_abc123"),
        transport.rows("batch_abc123", "openai"),
    ]

    assert SENTINEL_KEY not in repr(returned)
