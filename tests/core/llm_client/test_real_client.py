import json
from typing import Any

import httpx
import pytest
from openrouter.components import ChatResult
from openrouter.errors import NoResponseError

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Message,
    ResponseSchema,
    Role,
    Usage,
)
from mbench.core.llm_client.real_client import (
    RETRIES,
    TIMEOUT_MS,
    MissingApiKeyError,
    RealClient,
    call_arguments,
    client_error_of,
    response_of,
)

# Shaped like a real key, so a leak of it can't pass for anything else.
SENTINEL_KEY = "sk-or-v1-sentinel-5f0c2a9e"

GREETING = LlmRequest(
    model="vendor/model",
    provider="host/fp8",
    messages=(
        Message(Role.SYSTEM, "Be brief."),
        Message(Role.USER, "Café?"),
    ),
    sampling={},
    response_schema=None,
)

TURN = LlmRequest(
    model="vendor/model",
    provider="host/fp8",
    messages=(Message(Role.USER, "Say a turn."),),
    sampling={"temperature": 1.3, "top_k": 40, "reasoning_effort": "low"},
    response_schema=ResponseSchema(
        name="turn",
        schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    ),
)


def _result(usage: dict[str, Any] | None) -> ChatResult:
    form: dict[str, Any] = {
        "id": "gen-1",
        "created": 1765000000,
        "model": "vendor/model-20261201",
        "object": "chat.completion",
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"text": "Hi."}'},
            },
            # Never read: only the first choice is the response's text.
            {
                "index": 1,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "second"},
            },
        ],
    }
    if usage is not None:
        form["usage"] = usage

    return ChatResult.model_validate(form)


def test_a_request_without_a_schema_pins_its_provider_and_asks_no_format() -> (
    None
):
    assert call_arguments(GREETING) == {
        "model": "vendor/model",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Café?"},
        ],
        "provider": {"only": ["host/fp8"], "allow_fallbacks": False},
    }


def test_a_request_with_a_schema_asks_it_strict_and_spreads_its_sampling() -> (
    None
):
    assert call_arguments(TURN) == {
        "model": "vendor/model",
        "messages": [{"role": "user", "content": "Say a turn."}],
        "provider": {
            "only": ["host/fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "turn",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        },
        "temperature": 1.3,
        "top_k": 40,
        "reasoning_effort": "low",
    }


# The request holds its schema read-only, and the SDK can't serialize a
# read-only map: compared with ==, one would pass for a dict.
def test_a_schema_reaches_the_call_as_plain_json() -> None:
    response_format = call_arguments(TURN)["response_format"]

    assert json.loads(json.dumps(response_format)) == response_format


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "total_tokens": 40,
                "cost": 0.00042,
            },
            Usage(input_tokens=31, output_tokens=9, cost=0.00042),
        ),
        (
            {"prompt_tokens": 31, "completion_tokens": 9, "total_tokens": 40},
            Usage(input_tokens=31, output_tokens=9, cost=None),
        ),
        (None, Usage(input_tokens=0, output_tokens=0, cost=None)),
    ],
    ids=["with_cost", "without_cost", "without_usage"],
)
def test_a_result_gives_the_first_choice_the_served_model_and_the_usage(
    usage: dict[str, Any] | None, expected: Usage
) -> None:
    assert response_of(TURN, _result(usage)) == LlmResponse(
        text='{"text": "Hi."}',
        model="vendor/model-20261201",
        provider="host/fp8",
        usage=expected,
    )


def test_the_retries_cover_dropped_connections_and_passing_statuses() -> None:
    assert RETRIES.strategy == "backoff"
    assert RETRIES.retry_connection_errors is True
    assert RETRIES.status_codes_override == ["408", "429", "5XX"]


# The SDK's backoff takes its four values in order, so a swap would pass
# a check of the elapsed limit alone.
def test_a_call_backs_off_for_ten_minutes_and_a_request_waits_five() -> None:
    backoff = RETRIES.backoff

    assert (
        backoff.initial_interval,
        backoff.max_interval,
        backoff.exponent,
        backoff.max_elapsed_time,
    ) == (500, 60_000, 1.5, 600_000)
    assert TIMEOUT_MS == 300_000


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_a_real_client_built_without_a_key_is_refused_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", value)

    with pytest.raises(MissingApiKeyError, match="OPENROUTER_API_KEY"):
        RealClient()


def _texts_along_the_chain(error: BaseException) -> list[str]:
    texts: list[str] = []
    link: BaseException | None = error
    while link is not None:
        texts += [str(link), repr(link)]
        link = link.__cause__ or link.__context__

    return texts


# The transport's error quotes the key as a header dump would, so the test
# fails if any part of that message reaches the client error.
def test_a_dropped_call_raises_the_client_error_and_never_shows_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", SENTINEL_KEY)
    sent: list[str] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["Authorization"])
        raise httpx.ConnectError(f"refused, sent {dict(request.headers)}")

    client = RealClient(transport=httpx.MockTransport(refuse), retrying=False)
    with pytest.raises(LlmClientError) as raised:
        client.complete(GREETING)

    # The key did go out, so its absence below is not for want of one.
    assert sent == [f"Bearer {SENTINEL_KEY}"]
    assert (raised.value.status, raised.value.body) == (
        "connection",
        "ConnectError",
    )
    assert [
        text
        for text in _texts_along_the_chain(raised.value)
        if SENTINEL_KEY in text
    ] == []


def test_a_refused_call_raises_its_status_and_body_and_never_shows_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", SENTINEL_KEY)

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            402,
            headers={"x-request-id": "req-77"},
            json={"error": {"code": 402, "message": "Insufficient credits"}},
        )

    client = RealClient(transport=httpx.MockTransport(refuse), retrying=False)
    with pytest.raises(LlmClientError) as raised:
        client.complete(GREETING)

    error = raised.value
    assert (error.status, error.body, error.cassette) == (
        402,
        '{"error":{"code":402,"message":"Insufficient credits"}}',
        None,
    )
    assert str(error) == (
        "LLM call failed with status 402:"
        ' {"error":{"code":402,"message":"Insufficient credits"}}'
    )
    # Its fields too: a header kept on the error would show in neither text.
    assert [
        text
        for text in [*_texts_along_the_chain(error), repr(vars(error))]
        if SENTINEL_KEY in text or "req-77" in text
    ] == []


@pytest.mark.parametrize(
    ("sdk_error", "body"),
    [
        (NoResponseError(), "NoResponseError"),
        (httpx.ReadTimeout("timed out"), "ReadTimeout"),
    ],
    ids=["no_response", "timeout"],
)
def test_an_error_without_a_response_is_a_connection_failure_named_by_its_kind(
    sdk_error: NoResponseError | httpx.RequestError, body: str
) -> None:
    error = client_error_of(sdk_error)

    assert (error.status, error.body) == ("connection", body)
    assert str(error) == f"LLM call failed with connection: {body}"
