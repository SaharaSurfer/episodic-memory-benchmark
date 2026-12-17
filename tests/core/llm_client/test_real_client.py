import json
from dataclasses import replace
from typing import Any

import httpx
import pytest

from mbench.core.llm_client.client import (
    Blocked,
    LlmBlockedError,
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Message,
    ResponseSchema,
    Role,
    SamplingValue,
    Usage,
)
from mbench.core.llm_client.real_client import (
    RETRIES,
    TIMEOUT_MS,
    MissingApiKeyError,
    RealClient,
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


# Only what the SDK requires of a 200's body, a second choice aside: it
# refuses one without `system_fingerprint`, though a null one passes.
def _completion(
    content: Any = '{"text": "Hi."}', usage: dict[str, Any] | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "gen-1",
        "created": 1765000000,
        "model": "vendor/model-20261201",
        "object": "chat.completion",
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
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
        body["usage"] = usage

    return body


def _client_answering(
    *responses: httpx.Response, retrying: bool = False
) -> tuple[RealClient, list[httpx.Request]]:
    """A client answered by the responses in turn, and the requests it sent."""

    seen: list[httpx.Request] = []
    pending = list(responses)

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return pending.pop(0)

    transport = httpx.MockTransport(answer)
    return RealClient(transport=transport, retrying=retrying), seen


@pytest.fixture
def api_key_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", SENTINEL_KEY)


def _sent_body(request: LlmRequest) -> Any:
    """The JSON body the request goes out as, after checking where it goes."""

    client, seen = _client_answering(httpx.Response(200, json=_completion()))
    client.complete(request)

    [sent] = seen
    assert (sent.method, sent.url.path) == ("POST", "/api/v1/chat/completions")
    # As JSON, not as bytes: the SDK orders our keys its own way.
    return json.loads(sent.content)


@pytest.mark.usefixtures("api_key_set")
def test_a_request_without_a_schema_pins_its_provider_and_asks_no_format() -> (
    None
):
    assert _sent_body(GREETING) == {
        "model": "vendor/model",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Café?"},
        ],
        "provider": {"only": ["host/fp8"], "allow_fallbacks": False},
        "stream": False,
    }


@pytest.mark.usefixtures("api_key_set")
def test_a_request_with_a_schema_asks_it_strict_and_spreads_its_sampling() -> (
    None
):
    assert _sent_body(TURN) == {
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
        "stream": False,
    }


# The config lets only these names through, so each must reach the wire as
# written: a value the SDK coerced would differ from the one recorded.
@pytest.mark.usefixtures("api_key_set")
def test_every_sampling_name_is_sent_unchanged() -> None:
    sampling: dict[str, SamplingValue] = {
        "temperature": 1.3,
        "top_p": 0.9,
        "top_k": 40,
        "top_a": 0.1,
        "min_p": 0.05,
        "frequency_penalty": 0.5,
        "presence_penalty": -0.5,
        "repetition_penalty": 1.1,
        "seed": 7,
        "max_tokens": 500,
        "max_completion_tokens": 400,
        "reasoning_effort": "xhigh",
    }

    body = _sent_body(replace(GREETING, sampling=sampling))

    # Each value's type too, as 7 and 7.0 are equal to Python.
    assert {name: (body[name], type(body[name])) for name in sampling} == {
        "temperature": (1.3, float),
        "top_p": (0.9, float),
        "top_k": (40, int),
        "top_a": (0.1, float),
        "min_p": (0.05, float),
        "frequency_penalty": (0.5, float),
        "presence_penalty": (-0.5, float),
        "repetition_penalty": (1.1, float),
        "seed": (7, int),
        "max_tokens": (500, int),
        "max_completion_tokens": (400, int),
        "reasoning_effort": ("xhigh", str),
    }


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
        (
            {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "total_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 24},
                "completion_tokens_details": {"reasoning_tokens": 5},
            },
            Usage(
                input_tokens=31,
                output_tokens=9,
                cost=None,
                reasoning_tokens=5,
                cached_input_tokens=24,
            ),
        ),
        (
            {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "total_tokens": 40,
                "prompt_tokens_details": {"audio_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": None},
            },
            Usage(input_tokens=31, output_tokens=9, cost=None),
        ),
        (
            {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "total_tokens": 40,
                "prompt_tokens_details": None,
                "completion_tokens_details": None,
            },
            Usage(input_tokens=31, output_tokens=9, cost=None),
        ),
        (None, Usage(input_tokens=0, output_tokens=0, cost=None)),
    ],
    ids=[
        "with_cost",
        "without_cost",
        "with_details",
        "with_details_reporting_neither",
        "with_null_details",
        "without_usage",
    ],
)
@pytest.mark.usefixtures("api_key_set")
def test_a_result_gives_the_first_choice_the_served_model_and_the_usage(
    usage: dict[str, Any] | None, expected: Usage
) -> None:
    client, _ = _client_answering(
        httpx.Response(200, json=_completion(usage=usage))
    )

    assert client.complete(TURN) == LlmResponse(
        text='{"text": "Hi."}',
        model="vendor/model-20261201",
        provider="host/fp8",
        usage=expected,
    )


# A null content is an empty answer, left for the caller to judge; a list of
# parts is no answer this client can read.
@pytest.mark.parametrize(
    ("content", "outcome"),
    [
        (None, ""),
        (
            [{"type": "text", "text": "Hi."}],
            TypeError("the first choice's content is not text"),
        ),
    ],
    ids=["null", "parts"],
)
@pytest.mark.usefixtures("api_key_set")
def test_a_content_that_is_not_a_string_is_empty_or_refused(
    content: Any, outcome: str | TypeError
) -> None:
    client, _ = _client_answering(
        httpx.Response(200, json=_completion(content=content))
    )

    if isinstance(outcome, TypeError):
        with pytest.raises(TypeError, match=str(outcome)):
            client.complete(GREETING)
    else:
        assert client.complete(GREETING).text == outcome


# Valid JSON the SDK still refuses: the status and body are all there is.
@pytest.mark.usefixtures("api_key_set")
def test_a_success_the_sdk_cannot_read_raises_its_status_and_body() -> None:
    client, _ = _client_answering(httpx.Response(200, json={"id": "gen-1"}))

    with pytest.raises(LlmClientError) as raised:
        client.complete(GREETING)

    assert (raised.value.status, raised.value.body) == (200, '{"id":"gen-1"}')


# `retry-after-ms` keeps the wait short; the SDK ignores a zero `Retry-After`
# and backs off for its own second instead.
@pytest.mark.usefixtures("api_key_set")
def test_a_retrying_client_answers_after_an_unavailable_server_recovers() -> (
    None
):
    client, seen = _client_answering(
        httpx.Response(503, headers={"retry-after-ms": "1"}, json={}),
        httpx.Response(200, json=_completion()),
        retrying=True,
    )

    assert client.complete(GREETING).text == '{"text": "Hi."}'
    assert len(seen) == 2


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
@pytest.mark.parametrize(
    "kind",
    [httpx.ConnectError, httpx.ReadTimeout],
    ids=lambda kind: kind.__name__,
)
@pytest.mark.usefixtures("api_key_set")
def test_a_dropped_call_raises_the_client_error_and_never_shows_the_key(
    kind: type[httpx.TransportError],
) -> None:
    sent: list[str] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["Authorization"])
        raise kind(f"refused, sent {dict(request.headers)}")

    client = RealClient(transport=httpx.MockTransport(refuse), retrying=False)
    with pytest.raises(LlmClientError) as raised:
        client.complete(GREETING)

    # The key did go out, so its absence below is not for want of one.
    assert sent == [f"Bearer {SENTINEL_KEY}"]
    assert (raised.value.status, raised.value.body) == (
        "connection",
        kind.__name__,
    )
    assert [
        text
        for text in _texts_along_the_chain(raised.value)
        if SENTINEL_KEY in text
    ] == []


@pytest.mark.usefixtures("api_key_set")
def test_a_refused_call_gives_its_status_and_body_and_never_shows_the_key() -> (
    None
):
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


# Alibaba's block as OpenRouter passes it on, ids aside.
ALIBABA_BLOCK = (
    '{"error":{"message":"Provider returned error","code":400,"metadata":'
    '{"raw":"data: {\\"error\\":{\\"code\\":\\"data_inspection_failed\\",'
    '\\"param\\":null,\\"message\\":\\"Input text data may contain'
    ' inappropriate content.\\",\\"type\\":\\"data_inspection_failed\\"}}'
    '\\n\\n","provider_name":"Alibaba","is_byok":false}}}'
)


# Retrying, so a block answered again would show as a second request. The
# account's id OpenRouter adds is dropped, as a block is kept in recordings
# that ship.
@pytest.mark.usefixtures("api_key_set")
def test_a_listed_block_raises_the_block_error_on_its_first_response() -> None:
    sent = ALIBABA_BLOCK[:-1] + ',"user_id":"user_2qFSoULF"}'
    client, seen = _client_answering(
        httpx.Response(400, content=sent.encode()), retrying=True
    )

    with pytest.raises(LlmBlockedError) as raised:
        client.complete(GREETING)

    assert raised.value.blocked == Blocked(400, ALIBABA_BLOCK)
    assert (raised.value.status, raised.value.body) == (400, ALIBABA_BLOCK)
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, '{"error":{"code":400,"message":"invalid model"}}'),
        (403, '{"error":{"code":"data_inspection_failed"}}'),
    ],
    ids=["unlisted 400", "listed text under another status"],
)
@pytest.mark.usefixtures("api_key_set")
def test_an_unlisted_error_stays_a_plain_client_error(
    status: int, body: str
) -> None:
    client, _ = _client_answering(httpx.Response(status, content=body.encode()))

    with pytest.raises(LlmClientError) as raised:
        client.complete(GREETING)

    assert type(raised.value) is LlmClientError
    assert (raised.value.status, raised.value.body) == (status, body)
