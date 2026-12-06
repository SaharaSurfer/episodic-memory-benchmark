import json
from typing import Any

import pytest
from openrouter.components import ChatResult

from mbench.core.llm_client.client import (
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
    call_arguments,
    response_of,
)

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
