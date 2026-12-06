from collections.abc import Mapping
from typing import Any

from openrouter.components import ChatResult
from openrouter.types.basemodel import Unset
from openrouter.utils import BackoffStrategy, RetryConfig

from mbench.core.llm_client.client import LlmRequest, LlmResponse, Usage

# Retries change nothing that was said, so they are the client's, not the
# config's. Past ten minutes a call fails: every finished call is recorded,
# so a long outage is cheaper to stop and resume than to wait out. A
# `Retry-After` the server sends replaces the backoff's own interval.
RETRIES = RetryConfig(
    "backoff",
    BackoffStrategy(500, 60_000, 1.5, 600_000),
    # Connection errors and timeouts alike, which the SDK counts as one.
    retry_connection_errors=True,
    # The SDK retries 5XX alone; a rate limit or a timed-out request passes
    # too, while any other status would fail again the same way.
    status_codes_override=["408", "429", "5XX"],
)
TIMEOUT_MS = 300_000

# Sharing one SDK client across the threads of a pass is safe: its httpx
# client is documented as shareable between threads, and the SDK keeps no
# state per call. Its lazily made sub-clients, such as `chat`, may be made
# twice by two threads, but both wrap the same configuration.


def call_arguments(request: LlmRequest) -> dict[str, Any]:
    """The arguments the SDK's chat call is given for the request."""

    # Only the pinned provider: with fallbacks off, the response's provider
    # is known without the SDK reporting it.
    provider: dict[str, Any] = {
        "only": [request.provider],
        "allow_fallbacks": False,
    }
    schema_format: dict[str, Any] = {}
    schema = request.response_schema
    if schema is not None:
        # A provider that ignored the schema would answer in free text.
        provider["require_parameters"] = True
        schema_format["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.name,
                "strict": True,
                "schema": _plain(schema.schema),
            },
        }

    # Sampling first, so no sampling name can replace what pins the call.
    return {
        **request.sampling,
        "model": request.model,
        "messages": [
            {"role": message.role.value, "content": message.content}
            for message in request.messages
        ],
        "provider": provider,
        **schema_format,
    }


def response_of(request: LlmRequest, result: ChatResult) -> LlmResponse:
    """The response the SDK's result to the request gives."""

    content = result.choices[0].message.content
    # A null content is an empty answer, left for the caller to judge.
    if content is None or isinstance(content, Unset):
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        raise TypeError(f"the first choice's content is not text: {content!r}")

    usage = result.usage
    cost = None if usage is None else usage.cost
    # Absent and null alike: the result reports no cost.
    if isinstance(cost, Unset):
        cost = None

    return LlmResponse(
        text=text,
        model=result.model,
        # The result names no provider; with fallbacks off, only the pinned
        # one can have served it.
        provider=request.provider,
        # A result without usage reports nothing used, not an unknown.
        usage=Usage(
            input_tokens=0 if usage is None else usage.prompt_tokens,
            output_tokens=0 if usage is None else usage.completion_tokens,
            cost=cost,
        ),
    )


def _plain(value: Any) -> Any:
    """The JSON value with its read-only maps as dicts, for the SDK."""

    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]

    return value
