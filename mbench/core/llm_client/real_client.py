import os
from collections.abc import Mapping
from typing import Any

import httpx
from openrouter import OpenRouter
from openrouter.components import ChatResult, ChatUsage
from openrouter.errors import NoResponseError, OpenRouterError
from openrouter.types.basemodel import Unset
from openrouter.utils import BackoffStrategy, RetryConfig
from openrouter.utils.logger import NoOpLogger

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Usage,
)

API_KEY_VARIABLE = "OPENROUTER_API_KEY"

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

# Where the SDK sends; named, so a call the SDK can't make goes there too.
API_URL = "https://openrouter.ai/api/v1"

# Every error the SDK or httpx raises on a call: a status, or no usable
# response at all.
type SdkError = OpenRouterError | NoResponseError | httpx.RequestError
SDK_ERRORS = (OpenRouterError, NoResponseError, httpx.RequestError)


class MissingApiKeyError(Exception):
    """A real client built with no API key in the environment."""


def api_key() -> str:
    """OpenRouter's API key from the environment, or the missing-key error."""

    # Called only where a real client is wanted, so strict replay needs no
    # key. The error names the variable and never a value.
    key = os.environ.get(API_KEY_VARIABLE, "")
    if not key:
        raise MissingApiKeyError(
            f"{API_KEY_VARIABLE} is unset or empty:"
            " a real client needs OpenRouter's API key"
        )

    return key


def openrouter_sdk(key: str, http: httpx.Client, retrying: bool) -> OpenRouter:
    """The SDK, with the key, sending through the HTTP client."""

    return OpenRouter(
        api_key=key,
        server_url=API_URL,
        # Without retries, a test's failed call fails at once.
        retry_config=RETRIES if retrying else None,
        timeout_ms=TIMEOUT_MS,
        # The SDK's default logger writes every request's headers, the key
        # among them, when `OPENROUTER_DEBUG` is set.
        debug_logger=NoOpLogger(),
        # Set up as the SDK's own would be. A test gives a transport that
        # answers in memory, since no test may open a socket; without one,
        # httpx's own reaches the network.
        client=http,
        # Never used: the client is sync. One the SDK made would be closed on
        # a new event loop once garbage, which a test can't open.
        async_client=httpx.AsyncClient(),
    )


class RealClient:
    """The client that calls OpenRouter, through its SDK."""

    # Sharing one across the threads of a pass is safe: its httpx client is
    # documented as shareable between threads, and the SDK keeps no state per
    # call.
    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        retrying: bool = True,
    ) -> None:
        """Read the key from the environment; send through the transport."""

        # Kept, not just its `chat`: the SDK drops its HTTP client once it is
        # garbage.
        self._sdk = openrouter_sdk(
            api_key(),
            httpx.Client(transport=transport, follow_redirects=True),
            retrying,
        )
        # Made here, once, rather than lazily by two threads at once.
        self._chat = self._sdk.chat

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The response OpenRouter gives the request, or the client error."""

        try:
            result = self._chat.send(**call_arguments(request))
        except SDK_ERRORS as error:
            failure = client_error_of(error)
        else:
            return response_of(request.provider, result)

        # Raised outside the handler, so no SDK error is chained to it: one
        # holds the request, the key's header among it, and a transport
        # error's message may quote a header.
        raise failure


def client_error_of(error: SdkError) -> LlmClientError:
    """The client error a failed call's SDK or transport error becomes."""

    if isinstance(error, OpenRouterError):
        return LlmClientError(error.status_code, error.body)

    # Only its kind: a transport error's message may quote the request.
    return LlmClientError("connection", type(error).__name__)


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

    # The config refuses a sampling name that pins the call; sampling first
    # all the same.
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


def response_of(provider: str, result: ChatResult) -> LlmResponse:
    """The response a result gives, served by the provider pinned."""

    content = result.choices[0].message.content
    # A null content is an empty answer, left for the caller to judge.
    if content is None or isinstance(content, Unset):
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        raise TypeError(f"the first choice's content is not text: {content!r}")

    return LlmResponse(
        text=text,
        model=result.model,
        # The result names no provider; with fallbacks off, only the pinned
        # one can have served it.
        provider=provider,
        usage=_usage_of(result.usage),
    )


def _usage_of(usage: ChatUsage | None) -> Usage:
    """The tokens and cost a result reports; none used if it reports none."""

    # A result without usage reports nothing used, not an unknown.
    if usage is None:
        return Usage(input_tokens=0, output_tokens=0, cost=None)

    # Absent and null alike are unreported, for the details and their counts.
    prompt_details = _reported(usage.prompt_tokens_details)
    completion_details = _reported(usage.completion_tokens_details)

    return Usage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cost=_reported(usage.cost),
        reasoning_tokens=(
            None
            if completion_details is None
            else _reported(completion_details.reasoning_tokens)
        ),
        # The SDK reads an absent cached count as None, never as unset.
        cached_input_tokens=(
            None if prompt_details is None else prompt_details.cached_tokens
        ),
    )


def _reported[T](value: T | Unset | None) -> T | None:
    """The value a field of the SDK's holds, or None if absent or null."""

    return None if isinstance(value, Unset) else value


def _plain(value: Any) -> Any:
    """The JSON value with its read-only maps as dicts, for the SDK."""

    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]

    return value
