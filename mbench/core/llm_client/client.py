import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, Literal, Protocol

from mbench.core.records.frozen import freeze_fields

# A sampling value a request sends, under the provider's name for it.
type SamplingValue = int | float | str


class _SamplingKind(StrEnum):
    """The kind of value a sampling name takes."""

    NUMBER = auto()
    INTEGER = auto()
    EFFORT = auto()


# OpenRouter's request names, which its SDK mirrors, so they are known here
# without the SDK. Anything else, such as a name that pins or sends the call,
# is no sampling name; ranges are left to the provider, whose refusal is a
# client error already.
_SAMPLING_KINDS: Mapping[str, _SamplingKind] = {
    "temperature": _SamplingKind.NUMBER,
    "top_p": _SamplingKind.NUMBER,
    "top_a": _SamplingKind.NUMBER,
    "min_p": _SamplingKind.NUMBER,
    "frequency_penalty": _SamplingKind.NUMBER,
    "presence_penalty": _SamplingKind.NUMBER,
    "repetition_penalty": _SamplingKind.NUMBER,
    "top_k": _SamplingKind.INTEGER,
    "seed": _SamplingKind.INTEGER,
    "max_tokens": _SamplingKind.INTEGER,
    "max_completion_tokens": _SamplingKind.INTEGER,
    "reasoning_effort": _SamplingKind.EFFORT,
}

# The names a request may carry, for a reader that allows only some of them.
SAMPLING_NAMES = frozenset(_SAMPLING_KINDS)

_REASONING_EFFORTS = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


def sampling_problem(name: str, value: object) -> str | None:
    """What is wrong with sending the value under the name, if anything."""

    kind = _SAMPLING_KINDS.get(name)
    if kind is None:
        names = ", ".join(sorted(_SAMPLING_KINDS))
        return f"is not a sampling setting; one of {names}"

    # A bool is an int to Python, but TOML's true is no number.
    if kind is _SamplingKind.NUMBER:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "needs a number"
        # JSON has no infinity and no NaN, so a request can't carry them.
        if not math.isfinite(value):
            return "needs a finite number"
    elif kind is _SamplingKind.INTEGER:
        # The SDK would send 2.0 as 2 while the cassette recorded 2.0.
        if isinstance(value, bool) or not isinstance(value, int):
            return "needs an integer"
    elif kind is _SamplingKind.EFFORT and value not in _REASONING_EFFORTS:
        return f"needs one of {', '.join(_REASONING_EFFORTS)}"

    return None


class Role(StrEnum):
    """Who a message of the API's conversation is from."""

    SYSTEM = auto()
    USER = auto()
    ASSISTANT = auto()


@dataclass(frozen=True)
class Message:
    """One message of the conversation sent, as the API takes it."""

    role: Role
    content: str


@dataclass(frozen=True)
class ResponseSchema:
    """The JSON Schema the response's text is asked to follow, and its name."""

    name: str
    schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Hold the schema read-only, so the caller's dict can't change it."""

        freeze_fields(self)


@dataclass(frozen=True)
class LlmRequest:
    """Everything that decides a response: model, provider, messages, more."""

    model: str
    # The one provider asked to serve the call.
    provider: str
    messages: tuple[Message, ...]
    # Sent as given; none leaves every value at the endpoint's default.
    sampling: Mapping[str, SamplingValue]
    response_schema: ResponseSchema | None

    def __post_init__(self) -> None:
        """Hold the sampling read-only, so the caller's dict can't change it."""

        freeze_fields(self)


@dataclass(frozen=True)
class Usage:
    """What the provider reported a call used."""

    input_tokens: int
    output_tokens: int
    # Not every response reports one.
    cost: float | None
    # Each where the response reports it. The reasoning tokens are a detail
    # of the output tokens.
    reasoning_tokens: int | None = None
    # The input tokens read from the provider's prompt cache: generally a
    # part of the input tokens, though a replayed cache hit may count the two
    # over different tokens.
    cached_input_tokens: int | None = None


@dataclass(frozen=True)
class LlmResponse:
    """A call's answer: its text exactly as returned, and who served it."""

    # Never parsed here: what counts as valid is each caller's to decide.
    text: str
    model: str
    provider: str
    usage: Usage


class LlmClientError(Exception):
    """A failed call: its HTTP status or a lost connection, and the body."""

    # It holds no header and no part of the request, so nothing it says can
    # carry the key.
    def __init__(
        self,
        status: int | Literal["connection"],
        body: str,
        cassette: str | None = None,
    ) -> None:
        """Keep what failed and, once known, the label of its cassette."""

        # For a lost connection there is no body: it names the kind of
        # failure instead, such as a refusal or a timeout.
        self.status: int | Literal["connection"] = status
        self.body = body
        self.cassette = cassette

        failed = "connection" if status == "connection" else f"status {status}"
        where = "" if cassette is None else f" on cassette {cassette!r}"
        super().__init__(f"LLM call failed with {failed}{where}: {body}")

    def on_cassette(self, label: str) -> "LlmClientError":
        """The same failure, naming the cassette it happened on."""

        return LlmClientError(self.status, self.body, label)


@dataclass(frozen=True)
class Blocked:
    """A call the provider declined for its input's content: what it said."""

    status: int
    body: str


class LlmBlockedError(LlmClientError):
    """A call the provider declined for its input's content: final as it is."""

    def __init__(self, blocked: Blocked, cassette: str | None = None) -> None:
        """Keep the block and, once known, the label of its cassette."""

        super().__init__(blocked.status, blocked.body, cassette)
        self.blocked = blocked

    def on_cassette(self, label: str) -> "LlmBlockedError":
        """The same block, naming the cassette it happened on."""

        return LlmBlockedError(self.blocked, label)


class LlmClient(Protocol):
    """Anything that answers a request: the real API, a recording, a fake."""

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The response to the request."""
        ...
