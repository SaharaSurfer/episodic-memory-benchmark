from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, Literal, Protocol

from mbench.core.records.frozen import freeze_fields

# A sampling value a request sends, under the provider's name for it.
type SamplingValue = int | float | str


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


class LlmClient(Protocol):
    """Anything that answers a request: the real API, a recording, a fake."""

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The response to the request."""
        ...
