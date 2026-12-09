import hashlib
import json
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

import pytest

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Usage,
)

# What a fake answers a request with: a response, or an error it raises.
type Responder = Callable[[LlmRequest], LlmResponse | Exception]

ECHO_MODEL = "fake/echo-model"
ECHO_PROVIDER = "fake-provider"
ECHO_USAGE = Usage(input_tokens=12, output_tokens=7, cost=0.00042)


class FakeClient:
    """A client answering from a function of the request, keeping each one."""

    def __init__(self, respond: Responder) -> None:
        """Answer every request through the responder."""

        self._respond = respond
        self.calls: list[LlmRequest] = []

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The responder's response, after keeping the request."""

        self.calls.append(request)

        outcome = self._respond(request)
        if isinstance(outcome, Exception):
            raise outcome

        return outcome


def echo(request: LlmRequest) -> LlmResponse:
    """A response whose text is a hash of the request, the rest fixed."""

    # A function of the request alone, so it answers alike under any thread
    # order; its maps sorted, as equal requests may list them in any order.
    schema = request.response_schema
    form = [
        request.model,
        request.provider,
        [[message.role, message.content] for message in request.messages],
        request.sampling,
        None if schema is None else [schema.name, schema.schema],
    ]
    written = json.dumps(form, sort_keys=True, default=dict)
    digest = hashlib.sha256(written.encode()).hexdigest()

    return answered(f"echo {digest[:16]}")


def failing_on(*chosen: LlmRequest) -> Responder:
    """Echo, but answer each chosen request with a client error."""

    def respond(request: LlmRequest) -> LlmResponse | Exception:
        """The error for a chosen request; echo's response for any other."""

        if request in chosen:
            return LlmClientError(503, "upstream overloaded")
        return echo(request)

    return respond


def no_call(request: LlmRequest) -> LlmResponse:
    """Fail the test: the request should have been answered from the store."""

    raise AssertionError(f"unexpected call: {request!r}")


def answered(text: str) -> LlmResponse:
    """A response of the text, served as echo's are."""

    return LlmResponse(
        text=text, model=ECHO_MODEL, provider=ECHO_PROVIDER, usage=ECHO_USAGE
    )


@contextmanager
def in_order(
    script: Iterable[LlmResponse | Exception],
) -> Iterator[Responder]:
    """Answer each request with the script's next item, all of it used."""

    left = deque(script)

    def respond(request: LlmRequest) -> LlmResponse | Exception:
        """The script's next item, failing the test once none is left."""

        if not left:
            pytest.fail("the script ran out before the requests did")
        return left.popleft()

    yield respond

    # Checked only when the block ends without raising: a test expecting an
    # error stops the requests early on purpose.
    if left:
        pytest.fail(f"the script has unrequested items left: {len(left)}")
