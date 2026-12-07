from collections.abc import Mapping

import pytest

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    Message,
    Role,
    SamplingValue,
)
from tests.core.llm_client.fake_client import FakeClient, echo, failing_on


def _request(content: str, sampling: Mapping[str, SamplingValue]) -> LlmRequest:
    return LlmRequest(
        model="vendor/model",
        provider="host/fp8",
        messages=(Message(Role.USER, content),),
        sampling=sampling,
        response_schema=None,
    )


def test_echo_answers_equal_requests_alike_whatever_their_maps_order() -> None:
    first = _request("Hello", {"temperature": 1.3, "top_k": 40})
    second = _request("Hello", {"top_k": 40, "temperature": 1.3})

    assert echo(first) == echo(second)


def test_echo_answers_different_requests_with_different_texts() -> None:
    sampling = {"temperature": 1.3}

    assert echo(_request("Hello", sampling)).text != (
        echo(_request("Goodbye", sampling)).text
    )


def test_failing_on_raises_a_client_error_on_a_chosen_request_alone() -> None:
    sampling = {"temperature": 1.3}
    chosen = _request("Goodbye", sampling)
    other = _request("Hello", sampling)
    fake = FakeClient(failing_on(chosen))

    with pytest.raises(LlmClientError):
        fake.complete(chosen)

    assert fake.complete(other) == echo(other)
    assert fake.calls == [chosen, other]
