from collections.abc import Mapping

from mbench.core.llm_client.client import (
    LlmRequest,
    Message,
    Role,
    SamplingValue,
)
from tests.core.llm_client.fake_client import echo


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
