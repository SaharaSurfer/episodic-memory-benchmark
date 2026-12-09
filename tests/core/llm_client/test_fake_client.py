from collections.abc import Mapping

import pytest

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    Message,
    Role,
    SamplingValue,
)
from tests.core.llm_client.fake_client import (
    FakeClient,
    answered,
    echo,
    failing_on,
    in_order,
)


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


def test_in_order_answers_each_request_with_the_scripts_next_item() -> None:
    sampling = {"temperature": 1.3}
    error = LlmClientError(503, "upstream overloaded")

    with in_order([answered("one"), error]) as respond:
        fake = FakeClient(respond)
        first = fake.complete(_request("Hello", sampling))
        with pytest.raises(LlmClientError) as raised:
            fake.complete(_request("Hello", sampling))

    assert first.text == "one"
    assert raised.value is error


def test_in_order_fails_the_test_when_its_script_runs_out() -> None:
    with pytest.raises(pytest.fail.Exception, match="the script ran out"):
        with in_order([]) as respond:
            FakeClient(respond).complete(_request("Hello", {}))


def test_in_order_fails_the_test_when_its_script_has_items_left() -> None:
    with pytest.raises(
        pytest.fail.Exception, match="the script has unrequested items left: 1"
    ):
        with in_order([answered("one"), answered("two")]) as respond:
            FakeClient(respond).complete(_request("Hello", {}))
