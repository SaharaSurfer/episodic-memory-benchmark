import pytest

from mbench.core.llm_client.batch_transport import (
    BatchRow,
    BatchStatus,
    RowError,
)
from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    Message,
    Role,
)
from tests.core.llm_client.fake_batch_transport import (
    FakeBatchTransport,
    rows_answering,
)
from tests.core.llm_client.fake_client import answered


def _request(content: str, model: str = "openai/gpt-6-luna") -> LlmRequest:
    return LlmRequest(
        model=model,
        provider="openai",
        messages=(Message(Role.USER, content),),
        sampling={},
        response_schema=None,
    )


def test_a_submitted_batch_is_kept_in_progress_under_a_new_id() -> None:
    transport = FakeBatchTransport()
    first = [("a", _request("one")), ("b", _request("two"))]

    ids = [transport.submit(first), transport.submit([("c", _request("x"))])]

    assert ids == ["batch-1", "batch-2"]
    assert transport.batches["batch-1"] == tuple(first)
    assert transport.status("batch-1") is BatchStatus.IN_PROGRESS


def test_a_batch_the_real_transport_refuses_is_refused() -> None:
    transport = FakeBatchTransport()

    with pytest.raises(ValueError, match="one model and provider"):
        transport.submit(
            [("a", _request("one")), ("b", _request("two", "openai/sol"))]
        )

    assert transport.batches == {}


def test_a_finished_batch_gives_the_rows_it_was_finished_with() -> None:
    transport = FakeBatchTransport()
    items = [("a", _request("one")), ("b", _request("two"))]
    batch_id = transport.submit(items)

    with pytest.raises(LlmClientError) as raised:
        transport.rows(batch_id, "openai")
    assert raised.value.status == 409

    failed = RowError(None, '{"message":"overloaded"}')
    transport.finish(
        batch_id,
        rows_answering(
            items,
            lambda r: failed
            if r.messages[0].content == "two"
            else answered("A"),
        ),
    )

    assert transport.status(batch_id) is BatchStatus.FINISHED
    assert transport.rows(batch_id, "openai") == (
        BatchRow("a", answered("A")),
        BatchRow("b", failed),
    )


@pytest.mark.parametrize(
    "status", [BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED]
)
def test_an_ended_batch_reports_its_status_and_has_no_rows(
    status: BatchStatus,
) -> None:
    transport = FakeBatchTransport()
    batch_id = transport.submit([("a", _request("one"))])

    transport.end(batch_id, status)

    assert transport.status(batch_id) is status
    assert transport.rows(batch_id, "openai") == ()


def test_an_id_never_given_is_not_found() -> None:
    with pytest.raises(LlmClientError) as raised:
        FakeBatchTransport().status("batch-9")

    assert raised.value.status == 404
