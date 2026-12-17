import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from mbench.core.llm_client.client import (
    Blocked,
    LlmBlockedError,
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Message,
    ResponseSchema,
    Role,
    Usage,
)
from mbench.core.llm_client.recording import (
    BrokenCassetteError,
    CassetteOpenError,
    MissingRecordingError,
    RecordingClient,
    RecordingStoreError,
    StrictReplayKeepError,
    cassette_file,
    recorded_usage,
)
from tests.core.llm_client.fake_client import (
    FakeClient,
    answered,
    echo,
    no_call,
)

LABEL = "1234/render/0"

GREETING = LlmRequest(
    model="vendor/model",
    provider="host/fp8",
    messages=(
        Message(Role.SYSTEM, "Be brief."),
        Message(Role.USER, "Café?"),
    ),
    sampling={"temperature": 1.3, "top_k": 40},
    response_schema=None,
)

SCHEMA = ResponseSchema(
    name="turn",
    schema={"type": "object", "properties": {"text": {"type": "string"}}},
)

TURN = LlmRequest(
    model="vendor/model",
    provider="host/fp8",
    messages=(Message(Role.USER, "Next turn."),),
    sampling={},
    response_schema=SCHEMA,
)

GREETING_FORM = {
    "model": "vendor/model",
    "provider": "host/fp8",
    "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Café?"},
    ],
    "sampling": {"temperature": 1.3, "top_k": 40},
    "response_schema": None,
}

TURN_FORM = {
    "model": "vendor/model",
    "provider": "host/fp8",
    "messages": [{"role": "user", "content": "Next turn."}],
    "sampling": {},
    "response_schema": {
        "name": "turn",
        "schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    },
}

# The canonical JSON of the label and each request: sorted keys, no
# whitespace, UTF-8.
GREETING_KEYED = (
    '{"label":"1234/render/0","request":{"messages":['
    '{"content":"Be brief.","role":"system"},'
    '{"content":"Café?","role":"user"}],'
    '"model":"vendor/model","provider":"host/fp8","response_schema":null,'
    '"sampling":{"temperature":1.3,"top_k":40}}}'
)
TURN_KEYED = (
    '{"label":"1234/render/0","request":{"messages":['
    '{"content":"Next turn.","role":"user"}],'
    '"model":"vendor/model","provider":"host/fp8","response_schema":'
    '{"name":"turn","schema":{"properties":{"text":{"type":"string"}},'
    '"type":"object"}},"sampling":{}}}'
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cassette_path(store: Path) -> Path:
    return cassette_file(store, LABEL)


def _cassette_lines(store: Path) -> list[dict[str, object]]:
    text = _cassette_path(store).read_text("utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _numbered(prefix: str) -> Callable[[LlmRequest], LlmResponse]:
    """A responder whose nth answer is the prefix and n, whatever is asked."""

    answered = 0

    def respond(_: LlmRequest) -> LlmResponse:
        nonlocal answered
        answered += 1
        return LlmResponse(
            text=f"{prefix} {answered}",
            model="vendor/model",
            provider="host/fp8",
            usage=Usage(input_tokens=10, output_tokens=2, cost=None),
        )

    return respond


def _echo_form(request: LlmRequest) -> dict[str, object]:
    return {
        "text": echo(request).text,
        "model": "fake/echo-model",
        "provider": "fake-provider",
        "usage": {"input_tokens": 12, "output_tokens": 7, "cost": 0.00042},
    }


def test_a_request_on_an_empty_store_is_called_and_on_disk_when_it_returns(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    fake = FakeClient(echo)

    with RecordingClient(fake, store).cassette(LABEL) as client:
        response = client.complete(GREETING)
        lines = _cassette_lines(store)

    assert fake.calls == [GREETING]
    assert response == echo(GREETING)
    assert lines == [
        {
            "key": _sha256(GREETING_KEYED),
            "attempt": 0,
            "request": GREETING_FORM,
            "response": _echo_form(GREETING),
        }
    ]


def test_a_recorded_request_is_answered_on_a_later_opening_with_no_call(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        recorded = client.complete(GREETING)
    fake = FakeClient(no_call)

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        response = client.complete(GREETING)

    assert response == recorded
    assert fake.calls == []


def test_a_different_request_on_the_cassette_is_a_call_and_a_second_line(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
    fake = FakeClient(echo)

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        client.complete(TURN)

    assert fake.calls == [TURN]
    assert _cassette_lines(tmp_path) == [
        {
            "key": _sha256(GREETING_KEYED),
            "attempt": 0,
            "request": GREETING_FORM,
            "response": _echo_form(GREETING),
        },
        {
            "key": _sha256(TURN_KEYED),
            "attempt": 0,
            "request": TURN_FORM,
            "response": _echo_form(TURN),
        },
    ]


@pytest.mark.parametrize(
    "usage",
    [
        Usage(input_tokens=1500, output_tokens=42, cost=0.000125),
        Usage(input_tokens=1500, output_tokens=42, cost=None),
        Usage(
            input_tokens=1500,
            output_tokens=42,
            cost=0.000125,
            reasoning_tokens=30,
            cached_input_tokens=1024,
        ),
        Usage(
            input_tokens=1500,
            output_tokens=42,
            cost=None,
            reasoning_tokens=0,
            cached_input_tokens=0,
        ),
    ],
    ids=["with_cost", "without_cost", "with_details", "with_zero_details"],
)
def test_a_response_reads_back_equal_to_the_one_recorded(
    tmp_path: Path, usage: Usage
) -> None:
    given = LlmResponse(
        text='{"text": "Sure — 3 €."}\n',
        model="vendor/model-2025-01",
        provider="host/fp8",
        usage=usage,
    )
    with RecordingClient(FakeClient(lambda _: given), tmp_path).cassette(
        LABEL
    ) as client:
        client.complete(GREETING)

    with RecordingClient(FakeClient(no_call), tmp_path).cassette(
        LABEL
    ) as client:
        read = client.complete(GREETING)

    assert read == given


def test_repeated_requests_are_attempts_read_back_in_order_then_a_call(
    tmp_path: Path,
) -> None:
    first = FakeClient(_numbered("first"))
    with RecordingClient(first, tmp_path).cassette(LABEL) as client:
        for _ in range(3):
            client.complete(GREETING)

    assert first.calls == [GREETING, GREETING, GREETING]
    assert [line["attempt"] for line in _cassette_lines(tmp_path)] == [0, 1, 2]

    later = FakeClient(_numbered("later"))
    with RecordingClient(later, tmp_path).cassette(LABEL) as client:
        read = [client.complete(GREETING).text for _ in range(3)]

        assert later.calls == []

        fourth = client.complete(GREETING)

    assert read == ["first 1", "first 2", "first 3"]
    assert later.calls == [GREETING]
    assert fourth.text == "later 1"


def test_the_key_is_equal_whatever_the_sampling_order(
    tmp_path: Path,
) -> None:
    reordered = replace(GREETING, sampling={"top_k": 40, "temperature": 1.3})
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        recorded = client.complete(GREETING)
    fake = FakeClient(no_call)

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        read = client.complete(reordered)

    assert read == recorded
    assert fake.calls == []


def test_a_failed_call_takes_no_attempt_index(tmp_path: Path) -> None:
    outcomes: list[LlmResponse | Exception] = [
        ConnectionError("dropped"),
        echo(GREETING),
    ]
    fake = FakeClient(lambda _: outcomes.pop(0))

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        with pytest.raises(ConnectionError):
            client.complete(GREETING)
        client.complete(GREETING)

    assert [line["attempt"] for line in _cassette_lines(tmp_path)] == [0]


def test_a_client_error_on_a_cassette_names_its_label_and_records_nothing(
    tmp_path: Path,
) -> None:
    outcomes: list[LlmResponse | Exception] = [
        echo(GREETING),
        LlmClientError(503, "upstream overloaded"),
    ]
    fake = FakeClient(lambda _: outcomes.pop(0))

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        before = _cassette_path(tmp_path).read_bytes()
        with pytest.raises(LlmClientError) as raised:
            client.complete(TURN)

    assert (raised.value.status, raised.value.cassette) == (503, LABEL)
    assert str(raised.value) == (
        "LLM call failed with status 503 on cassette '1234/render/0':"
        " upstream overloaded"
    )
    assert _cassette_path(tmp_path).read_bytes() == before


BLOCK = Blocked(400, '{"error":{"code":"data_inspection_failed"}}')


def test_a_block_on_a_cassette_keeping_blocks_is_recorded_then_raised(
    tmp_path: Path,
) -> None:
    outcomes: list[LlmResponse | Exception] = [
        LlmBlockedError(BLOCK),
        echo(GREETING),
    ]
    fake = FakeClient(lambda _: outcomes.pop(0))

    with RecordingClient(fake, tmp_path).cassette(
        LABEL, keeps_blocks=True
    ) as client:
        with pytest.raises(LlmBlockedError) as raised:
            client.complete(GREETING)
        # The block took attempt 0, so the same request is a call again.
        client.complete(GREETING)

    assert (raised.value.blocked, raised.value.cassette) == (BLOCK, LABEL)
    assert _cassette_lines(tmp_path) == [
        {
            "key": _sha256(GREETING_KEYED),
            "attempt": 0,
            "request": GREETING_FORM,
            "blocked": {
                "status": 400,
                "body": '{"error":{"code":"data_inspection_failed"}}',
            },
        },
        {
            "key": _sha256(GREETING_KEYED),
            "attempt": 1,
            "request": GREETING_FORM,
            "response": _echo_form(GREETING),
        },
    ]
    # A block is never billed, so it reports no usage.
    assert recorded_usage(tmp_path, LABEL) == (
        Usage(input_tokens=12, output_tokens=7, cost=0.00042),
    )


@pytest.mark.parametrize("strict", [False, True], ids=["calling", "strict"])
def test_a_recorded_block_is_raised_again_with_no_call(
    tmp_path: Path, strict: bool
) -> None:
    with RecordingClient(
        FakeClient(lambda _: LlmBlockedError(BLOCK)), tmp_path
    ).cassette(LABEL, keeps_blocks=True) as client:
        with pytest.raises(LlmBlockedError):
            client.complete(GREETING)
    fake = FakeClient(no_call)

    with RecordingClient(None if strict else fake, tmp_path).cassette(
        LABEL, keeps_blocks=True
    ) as client:
        missing = client.missing([GREETING])
        with pytest.raises(LlmBlockedError) as raised:
            client.complete(GREETING)

    assert (raised.value.blocked, raised.value.cassette) == (BLOCK, LABEL)
    assert missing == ()
    assert fake.calls == []


# The render pass's cassettes: a block stops the render as any error does.
def test_a_block_on_a_cassette_not_keeping_blocks_records_nothing(
    tmp_path: Path,
) -> None:
    fake = FakeClient(lambda _: LlmBlockedError(BLOCK))

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        with pytest.raises(LlmBlockedError) as raised:
            client.complete(GREETING)

    assert (raised.value.blocked, raised.value.cassette) == (BLOCK, LABEL)
    assert not _cassette_path(tmp_path).exists()


def test_strict_replay_answers_what_was_recorded_with_no_key_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        client.complete(TURN)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        read = [client.complete(GREETING), client.complete(TURN)]

    assert read == [echo(GREETING), echo(TURN)]


def test_a_client_is_strict_with_no_inner_client_and_not_with_one(
    tmp_path: Path,
) -> None:
    assert RecordingClient(None, tmp_path).strict
    assert not RecordingClient(FakeClient(no_call), tmp_path).strict


def test_a_response_reporting_reasoning_and_cached_tokens_writes_both(
    tmp_path: Path,
) -> None:
    given = LlmResponse(
        text="Hi.",
        model="vendor/model",
        provider="host/fp8",
        usage=Usage(
            input_tokens=12,
            output_tokens=7,
            cost=None,
            reasoning_tokens=3,
            cached_input_tokens=8,
        ),
    )

    with RecordingClient(FakeClient(lambda _: given), tmp_path).cassette(
        LABEL
    ) as client:
        client.complete(GREETING)

    [line] = _cassette_lines(tmp_path)
    assert line["response"] == {
        "text": "Hi.",
        "model": "vendor/model",
        "provider": "host/fp8",
        "usage": {
            "input_tokens": 12,
            "output_tokens": 7,
            "cost": None,
            "reasoning_tokens": 3,
            "cached_input_tokens": 8,
        },
    }


def test_a_recording_without_reasoning_or_cached_tokens_reads_back_as_none(
    tmp_path: Path,
) -> None:
    # Written as every cassette was before usage kept the two counts.
    line = {
        "key": _sha256(GREETING_KEYED),
        "attempt": 0,
        "request": GREETING_FORM,
        "response": {
            "text": "Hi.",
            "model": "vendor/model",
            "provider": "host/fp8",
            "usage": {"input_tokens": 12, "output_tokens": 7, "cost": None},
        },
    }
    _cassette_path(tmp_path).write_text(json.dumps(line) + "\n", "utf-8")

    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        read = client.complete(GREETING)

    assert read.usage == Usage(
        input_tokens=12,
        output_tokens=7,
        cost=None,
        reasoning_tokens=None,
        cached_input_tokens=None,
    )


def test_a_miss_in_strict_replay_raises_naming_the_cassette(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
    path = _cassette_path(tmp_path)
    before = path.read_bytes()

    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        with pytest.raises(MissingRecordingError, match="1234/render/0"):
            client.complete(TURN)

    assert path.read_bytes() == before


def test_a_cassette_absent_from_the_store_misses_and_creates_no_file(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
    before = sorted(tmp_path.iterdir())

    with RecordingClient(None, tmp_path).cassette("5678/render/0") as client:
        with pytest.raises(MissingRecordingError, match="5678/render/0"):
            client.complete(GREETING)

    assert sorted(tmp_path.iterdir()) == before


@pytest.mark.parametrize("ending", [b"", b"\n"], ids=["cut", "cut-newline"])
def test_a_torn_last_line_is_dropped_called_again_and_the_file_made_whole(
    tmp_path: Path, ending: bytes
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        client.complete(TURN)
    path = _cassette_path(tmp_path)
    whole = path.read_bytes()
    first_end = whole.index(b"\n") + 1
    torn_end = first_end + (len(whole) - first_end) // 2
    path.write_bytes(whole[:torn_end] + ending)
    fake = FakeClient(echo)

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        read = [client.complete(GREETING), client.complete(TURN)]

    assert read == [echo(GREETING), echo(TURN)]
    assert fake.calls == [TURN]
    assert path.read_bytes() == whole


def test_strict_replay_reads_around_a_torn_last_line_and_writes_nothing(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        client.complete(TURN)
    path = _cassette_path(tmp_path)
    whole = path.read_bytes()
    path.write_bytes(whole[:-5])
    torn = path.read_bytes()

    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        read = client.complete(GREETING)
        with pytest.raises(MissingRecordingError, match="1234/render/0"):
            client.complete(TURN)

    assert read == echo(GREETING)
    assert path.read_bytes() == torn


def test_an_empty_cassette_misses_every_request_and_a_full_one_none(
    tmp_path: Path,
) -> None:
    requests = [GREETING, TURN, GREETING]
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        empty = client.missing(requests)
        for request in requests:
            client.complete(request)

    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        full = client.missing(requests)

    assert empty == (0, 1, 2)
    assert full == ()


def test_of_two_identical_requests_with_one_recording_the_second_is_missing(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)

    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        missing = client.missing([TURN, GREETING, GREETING])
        again = client.missing([TURN, GREETING, GREETING])

    assert missing == (0, 2)
    assert again == (0, 2)


def test_a_kept_response_is_read_by_the_next_complete_with_no_call(
    tmp_path: Path,
) -> None:
    fake = FakeClient(no_call)

    with RecordingClient(fake, tmp_path).cassette(LABEL) as client:
        client.keep(GREETING, answered("kept 1"))
        client.keep(GREETING, answered("kept 2"))
        missing = client.missing([GREETING, GREETING, GREETING])
        read = [client.complete(GREETING), client.complete(GREETING)]

    assert missing == (2,)
    assert read == [answered("kept 1"), answered("kept 2")]
    assert fake.calls == []


def test_a_cassette_written_by_keeps_equals_one_written_by_calls(
    tmp_path: Path,
) -> None:
    called_store = tmp_path / "called"
    kept_store = tmp_path / "kept"
    calling = RecordingClient(FakeClient(echo), called_store)
    keeping = RecordingClient(FakeClient(no_call), kept_store)
    with calling.cassette(LABEL) as client:
        client.complete(GREETING)
        client.complete(TURN)
        client.complete(GREETING)

    with keeping.cassette(LABEL) as client:
        client.keep(GREETING, echo(GREETING))
        client.keep(TURN, echo(TURN))
        client.keep(GREETING, echo(GREETING))

    kept = _cassette_path(kept_store).read_bytes()
    assert kept == _cassette_path(called_store).read_bytes()


def test_a_keep_after_a_complete_records_the_next_attempt(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        client.keep(GREETING, answered("kept"))

    assert [line["attempt"] for line in _cassette_lines(tmp_path)] == [0, 1]


def test_a_keep_in_strict_replay_is_refused_and_writes_nothing(
    tmp_path: Path,
) -> None:
    with RecordingClient(None, tmp_path).cassette(LABEL) as client:
        with pytest.raises(StrictReplayKeepError, match="1234/render/0"):
            client.keep(GREETING, answered("kept"))

    assert list(tmp_path.iterdir()) == []


def test_the_recorded_usage_is_each_recordings_in_the_order_called(
    tmp_path: Path,
) -> None:
    usages = iter(
        [
            Usage(input_tokens=10, output_tokens=2, cost=0.5),
            Usage(input_tokens=20, output_tokens=4, cost=None),
            Usage(30, 6, cost=0.25, reasoning_tokens=3, cached_input_tokens=8),
        ]
    )

    def respond(_: LlmRequest) -> LlmResponse:
        return LlmResponse(
            text="Hi.",
            model="vendor/model",
            provider="host/fp8",
            usage=next(usages),
        )

    with RecordingClient(FakeClient(respond), tmp_path).cassette(
        LABEL
    ) as client:
        client.complete(GREETING)
        client.complete(TURN)
        client.complete(GREETING)

    assert recorded_usage(tmp_path, LABEL) == (
        Usage(input_tokens=10, output_tokens=2, cost=0.5),
        Usage(input_tokens=20, output_tokens=4, cost=None),
        Usage(30, 6, cost=0.25, reasoning_tokens=3, cached_input_tokens=8),
    )


def test_the_recorded_usage_of_a_cassette_not_in_the_store_is_none(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
    before = sorted(tmp_path.iterdir())

    assert recorded_usage(tmp_path, "5678/render/0") is None
    assert recorded_usage(tmp_path / "absent", LABEL) is None
    assert sorted(tmp_path.iterdir()) == before


def test_the_recorded_usage_reads_around_a_torn_last_line_and_writes_nothing(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        client.complete(TURN)
    path = _cassette_path(tmp_path)
    path.write_bytes(path.read_bytes()[:-5])
    torn = path.read_bytes()

    assert recorded_usage(tmp_path, LABEL) == (
        Usage(input_tokens=12, output_tokens=7, cost=0.00042),
    )
    assert path.read_bytes() == torn


def test_a_broken_line_before_the_last_is_refused_naming_the_file(
    tmp_path: Path,
) -> None:
    with RecordingClient(FakeClient(echo), tmp_path).cassette(LABEL) as client:
        client.complete(GREETING)
        client.complete(TURN)
    path = _cassette_path(tmp_path)
    first, second = path.read_text("utf-8").splitlines(keepends=True)
    path.write_text(first[: len(first) // 2] + "\n" + second, "utf-8")
    broken = path.read_bytes()
    recording = RecordingClient(FakeClient(no_call), tmp_path)

    with pytest.raises(BrokenCassetteError, match=rf"{path.name}.* line 1\b"):
        with recording.cassette(LABEL):
            pass

    assert path.read_bytes() == broken


def test_a_label_open_is_refused_until_its_cassette_is_closed(
    tmp_path: Path,
) -> None:
    recording = RecordingClient(FakeClient(echo), tmp_path)

    with recording.cassette(LABEL):
        with pytest.raises(CassetteOpenError, match="1234/render/0"):
            with recording.cassette(LABEL):
                pass

    with recording.cassette(LABEL) as client:
        client.complete(GREETING)


def test_two_different_labels_are_open_at_once(tmp_path: Path) -> None:
    recording = RecordingClient(FakeClient(echo), tmp_path)

    with (
        recording.cassette(LABEL) as first,
        recording.cassette("5678/render/0") as second,
    ):
        first.complete(GREETING)
        second.complete(GREETING)

    assert sorted(tmp_path.iterdir()) == sorted(
        [
            _cassette_path(tmp_path),
            cassette_file(tmp_path, "5678/render/0"),
        ]
    )


def test_a_cassettes_file_is_named_by_its_labels_sha256(
    tmp_path: Path,
) -> None:
    # Stores outlive the code that wrote them, so the naming is pinned.
    assert cassette_file(tmp_path, LABEL) == (
        tmp_path / f"{_sha256(LABEL)}.jsonl"
    )


def test_a_store_that_is_a_file_is_refused_and_left_as_it_was(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    store.write_text("mine")

    with pytest.raises(RecordingStoreError) as raised:
        RecordingClient(FakeClient(no_call), store)

    assert str(raised.value) == f"{store}: is not a directory"
    assert store.read_text() == "mine"


def test_a_store_not_yet_made_is_taken_and_not_made(tmp_path: Path) -> None:
    store = tmp_path / "store"

    RecordingClient(FakeClient(no_call), store)

    assert not store.exists()
