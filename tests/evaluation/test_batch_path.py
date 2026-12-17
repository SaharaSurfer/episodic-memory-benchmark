from collections.abc import Sequence
from pathlib import Path

import pytest

from mbench.core.llm_client.batch_transport import (
    BatchRow,
    BatchStatus,
    BilledCost,
    RowError,
)
from mbench.core.llm_client.client import (
    LlmRequest,
    LlmResponse,
    Message,
    Role,
)
from mbench.core.llm_client.recording import RecordingClient, cassette_file
from mbench.evaluation.batch_path import (
    BatchOutcome,
    BatchPath,
    Collected,
    Ended,
    PathSubject,
    PendingBatchError,
    RowsFailed,
    SeenBatch,
    UnitItems,
    Waiting,
)
from mbench.evaluation.run_directory import (
    EndedBatch,
    PendingBatch,
    RunFileError,
    pending_name,
    read_ended_batches,
    read_pending_batch,
    write_pending,
)
from mbench.pass_run import BatchRefusedError
from tests.core.llm_client.fake_batch_transport import FakeBatchTransport
from tests.core.llm_client.fake_client import FakeClient, answered, no_call
from tests.directory import files

# Each unit's five custom ids end in these, in order.
CONDITIONS = ("a", "b", "c", "d", "e")
# What a first submit of big's two units, nothing recorded, saves.
FIRST = PendingBatch(
    "big",
    "batch-1",
    tuple(f"{unit}/big/{c}" for unit in ("u0", "u1") for c in CONDITIONS),
)


def _request(text: str) -> LlmRequest:
    """A request of the one user message."""

    return LlmRequest(
        model="maker/big",
        provider="maker",
        messages=(Message(Role.USER, text),),
        sampling={},
        response_schema=None,
    )


def _requests(unit: str) -> tuple[LlmRequest, ...]:
    """The unit's five requests, its last two alike."""

    # Two alike, so each is told apart only by its attempt index.
    return (
        _request(f"{unit} one"),
        _request(f"{unit} two"),
        _request(f"{unit} three"),
        _request(f"{unit} same"),
        _request(f"{unit} same"),
    )


def _ids(unit: str) -> tuple[str, ...]:
    """The unit's five custom ids, in order."""

    return tuple(f"{unit}/{condition}" for condition in CONDITIONS)


def _unit(unit: str, subject: str = "big", *, owed: bool = True) -> UnitItems:
    """The Subject's unit of that name, with no answer file if owed."""

    ids = _ids(f"{unit}/{subject}")

    return UnitItems(
        label=f"label {unit}/{subject}",
        ids=ids,
        names={
            custom_id: f"unit {unit} subject {subject} condition {condition}"
            for custom_id, condition in zip(ids, CONDITIONS, strict=True)
        },
        owed=owed,
        requests=lambda: _requests(f"{unit}/{subject}"),
    )


def _subject(
    name: str = "big", units: Sequence[str] = ("u0", "u1"), *, owed: bool = True
) -> PathSubject:
    """The Subject with those units."""

    return PathSubject(
        name,
        "maker",
        tuple(_unit(unit, name, owed=owed) for unit in units),
    )


def _path(
    tmp_path: Path,
    transport: FakeBatchTransport,
    subjects: Sequence[PathSubject] = (),
) -> BatchPath:
    """The batch path over the test's run, made as a run makes it, and store."""

    run = tmp_path / "run"
    run.mkdir(exist_ok=True)

    return BatchPath(
        run,
        RecordingClient(FakeClient(no_call), tmp_path / "store"),
        transport,
        subjects or (_subject(),),
    )


def _row_response(custom_id: str) -> LlmResponse:
    """What a test's batch answers the request under that id with."""

    return answered(f"row {custom_id}")


# What a test's batch is billed, where it is billed.
BILLED = BilledCost(0.0125, 1000, 50, is_byok=False)


def _finish(
    transport: FakeBatchTransport,
    batch_id: str,
    billed: BilledCost | None = BILLED,
) -> None:
    """Finish the batch with a row for each request, in reverse order."""

    transport.finish(
        batch_id,
        reversed(
            [
                BatchRow(custom_id, _row_response(custom_id))
                for custom_id, _ in transport.batches[batch_id]
            ]
        ),
        billed,
    )


def _kept_store(store: Path, units: Sequence[str]) -> dict[str, bytes]:
    """The store's files had each unit's rows been kept in order."""

    client = RecordingClient(FakeClient(no_call), store)
    for unit in units:
        with client.cassette(f"label {unit}") as cassette:
            for custom_id, request in zip(
                _ids(unit), _requests(unit), strict=True
            ):
                cassette.keep(request, _row_response(custom_id))

    return files(store)


def test_only_the_owed_requests_without_a_recording_are_submitted(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    with RecordingClient(FakeClient(no_call), store).cassette(
        "label u0/big"
    ) as cassette:
        for request in _requests("u0/big")[:2]:
            cassette.keep(request, answered("kept"))
    transport = FakeBatchTransport()
    path = _path(
        tmp_path,
        transport,
        [
            PathSubject(
                "big",
                "maker",
                (_unit("u0"), _unit("u1"), _unit("u2", owed=False)),
            )
        ],
    )

    path.settle()

    ids = (
        "u0/big/c",
        "u0/big/d",
        "u0/big/e",
        "u1/big/a",
        "u1/big/b",
        "u1/big/c",
        "u1/big/d",
        "u1/big/e",
    )
    assert transport.batches == {
        "batch-1": (
            ("u0/big/c", _request("u0/big three")),
            ("u0/big/d", _request("u0/big same")),
            ("u0/big/e", _request("u0/big same")),
            *(zip(_ids("u1/big"), _requests("u1/big"), strict=True)),
        )
    }
    pending = PendingBatch("big", "batch-1", ids)
    assert read_pending_batch(tmp_path / "run", "big") == pending
    assert path.outcome == BatchOutcome((SeenBatch(pending, True, Waiting()),))


def test_a_subject_with_nothing_missing_submits_nothing(
    tmp_path: Path,
) -> None:
    _kept_store(tmp_path / "store", ["u0/big", "u1/big"])
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport)

    path.settle()

    assert transport.batches == {}
    assert path.outcome == BatchOutcome()
    assert path.blocked() == frozenset()
    assert files(tmp_path / "run") == {}


def test_with_a_batch_pending_nothing_more_is_submitted(tmp_path: Path) -> None:
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    pending = read_pending_batch(tmp_path / "run", "big")
    assert pending is not None
    path = _path(tmp_path, transport)

    path.settle()

    assert list(transport.batches) == ["batch-1"]
    assert path.outcome == BatchOutcome((SeenBatch(pending, False, Waiting()),))


def test_a_refused_pending_file_submits_nothing(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write_pending(run, PendingBatch("small", "batch-0", ()))
    Path(pending_name(run, "small")).write_text("{")
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport, [_subject("big"), _subject("small")])

    with pytest.raises(RunFileError):
        path.settle()

    assert transport.batches == {}


def test_a_finished_batch_collected_keeps_its_billed_cost_in_its_place(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    _finish(transport, "batch-1")

    _path(tmp_path, transport).settle()

    assert read_ended_batches(run, "big") == (
        EndedBatch(
            "big", "batch-1", FIRST.custom_ids, BatchStatus.FINISHED, BILLED
        ),
    )
    assert sorted(files(run / "batches")) == ["ended/big/batch-1.json"]


def test_a_batch_that_reports_no_cost_keeps_none(tmp_path: Path) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    _finish(transport, "batch-1", billed=None)

    _path(tmp_path, transport).settle()

    [ended] = read_ended_batches(run, "big")
    assert ended.billed is None


def test_the_billed_cost_kept_is_the_one_read_when_the_wait_saw_it_end(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport)
    path.settle()
    path.wait(lambda pending: _finish(transport, pending.batch_id))
    # Read again, the batch would report another cost.
    _finish(transport, "batch-1", BilledCost(9.0, 1, 1, is_byok=False))

    path.settle()

    [ended] = read_ended_batches(run, "big")
    assert ended.billed == BILLED


def test_a_collect_stopped_before_its_pending_file_went_keeps_one_ended_file(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    _finish(transport, "batch-1")
    _path(tmp_path, transport).settle()
    kept = files(run / "batches")
    # As if the collect stopped after the ended file was written, before
    # the pending file went.
    write_pending(run, FIRST)

    _path(tmp_path, transport).settle()

    assert files(run / "batches") == kept


def test_a_collect_stopped_part_way_keeps_each_row_once_when_run_again(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    pending = read_pending_batch(run, "big")
    assert pending is not None
    _finish(transport, "batch-1")
    _path(tmp_path, transport).settle()
    # As if the collect stopped after keeping the rows, before the pending
    # file went.
    write_pending(run, pending)

    _path(tmp_path, transport).settle()

    # The rows came back reversed; each is kept once, in order, so the two
    # alike requests read their own rows at their attempt indices.
    assert files(tmp_path / "store") == _kept_store(
        tmp_path / "expected", ["u0/big", "u1/big"]
    )
    assert read_pending_batch(run, "big") is None


def test_a_row_the_pending_file_does_not_hold_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    rows = [
        BatchRow(custom_id, _row_response(custom_id))
        for custom_id, _ in transport.batches["batch-1"]
    ]
    stranger = BatchRow("u0/big/elsewhere", _row_response("u0/big/a"))
    transport.finish("batch-1", (*rows, stranger))
    path = _path(tmp_path, transport)

    with pytest.raises(PendingBatchError) as refused:
        path.settle()

    assert str(refused.value) == (
        f"{pending_name(tmp_path / 'run', 'big')}: batch batch-1 returned a"
        " row the file doesn't hold: u0/big/elsewhere"
    )
    # Nothing is kept from a batch whose rows can't all be placed.
    assert not (tmp_path / "store").exists()
    assert read_pending_batch(tmp_path / "run", "big") is not None


def test_a_pending_files_id_of_no_unit_is_refused_as_an_unknown_row(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    held = (("u0/big/a", _request("u0/big one")), ("u9/big/a", _request("x")))
    transport = FakeBatchTransport()
    batch_id = transport.submit(held)
    write_pending(run, PendingBatch("big", batch_id, ("u0/big/a", "u9/big/a")))
    _finish(transport, batch_id)
    path = _path(tmp_path, transport)

    with pytest.raises(PendingBatchError) as refused:
        path.settle()

    assert str(refused.value) == (
        f"{pending_name(run, 'big')}: batch batch-1 returned a row of no"
        " unit of the batch: u9/big/a"
    )
    assert not (tmp_path / "store").exists()
    assert read_pending_batch(run, "big") is not None


def _break_cassette(store: Path, label: str) -> Path:
    """Give the labelled cassette a first line that isn't whole JSON."""

    cassette = cassette_file(store, label)
    cassette.parent.mkdir(parents=True, exist_ok=True)
    # The last line, torn, is dropped as a crash's; the first is broken.
    cassette.write_text("{\n{\n")

    return cassette


def test_a_broken_cassette_owed_a_request_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    # The second unit's, so the first's requests are read and still not
    # submitted.
    cassette = _break_cassette(tmp_path / "store", "label u1/big")
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport)

    with pytest.raises(BatchRefusedError) as refused:
        path.settle()

    assert str(refused.value) == (
        f"cassette {cassette}: line 1 is not whole JSON"
    )
    assert transport.batches == {}


def test_a_finished_batch_into_a_broken_cassette_is_refused_left_pending(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    _finish(transport, "batch-1")
    cassette = _break_cassette(tmp_path / "store", "label u1/big")
    path = _path(tmp_path, transport)

    with pytest.raises(BatchRefusedError) as refused:
        path.settle()

    assert str(refused.value) == (
        f"cassette {cassette}: line 1 is not whole JSON"
    )
    # So a rerun collects the batch again once the cassette is mended.
    assert read_pending_batch(run, "big") == FIRST
    assert list(transport.batches) == ["batch-1"]


def test_wait_polls_until_the_batch_finishes_then_it_is_collected(
    tmp_path: Path,
) -> None:
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport)
    path.settle()
    polls: list[PendingBatch] = []

    def between_polls(pending: PendingBatch) -> None:
        """Keep the batch polled; finish it at the second look."""

        polls.append(pending)
        if len(polls) == 2:
            _finish(transport, pending.batch_id)

    path.wait(between_polls)
    path.settle()

    [seen] = path.outcome.seen
    assert polls == [FIRST, FIRST]
    assert seen == SeenBatch(FIRST, True, Collected())
    assert not path.outcome.pending
    assert path.blocked() == frozenset()
    assert files(tmp_path / "store") == _kept_store(
        tmp_path / "expected", ["u0/big", "u1/big"]
    )


def test_an_earlier_runs_batch_is_collected_whatever_this_run_owes(
    tmp_path: Path,
) -> None:
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    pending = read_pending_batch(tmp_path / "run", "big")
    assert pending is not None
    _finish(transport, "batch-1")
    # This run owes none of the batch's units, as if it chose other places.
    path = _path(tmp_path, transport, [_subject(owed=False)])

    path.settle()

    assert path.outcome == BatchOutcome(
        (SeenBatch(pending, False, Collected()),)
    )
    assert files(tmp_path / "store") == _kept_store(
        tmp_path / "expected", ["u0/big", "u1/big"]
    )


@pytest.mark.parametrize(
    "status", [BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED]
)
def test_an_ended_batch_is_dropped_and_the_next_path_submits_it_again(
    tmp_path: Path, status: BatchStatus
) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    _path(tmp_path, transport).settle()
    pending = read_pending_batch(run, "big")
    assert pending is not None
    transport.end("batch-1", status, BILLED)
    path = _path(tmp_path, transport)

    path.settle()
    path.settle()
    again = _path(tmp_path, transport)
    again.settle()

    assert path.outcome == BatchOutcome(
        (SeenBatch(pending, False, Ended(status)),)
    )
    # An unfinished batch may still be billed for the rows it finished.
    assert read_ended_batches(run, "big") == (
        EndedBatch("big", "batch-1", pending.custom_ids, status, BILLED),
    )
    assert path.outcome.pending
    assert again.outcome == BatchOutcome(
        (
            SeenBatch(
                PendingBatch("big", "batch-2", pending.custom_ids),
                True,
                Waiting(),
            ),
        )
    )
    assert list(transport.batches) == ["batch-1", "batch-2"]


def test_a_batch_that_ends_while_waited_on_is_not_submitted_again(
    tmp_path: Path,
) -> None:
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport)
    path.settle()

    path.wait(
        lambda pending: transport.end(pending.batch_id, BatchStatus.EXPIRED)
    )
    path.settle()

    [seen] = path.outcome.seen
    assert seen == SeenBatch(FIRST, True, Ended(BatchStatus.EXPIRED))
    assert list(transport.batches) == ["batch-1"]
    assert read_pending_batch(tmp_path / "run", "big") is None


def test_error_rows_keep_the_good_rows_and_the_outcome_names_each(
    tmp_path: Path,
) -> None:
    transport = FakeBatchTransport()
    path = _path(tmp_path, transport)
    path.settle()
    failed = {
        "u1/big/b": RowError(500, "upstream overloaded"),
        "u0/big/c": RowError(None, "bad"),
    }
    transport.finish(
        "batch-1",
        [
            BatchRow(custom_id, failed.get(custom_id, _row_response(custom_id)))
            for custom_id, _ in transport.batches["batch-1"]
        ],
    )

    path.settle()

    [seen] = path.outcome.seen
    rows_failed = RowsFailed(
        (
            ("unit u0 subject big condition c", "bad"),
            (
                "unit u1 subject big condition b",
                "status 500: upstream overloaded",
            ),
        )
    )
    assert seen == SeenBatch(FIRST, True, rows_failed)
    assert path.outcome.failed == (seen,)
    assert not path.outcome.pending
    # Held, so not submitted again in this path's life.
    assert path.blocked() == frozenset({"big"})
    assert list(transport.batches) == ["batch-1"]
    # Only the failed rows are missing: the next path submits just them.
    again = _path(tmp_path, transport)
    again.settle()
    assert [custom_id for custom_id, _ in transport.batches["batch-2"]] == [
        "u0/big/c",
        "u1/big/b",
    ]


def test_the_outcome_is_in_first_seen_order(tmp_path: Path) -> None:
    run = tmp_path / "run"
    transport = FakeBatchTransport()
    # Small's batch, from an earlier run, is found before big's is submitted.
    _path(tmp_path, transport, [_subject("small")]).settle()
    path = _path(tmp_path, transport, [_subject("big"), _subject("small")])

    path.settle()
    small = read_pending_batch(run, "small")
    big = read_pending_batch(run, "big")
    assert small is not None and big is not None
    assert path.outcome == BatchOutcome(
        (SeenBatch(small, False, Waiting()), SeenBatch(big, True, Waiting()))
    )
    assert path.outcome.pending
    assert path.outcome.failed == ()

    transport.finish(
        "batch-1",
        [BatchRow("u0/small/a", RowError(None, "bad"))]
        + [
            BatchRow(custom_id, _row_response(custom_id))
            for custom_id, _ in transport.batches["batch-1"][1:]
        ],
    )
    _finish(transport, "batch-2")
    path.settle()

    failed = SeenBatch(
        small,
        False,
        RowsFailed((("unit u0 subject small condition a", "bad"),)),
    )
    assert path.outcome == BatchOutcome(
        (failed, SeenBatch(big, True, Collected()))
    )
    assert not path.outcome.pending
    assert path.outcome.failed == (failed,)


def test_blocked_holds_the_waiting_and_the_held_subjects(
    tmp_path: Path,
) -> None:
    transport = FakeBatchTransport()
    subjects = [_subject("waits"), _subject("ends"), _subject("done")]
    _path(tmp_path, transport, subjects).settle()
    transport.end("batch-2", BatchStatus.EXPIRED)
    _finish(transport, "batch-3")
    path = _path(tmp_path, transport, subjects)

    path.settle()

    assert path.blocked() == frozenset({"waits", "ends"})
