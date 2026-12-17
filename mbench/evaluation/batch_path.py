from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from mbench.core.llm_client.batch_transport import (
    BatchItem,
    BatchRow,
    BatchState,
    BatchStatus,
    BatchTransport,
    RowError,
)
from mbench.core.llm_client.client import LlmRequest, LlmResponse
from mbench.core.llm_client.recording import (
    BrokenCassetteError,
    RecordingClient,
)
from mbench.evaluation.run_directory import (
    EndedBatch,
    PendingBatch,
    make_batches_directory,
    pending_name,
    read_pending_batch,
    remove_pending,
    write_ended,
    write_pending,
)
from mbench.pass_run import BatchRefusedError, refusing


class PendingBatchError(Exception):
    """A pending batch whose rows stop the run; says which and why."""


@dataclass(frozen=True)
class UnitItems:
    """One unit's requests as a batch holds them, each under its custom id."""

    # The cassette the unit answers on.
    label: str
    # One per request, in the order `requests` gives them.
    ids: tuple[str, ...]
    # What a failed row is named by, by custom id.
    names: Mapping[str, str]
    # Whether the run answers the unit and it has no answer file yet.
    owed: bool
    # Built only when asked for, so a batch's units cost nothing until then.
    requests: Callable[[], Sequence[LlmRequest]]


@dataclass(frozen=True)
class PathSubject:
    """A batch-path Subject: its name, its pin and its units in the batch."""

    name: str
    # What the transport reads the Subject's rows as served by.
    provider: str
    # Every one of the batch's tasks, not only those the run chose: a batch
    # from an earlier run may hold any of them.
    units: Sequence[UnitItems]


@dataclass(frozen=True)
class Waiting:
    """A batch still running when last looked at."""


@dataclass(frozen=True)
class Collected:
    """A batch whose rows were all kept into their cassettes."""


@dataclass(frozen=True)
class Ended:
    """A batch that ended with no rows, so none of its requests came back."""

    status: BatchStatus


@dataclass(frozen=True)
class RowsFailed:
    """A batch whose good rows were kept and some rows failed."""

    # Each failed row's name and error text, in the order the rows came.
    rows: tuple[tuple[str, str], ...]


type BatchEnd = Waiting | Collected | Ended | RowsFailed


@dataclass(frozen=True)
class SeenBatch:
    """One batch a run saw, and what became of it."""

    pending: PendingBatch
    # Whether this run submitted it, rather than finding it pending.
    submitted: bool
    end: BatchEnd


@dataclass(frozen=True)
class BatchOutcome:
    """What became of each batch a run saw, in the order it first saw them."""

    seen: tuple[SeenBatch, ...] = ()

    @property
    def pending(self) -> bool:
        """Whether a batch's units wait on a later run: running, or ended."""

        return any(isinstance(seen.end, Waiting | Ended) for seen in self.seen)

    @property
    def waiting(self) -> tuple[SeenBatch, ...]:
        """The batches still running when last looked at."""

        return tuple(
            seen for seen in self.seen if isinstance(seen.end, Waiting)
        )

    @property
    def failed(self) -> tuple[SeenBatch, ...]:
        """The batches some of whose rows failed."""

        return tuple(
            seen for seen in self.seen if isinstance(seen.end, RowsFailed)
        )


class BatchPath:
    """The batch-path Subjects' batches over one run, and what each awaits."""

    def __init__(
        self,
        run: Path,
        client: RecordingClient,
        transport: BatchTransport,
        subjects: Sequence[PathSubject],
    ) -> None:
        """Hold no batch yet; the Subjects in the config's order."""

        self._run = run
        self._client = client
        self._transport = transport
        self._subjects = subjects
        # Each batch seen, by Subject and id, in the order first seen.
        self._seen: dict[tuple[str, str], SeenBatch] = {}
        # Pending when last settled, in the config's Subject order.
        self._waiting: list[PendingBatch] = []
        # The Subjects whose batch ended or had rows fail: what they still
        # miss goes out on the next run, not again in this one, so a batch
        # failing every time can't be paid for in a loop.
        self._held: set[str] = set()
        # The state a wait read each batch end with, by id, so its billed
        # cost is the one kept and the batch isn't asked about again.
        self._ended: dict[str, BatchState] = {}

    @property
    def outcome(self) -> BatchOutcome:
        """What became of each batch seen so far."""

        return BatchOutcome(tuple(self._seen.values()))

    def blocked(self) -> frozenset[str]:
        """The Subjects whose owed units this run can't yet answer."""

        # A held Subject's are left too: some of its requests have no
        # recording, and a batch-path Subject is never called through the
        # client.
        return frozenset(
            self._held | {pending.subject for pending in self._waiting}
        )

    def settle(self) -> None:
        """Collect each finished batch, then submit what is still missing."""

        # Every Subject's file is read before any batch is asked about, so a
        # file refused stops the run before anything is kept or paid.
        found = [
            (subject, read_pending_batch(self._run, subject.name))
            for subject in self._subjects
        ]

        self._waiting = []
        for subject, pending in found:
            if pending is None:
                continue
            self._see(pending, submitted=False, end=Waiting())
            state = self._ended.pop(pending.batch_id, None)
            if state is None:
                state = self._transport.status(pending.batch_id)
            if state.status is BatchStatus.IN_PROGRESS:
                self._waiting.append(pending)
            else:
                self._collect(subject, pending, state)

        # Every Subject's requests are read before the first submit, so a
        # run refused for any of them has paid for no batch.
        blocked = self.blocked()
        to_submit = [
            (subject, items)
            for subject in self._subjects
            if subject.name not in blocked
            for items in [self._missing_items(subject)]
            # A Subject with every request recorded is answered from its
            # store, by the ordinary run.
            if items
        ]

        if to_submit:
            with refusing(self._run):
                make_batches_directory(self._run)

        for subject, items in to_submit:
            pending = self._submit(subject.name, items)
            self._see(pending, submitted=True, end=Waiting())
            self._waiting.append(pending)

        order = [subject.name for subject in self._subjects]
        self._waiting.sort(key=lambda pending: order.index(pending.subject))

    def wait(self, between_polls: Callable[[PendingBatch], None]) -> None:
        """Look at each waiting batch until it has ended, calling between."""

        for pending in self._waiting:
            state = self._transport.status(pending.batch_id)
            while state.status is BatchStatus.IN_PROGRESS:
                between_polls(pending)
                state = self._transport.status(pending.batch_id)
            self._ended[pending.batch_id] = state

    def _see(
        self, pending: PendingBatch, *, submitted: bool, end: BatchEnd
    ) -> None:
        """Note the batch's end; first seen, it takes its place in the order."""

        key = (pending.subject, pending.batch_id)
        seen = self._seen.get(key)
        self._seen[key] = (
            SeenBatch(pending, submitted, end)
            if seen is None
            else replace(seen, end=end)
        )

    def _missing_items(self, subject: PathSubject) -> list[BatchItem]:
        """The Subject's owed requests its cassettes hold no recording of."""

        items: list[BatchItem] = []
        for unit in subject.units:
            if not unit.owed:
                continue
            requests = unit.requests()
            with (
                _refusing_broken_cassette(),
                self._client.cassette(unit.label) as cassette,
            ):
                missing = cassette.missing(requests)
            items.extend((unit.ids[at], requests[at]) for at in missing)

        return items

    def _submit(self, subject: str, items: list[BatchItem]) -> PendingBatch:
        """Submit the items as one batch, its id saved before this returns."""

        batch_id = self._transport.submit(items)
        pending = PendingBatch(
            subject, batch_id, tuple(item[0] for item in items)
        )
        write_pending(self._run, pending)

        return pending

    def _collect(
        self, subject: PathSubject, pending: PendingBatch, state: BatchState
    ) -> None:
        """Keep the ended batch's rows into their cassettes; drop its file."""

        # With no rows, every request is as missing as before it went; yet
        # the batch may be billed for rows it finished.
        if state.status is not BatchStatus.FINISHED:
            self._end(pending, state)
            self._held.add(subject.name)
            self._see(pending, submitted=False, end=Ended(state.status))
            return

        rows = self._transport.rows(pending.batch_id, subject.provider)
        self._refuse_unknown(subject, pending, rows)
        responses = {
            row.custom_id: row.outcome
            for row in rows
            if isinstance(row.outcome, LlmResponse)
        }

        for unit in subject.units:
            if not responses.keys() & set(unit.ids):
                continue
            requests = unit.requests()
            # Before the pending file goes, so a rerun collects the batch
            # again once the cassette is mended.
            with (
                _refusing_broken_cassette(),
                self._client.cassette(unit.label) as cassette,
            ):
                # Only what is still missing, all five asked in order, so a
                # collect run again keeps each row once, at the attempt
                # index the run's calls read it at.
                for at in cassette.missing(requests):
                    response = responses.get(unit.ids[at])
                    if response is not None:
                        cassette.keep(requests[at], response)

        # A failed row kept nothing, so its request is missing again.
        self._end(pending, state)
        names = {
            custom_id: name
            for unit in subject.units
            for custom_id, name in unit.names.items()
        }
        failed = tuple(
            (names[row.custom_id], _row_error_text(row.outcome))
            for row in rows
            if isinstance(row.outcome, RowError)
        )
        if failed:
            self._held.add(subject.name)
            self._see(pending, submitted=False, end=RowsFailed(failed))
        else:
            self._see(pending, submitted=False, end=Collected())

    def _end(self, pending: PendingBatch, state: BatchState) -> None:
        """Keep the ended batch's billed cost, then drop its pending file."""

        # In this order, so a stop between the two leaves the batch pending:
        # a rerun collects it again and writes the same file again.
        write_ended(
            self._run,
            EndedBatch(
                pending.subject,
                pending.batch_id,
                pending.custom_ids,
                state.status,
                state.billed,
            ),
        )
        remove_pending(self._run, pending.subject)

    def _refuse_unknown(
        self,
        subject: PathSubject,
        pending: PendingBatch,
        rows: Sequence[BatchRow],
    ) -> None:
        """Refuse the batch if a row is of no request it holds or unit asks."""

        # Every row is placed before any is kept, so a batch with a row of
        # unknown place keeps nothing.
        held = set(pending.custom_ids)
        asked = {custom_id for unit in subject.units for custom_id in unit.ids}
        file = pending_name(self._run, subject.name)
        for row in rows:
            if row.custom_id not in held:
                raise PendingBatchError(
                    f"{file}: batch {pending.batch_id} returned a row the"
                    f" file doesn't hold: {row.custom_id}"
                )
            if row.custom_id not in asked:
                raise PendingBatchError(
                    f"{file}: batch {pending.batch_id} returned a row of no"
                    f" unit of the batch: {row.custom_id}"
                )


@contextmanager
def _refusing_broken_cassette() -> Iterator[None]:
    """Raise a broken cassette as a refusal, with the cassette's message."""

    # The path opens its cassettes outside any unit's job, so nothing else
    # would turn the error into a stop.
    try:
        yield
    except BrokenCassetteError as error:
        raise BatchRefusedError(str(error)) from error


def _row_error_text(error: RowError) -> str:
    """A failed row's error as a message gives it: status, then body."""

    if error.status is None:
        return error.body

    return f"status {error.status}: {error.body}"
