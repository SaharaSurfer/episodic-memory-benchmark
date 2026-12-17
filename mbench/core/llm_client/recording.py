import hashlib
import json
import os
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mbench.core.llm_client.client import (
    Blocked,
    LlmBlockedError,
    LlmClient,
    LlmClientError,
    LlmRequest,
    LlmResponse,
    Usage,
)

# Where a recording is found in its cassette: its key and attempt index.
type _Slot = tuple[str, int]

# What a recording holds: the call's response, or the provider's block.
type _Outcome = LlmResponse | Blocked


class MissingRecordingError(Exception):
    """A request in strict replay that its cassette holds no recording of."""


class StrictReplayKeepError(Exception):
    """A response kept in strict replay, which writes nothing to the store."""


class CassetteOpenError(Exception):
    """A cassette opened while it is already open."""


class BrokenCassetteError(Exception):
    """A cassette's file with a line before its last that isn't whole JSON."""


class RecordingStoreError(Exception):
    """A recording store that exists and is not a directory."""


def cassette_file(store: Path, label: str) -> Path:
    """The file in the store that holds the cassette the label names."""

    return store / f"{_sha256(label)}.jsonl"


def recorded_usage(store: Path, label: str) -> tuple[Usage, ...] | None:
    """Each recording's usage on the labelled cassette; None if it's absent."""

    # Read as strict replay reads, so a torn last line is left as it is: a
    # report writes nothing, even to a store's cassette that a run has open.
    path = cassette_file(store, label)
    if not path.exists():
        return None

    recorded = _read_cassette(path, cut_torn=False)

    # A block is never billed, so it used nothing to report.
    return tuple(
        outcome.usage
        for outcome in recorded.values()
        if isinstance(outcome, LlmResponse)
    )


class RecordingClient:
    """A client that answers from a store of recordings, calling on a miss."""

    def __init__(self, inner: LlmClient | None, store: Path) -> None:
        """Call the inner client on a miss, or raise if none; keep the store."""

        # Refused before any cassette opens; a store not yet made is made by
        # the first recording, so strict replay never makes it.
        if store.exists() and not store.is_dir():
            raise RecordingStoreError(f"{store}: is not a directory")

        # None is strict replay: a release is rebuilt from the store alone, so
        # no real client, and no key, need exist.
        self._inner = inner
        self._store = store
        # Shared by every thread of a pass, so a file never has two writers.
        self._open_labels: set[str] = set()
        self._open_lock = threading.Lock()

    @property
    def strict(self) -> bool:
        """Whether this is strict replay: no inner client, so never a call."""

        return self._inner is None

    @contextmanager
    def cassette(
        self, label: str, *, keeps_blocks: bool = False
    ) -> Iterator["Cassette"]:
        """A client bound to the cassette the label names, while open."""

        # Only an evaluation run keeps a block, as its reading's outcome; a
        # render stops at one as at any error, so a rerun sends it again.
        path = cassette_file(self._store, label)
        with self._open_lock:
            if label in self._open_labels:
                raise CassetteOpenError(
                    f"cassette {label!r} ({path.name}) is already open"
                )
            self._open_labels.add(label)

        try:
            # Strict replay appends nothing, so it leaves a torn line be.
            recorded = _read_cassette(path, cut_torn=not self.strict)

            yield Cassette(self._inner, label, path, recorded, keeps_blocks)
        finally:
            with self._open_lock:
                self._open_labels.remove(label)


class Cassette:
    """One open cassette: a client recording what it calls or is given."""

    # Given responses come from a batch, so its answers replay as calls.

    def __init__(
        self,
        inner: LlmClient | None,
        label: str,
        path: Path,
        recorded: dict[_Slot, _Outcome],
        keeps_blocks: bool,
    ) -> None:
        """Answer from the recordings read; append any new one to the file."""

        self._inner = inner
        self._label = label
        self._path = path
        self._recorded = recorded
        self._keeps_blocks = keeps_blocks
        # Requests answered on this opening, by key: the next one's attempt
        # index.
        self._answered: Counter[str] = Counter()

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The recorded response, or the inner client's, recorded first."""

        key = _recording_key(self._label, request)
        # Counted here, never passed in, so a regenerated request reads its
        # own recording without its caller numbering attempts.
        attempt = self._answered[key]
        outcome = self._recorded.get((key, attempt))
        if outcome is None:
            outcome = self._call(key, attempt, request)
        # Only once answered, so a failed call leaves no hole in the indices;
        # a block is an answer, final for its attempt.
        self._answered[key] += 1

        if isinstance(outcome, Blocked):
            raise LlmBlockedError(outcome, self._label)

        return outcome

    def missing(self, requests: Iterable[LlmRequest]) -> tuple[int, ...]:
        """The positions of the requests, made in order, with no recording."""

        # Counted from where this opening's answers stand, on a copy, so
        # asking consumes no attempt index.
        attempts = Counter(self._answered)
        positions: list[int] = []
        for position, request in enumerate(requests):
            key = _recording_key(self._label, request)
            if (key, attempts[key]) not in self._recorded:
                positions.append(position)
            attempts[key] += 1

        return tuple(positions)

    def keep(self, request: LlmRequest, response: LlmResponse) -> None:
        """Record a response obtained elsewhere as its request's next one."""

        # Strict replay leaves a torn last line uncut, so it can't append.
        if self._inner is None:
            raise StrictReplayKeepError(
                f"strict replay: cassette {self._label!r} ({self._path.name})"
                " keeps no response"
            )

        # The first attempt from this opening's answers not yet recorded, so
        # the next complete of the request reads what is kept, and keeps of
        # one request take successive indices.
        key = _recording_key(self._label, request)
        attempt = self._answered[key]
        while (key, attempt) in self._recorded:
            attempt += 1
        self._append(key, attempt, request, response)

    def _call(self, key: str, attempt: int, request: LlmRequest) -> _Outcome:
        """The inner client's outcome, appended first; with none, an error."""

        if self._inner is None:
            raise MissingRecordingError(
                f"strict replay: cassette {self._label!r} ({self._path.name})"
                f" holds no recording of this request at attempt {attempt}"
            )

        # A failed call records nothing: the error leaves before the write.
        # A kept block is the call's outcome, so a rerun never sends it.
        outcome: _Outcome
        try:
            outcome = self._inner.complete(request)
        except LlmClientError as error:
            if not (self._keeps_blocks and isinstance(error, LlmBlockedError)):
                raise error.on_cassette(self._label) from error
            outcome = error.blocked
        self._append(key, attempt, request, outcome)

        return outcome

    def _append(
        self, key: str, attempt: int, request: LlmRequest, outcome: _Outcome
    ) -> None:
        """Write the recording to the cassette's file, then hold it as read."""

        line = {
            "key": key,
            "attempt": attempt,
            "request": _request_form(request),
            **_outcome_form(outcome),
        }
        # Made on the first recording, so strict replay writes nothing, even a
        # directory. Appending only, so nothing in the store is overwritten.
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Closed, so on disk, before the response is returned: a run that
        # stops after it has lost no paid call.
        with self._path.open("a", encoding="utf-8") as file:
            file.write(_dumps(line) + "\n")
        self._recorded[key, attempt] = outcome


def _recording_key(label: str, request: LlmRequest) -> str:
    """The SHA-256 of the canonical JSON of the cassette's label and request."""

    form = {"label": label, "request": _request_form(request)}

    return _sha256(_dumps(form, sort_keys=True))


def _read_cassette(path: Path, *, cut_torn: bool) -> dict[_Slot, _Outcome]:
    """The outcomes a cassette's whole lines hold, by key and attempt index."""

    if not path.exists():
        return {}

    data = path.read_bytes()
    # Split on the newline alone: the text written may hold other line breaks.
    *ended, unterminated = data.split(b"\n")
    # A crash mid-write tears only the last line, which is dropped, so the
    # crash costs that one call. Every line is written with its newline, so
    # one without it is torn, and so is a last one that isn't JSON.
    torn_length = len(unterminated)
    if not unterminated and ended and _parse_line(ended[-1]) is None:
        torn_length = len(ended.pop()) + 1

    recorded: dict[_Slot, _Outcome] = {}
    for number, line in enumerate(ended, start=1):
        recording = _parse_line(line)
        if recording is None:
            raise BrokenCassetteError(
                f"cassette {path}: line {number} is not whole JSON"
            )
        slot = (recording["key"], recording["attempt"])
        recorded[slot] = _read_outcome(recording)

    # Cut before anything is appended, so no line follows a torn one.
    if torn_length and cut_torn:
        os.truncate(path, len(data) - torn_length)

    return recorded


def _parse_line(line: bytes) -> dict[str, Any] | None:
    """The recording a cassette's line holds, or None if it isn't JSON."""

    try:
        recording: dict[str, Any] = json.loads(line.decode("utf-8"))
    # A cut can fall inside a character as well as inside the JSON.
    except ValueError:
        return None

    return recording


def _request_form(request: LlmRequest) -> dict[str, Any]:
    """The request as written to a cassette and hashed into its key."""

    schema = request.response_schema

    return {
        "model": request.model,
        "provider": request.provider,
        "messages": [
            {"role": message.role.value, "content": message.content}
            for message in request.messages
        ],
        "sampling": dict(request.sampling),
        "response_schema": (
            None
            if schema is None
            else {"name": schema.name, "schema": schema.schema}
        ),
    }


def _outcome_form(outcome: _Outcome) -> dict[str, Any]:
    """The outcome as written to a recording, under the key naming its kind."""

    if isinstance(outcome, Blocked):
        return {"blocked": {"status": outcome.status, "body": outcome.body}}

    return {"response": _response_form(outcome)}


def _read_outcome(recording: Mapping[str, Any]) -> _Outcome:
    """The outcome a recording holds: its block, else its response."""

    # A recording written before blocks were kept holds a response alone.
    if "blocked" in recording:
        blocked = recording["blocked"]
        return Blocked(status=blocked["status"], body=blocked["body"])

    return _read_response(recording["response"])


def _response_form(response: LlmResponse) -> dict[str, Any]:
    """The response as written to a cassette."""

    usage = response.usage
    usage_form: dict[str, Any] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost": usage.cost,
    }
    # Written only when reported, so a response reporting neither is written
    # as before they were kept, and a recorded render replays to the same
    # bytes.
    if usage.reasoning_tokens is not None:
        usage_form["reasoning_tokens"] = usage.reasoning_tokens
    if usage.cached_input_tokens is not None:
        usage_form["cached_input_tokens"] = usage.cached_input_tokens

    return {
        "text": response.text,
        "model": response.model,
        "provider": response.provider,
        "usage": usage_form,
    }


def _read_response(form: Mapping[str, Any]) -> LlmResponse:
    """The response a cassette's form of one holds."""

    usage = form["usage"]

    return LlmResponse(
        text=form["text"],
        model=form["model"],
        provider=form["provider"],
        usage=Usage(
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cost=usage["cost"],
            # A recording written before they were kept holds neither.
            reasoning_tokens=usage.get("reasoning_tokens"),
            cached_input_tokens=usage.get("cached_input_tokens"),
        ),
    )


def _dumps(form: Mapping[str, Any], *, sort_keys: bool = False) -> str:
    """The form as strict, compact JSON, its text left unescaped."""

    return json.dumps(
        form,
        sort_keys=sort_keys,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_plain_mapping,
    )


def _plain_mapping(value: object) -> dict[str, Any]:
    """A read-only map as a dict, the only map JSON can write."""

    # A response schema is held read-only, maps nested in it too.
    if isinstance(value, Mapping):
        return dict(value)

    raise TypeError(f"not JSON: {value!r}")


def _sha256(text: str) -> str:
    """The SHA-256 of the text's UTF-8, in hex."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
