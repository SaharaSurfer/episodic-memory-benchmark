import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

from mbench.core.llm_client.client import (
    LlmClient,
    LlmRequest,
    LlmResponse,
    Usage,
)

# Where a recording is found in its cassette: its key and attempt index.
type _Slot = tuple[str, int]


class RecordingClient:
    """A client that answers from a store of recordings, calling on a miss."""

    def __init__(self, inner: LlmClient, store: Path) -> None:
        """Call the inner client on a miss; keep recordings in the store."""

        self._inner = inner
        self._store = store
        store.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def cassette(self, label: str) -> Iterator[LlmClient]:
        """A client bound to the cassette the label names, while open."""

        path = self._store / f"{_sha256(label)}.jsonl"
        recorded = _read_cassette(path)

        # Appending only, so nothing already in the store is overwritten.
        with path.open("a", encoding="utf-8") as file:
            yield _CassetteClient(self._inner, label, recorded, file)


class _CassetteClient:
    """A client answering from one open cassette and appending to it."""

    def __init__(
        self,
        inner: LlmClient,
        label: str,
        recorded: dict[_Slot, LlmResponse],
        file: IO[str],
    ) -> None:
        """Answer from the recordings read; append new ones to the file."""

        self._inner = inner
        self._label = label
        self._recorded = recorded
        self._file = file
        # Requests answered on this opening, by key: the next one's attempt
        # index.
        self._answered: Counter[str] = Counter()

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The recorded response, or the inner client's, recorded first."""

        key = _recording_key(self._label, request)
        # Counted here, never passed in, so a regenerated request reads its
        # own recording without its caller numbering attempts.
        attempt = self._answered[key]
        response = self._recorded.get((key, attempt))
        if response is None:
            response = self._call(key, attempt, request)
        # Only once answered, so a failed call leaves no hole in the indices.
        self._answered[key] += 1

        return response

    def _call(self, key: str, attempt: int, request: LlmRequest) -> LlmResponse:
        """The inner client's response, appended to the cassette first."""

        response = self._inner.complete(request)

        line = {
            "key": key,
            "attempt": attempt,
            "request": _request_form(request),
            "response": _response_form(response),
        }
        # On disk before the response is returned, so a run that stops after
        # it has lost no paid call.
        self._file.write(_dumps(line) + "\n")
        self._file.flush()
        self._recorded[key, attempt] = response

        return response


def _recording_key(label: str, request: LlmRequest) -> str:
    """The SHA-256 of the canonical JSON of the cassette's label and request."""

    form = {"label": label, "request": _request_form(request)}

    return _sha256(_dumps(form, sort_keys=True))


def _read_cassette(path: Path) -> dict[_Slot, LlmResponse]:
    """The responses a cassette's file holds, by key and attempt index."""

    if not path.exists():
        return {}

    recorded: dict[_Slot, LlmResponse] = {}
    for line in path.read_text("utf-8").splitlines():
        recording = json.loads(line)
        slot = (recording["key"], recording["attempt"])
        recorded[slot] = _read_response(recording["response"])

    return recorded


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


def _response_form(response: LlmResponse) -> dict[str, Any]:
    """The response as written to a cassette."""

    usage = response.usage

    return {
        "text": response.text,
        "model": response.model,
        "provider": response.provider,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost": usage.cost,
        },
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
