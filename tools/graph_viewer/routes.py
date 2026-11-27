import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from mbench.scenario.key import ScenarioKey
from mbench.startup import Benchmark
from tools.graph_viewer.scenario import scenario_export

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
HTML = "text/html; charset=utf-8"
SCRIPT = "text/javascript; charset=utf-8"
JSON = "application/json"
TEXT = "text/plain; charset=utf-8"

# The library files under vendor/, in the order the page loads them.
VENDORED = (
    "cytoscape.min.js",
    "layout-base.js",
    "cose-base.js",
    "cytoscape-fcose.js",
)

# Every file the server hands out, by the path it answers. Only these: a
# request never names a file on disk itself.
FILES = {
    "/": (HERE / "index.html", HTML),
    "/picture.js": (HERE / "picture.js", SCRIPT),
    "/layout.js": (HERE / "layout.js", SCRIPT),
    **{f"/vendor/{name}": (VENDOR / name, SCRIPT) for name in VENDORED},
}

EXPORT = "/export"
DEFAULT_SEED = 0
# ASCII digits only: `int` would also take a sign, spaces and underscores.
WHOLE_NUMBER = re.compile(r"[0-9]+")
# The exports kept, so one asked for again is not generated again. The
# largest level's is about 170 kB, so all of them stay within a few MB.
EXPORTS_KEPT = 32


@dataclass(frozen=True)
class Response:
    """What the server answers a request with."""

    status: HTTPStatus
    content_type: str
    body: bytes


class ExportCache:
    """The latest export bodies asked for, by scenario key."""

    def __init__(self, capacity: int) -> None:
        """Start with none kept, to hold at most `capacity`."""

        self._capacity = capacity
        self._bodies: OrderedDict[ScenarioKey, bytes] = OrderedDict()
        # The server answers each request on a thread of its own.
        self._lock = Lock()

    def get(self, key: ScenarioKey) -> bytes | None:
        """The key's body if kept, now the last one to be dropped."""

        with self._lock:
            body = self._bodies.get(key)
            if body is not None:
                self._bodies.move_to_end(key)

            return body

    def put(self, key: ScenarioKey, body: bytes) -> None:
        """Keep the key's body, dropping the one asked for longest ago."""

        with self._lock:
            self._bodies[key] = body
            self._bodies.move_to_end(key)
            while len(self._bodies) > self._capacity:
                self._bodies.popitem(last=False)


@dataclass(frozen=True)
class Viewer:
    """The viewer's routes, over the benchmark loaded at start."""

    benchmark: Benchmark
    # A scenario is its key's alone under one benchmark, so a kept export
    # never goes stale.
    _exports: ExportCache = field(
        default_factory=lambda: ExportCache(EXPORTS_KEPT),
        init=False,
        repr=False,
        compare=False,
    )

    def respond(self, target: str) -> Response:
        """The answer to a request for the target: a path and its query."""

        parts = urlsplit(target)
        path = parts.path

        if path == EXPORT:
            return self._export(parse_qs(parts.query, keep_blank_values=True))

        if path in FILES:
            file, content_type = FILES[path]
            return Response(HTTPStatus.OK, content_type, file.read_bytes())

        return _text(HTTPStatus.NOT_FOUND, f"not found: {path}")

    def _export(self, query: dict[str, list[str]]) -> Response:
        """The viewer export of the scenario the query names."""

        levels = self.benchmark.config.grid.num_sessions

        seed_text = _first_value(query, "seed", str(DEFAULT_SEED))
        if not WHOLE_NUMBER.fullmatch(seed_text):
            return _text(
                HTTPStatus.BAD_REQUEST,
                f"seed needs a whole number of 0 or more: {seed_text!r}",
            )

        level_text = _first_value(query, "num_sessions", str(min(levels)))
        # Not a number reads as no level, so both mistakes get the one message.
        level = int(level_text) if WHOLE_NUMBER.fullmatch(level_text) else 0
        if level not in levels:
            listed = ", ".join(str(n) for n in levels)
            return _text(
                HTTPStatus.BAD_REQUEST,
                f"num_sessions needs one of the levels {listed}:"
                f" {level_text!r}",
            )

        key = ScenarioKey(int(seed_text), level)
        body = self._exports.get(key)
        if body is None:
            # Outside the lock, so one slow scenario holds up no other; two
            # requests for the same new key each generate it, to equal bodies.
            export = scenario_export(self.benchmark, key).export
            body = json.dumps(export).encode()
            self._exports.put(key, body)

        return Response(HTTPStatus.OK, JSON, body)


def _first_value(query: dict[str, list[str]], name: str, default: str) -> str:
    """The query's value for the name, its first if given twice."""

    return query.get(name, [default])[0]


def _text(status: HTTPStatus, message: str) -> Response:
    """A response of one line of plain text."""

    return Response(status, TEXT, f"{message}\n".encode())
