import json
import re
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from mbench.challenge.spec import ChallengeSpec
from mbench.config import Cell
from mbench.scenario.key import ScenarioKey
from mbench.startup import Benchmark
from mbench.task import TaskParameters, seeded_task
from mbench.task_builder import UnfilledTask
from tools.graph_viewer.challenge import task_export, unfilled_text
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
CHALLENGE = "/challenge"
GRID = "/grid"
DEFAULT_SEED = 0
# ASCII digits only: `int` would also take a sign, spaces and underscores.
WHOLE_NUMBER = re.compile(r"[0-9]+")
# The exports kept, so one asked for again is not generated again. The
# largest level's is about 170 kB, so all of them stay within a few MB.
EXPORTS_KEPT = 32


class Refused(Exception):
    """A request the server turns down; its text says why, for the page."""


@dataclass(frozen=True)
class Response:
    """What the server answers a request with."""

    status: HTTPStatus
    content_type: str
    body: bytes


class ExportCache[K: Hashable]:
    """The latest export bodies asked for, by what they are the export of."""

    def __init__(self, capacity: int) -> None:
        """Start with none kept, to hold at most `capacity`."""

        self._capacity = capacity
        self._bodies: OrderedDict[K, bytes] = OrderedDict()
        # The server answers each request on a thread of its own.
        self._lock = Lock()

    def get(self, key: K) -> bytes | None:
        """The key's body if kept, now the last one to be dropped."""

        with self._lock:
            body = self._bodies.get(key)
            if body is not None:
                self._bodies.move_to_end(key)

            return body

    def put(self, key: K, body: bytes) -> None:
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
    # A scenario is its key's alone under one benchmark, and a task its
    # parameters', so a kept export never goes stale.
    _exports: ExportCache[ScenarioKey] = field(
        default_factory=lambda: ExportCache(EXPORTS_KEPT),
        init=False,
        repr=False,
        compare=False,
    )
    _tasks: ExportCache[TaskParameters] = field(
        default_factory=lambda: ExportCache(EXPORTS_KEPT),
        init=False,
        repr=False,
        compare=False,
    )

    def respond(self, target: str) -> Response:
        """The answer to a request for the target: a path and its query."""

        parts = urlsplit(target)
        path = parts.path

        query = parse_qs(parts.query, keep_blank_values=True)
        try:
            if path == EXPORT:
                return self._export(query)
            if path == CHALLENGE:
                return self._challenge(query)
        except Refused as refused:
            return _text(HTTPStatus.BAD_REQUEST, str(refused))
        if path == GRID:
            return self._grid()

        if path in FILES:
            file, content_type = FILES[path]
            return Response(HTTPStatus.OK, content_type, file.read_bytes())

        return _text(HTTPStatus.NOT_FOUND, f"not found: {path}")

    def _export(self, query: dict[str, list[str]]) -> Response:
        """The viewer export of the scenario the query names."""

        levels = self.benchmark.config.grid.num_sessions

        key = ScenarioKey(
            _seed(query, "seed"),
            _level(query, "num_sessions", levels, min(levels)),
        )
        body = self._exports.get(key)
        if body is None:
            # Outside the lock, so one slow scenario holds up no other; two
            # requests for the same new key each generate it, to equal bodies.
            export = scenario_export(self.benchmark, key).export
            body = json.dumps(export).encode()
            self._exports.put(key, body)

        return Response(HTTPStatus.OK, JSON, body)

    def _challenge(self, query: dict[str, list[str]]) -> Response:
        """The viewer export of the task the query's cell and seed decide."""

        grid = self.benchmark.config.grid

        task_seed = _seed(query, "task_seed")
        # An axis left out takes its first level, and num_sessions, as the
        # export does, its smallest.
        spec = ChallengeSpec(
            versions=_level(query, "versions", grid.versions, grid.versions[0]),
            mode=_level(query, "mode", grid.mode, grid.mode[0]),
            lures=_level(query, "lures", grid.lures, grid.lures[0]),
            status=_level(query, "status", grid.status, grid.status[0]),
            hops=_level(query, "hops", grid.hops, grid.hops[0]),
        )
        num_sessions = _level(
            query, "num_sessions", grid.num_sessions, min(grid.num_sessions)
        )
        parameters = seeded_task(Cell(num_sessions, spec), task_seed)

        body = self._tasks.get(parameters)
        if body is None:
            export = task_export(self.benchmark, parameters)
            if isinstance(export, UnfilledTask):
                # Not kept: the config may not change under the server, but
                # an unfilled task is rare and its message is cheap to redo.
                return _text(
                    HTTPStatus.UNPROCESSABLE_ENTITY, unfilled_text(export)
                )
            body = json.dumps(export).encode()
            self._tasks.put(parameters, body)

        return Response(HTTPStatus.OK, JSON, body)

    def _grid(self) -> Response:
        """Every axis's levels from the config, so a page can offer them."""

        grid = self.benchmark.config.grid
        levels = {
            "num_sessions": grid.num_sessions,
            "versions": grid.versions,
            "mode": grid.mode,
            "lures": grid.lures,
            "status": grid.status,
            "hops": grid.hops,
        }

        return Response(HTTPStatus.OK, JSON, json.dumps(levels).encode())


def _seed(query: dict[str, list[str]], name: str) -> int:
    """The query's seed of that name, 0 if left out; refused if not one."""

    text = _first_value(query, name, str(DEFAULT_SEED))
    if not WHOLE_NUMBER.fullmatch(text):
        raise Refused(f"{name} needs a whole number of 0 or more: {text!r}")

    return int(text)


def _level[L: int | str](
    query: dict[str, list[str]], axis: str, levels: tuple[L, ...], default: L
) -> L:
    """The query's level of the axis, refused if the config doesn't hold it."""

    text = _first_value(query, axis, str(default))
    # A number is read by its value, so "08" names the level 8; a mode or a
    # status by its name, as the config spells it.
    said = str(int(text)) if WHOLE_NUMBER.fullmatch(text) else text
    held = {str(level): level for level in levels}
    if said not in held:
        listed = ", ".join(str(level) for level in levels)
        raise Refused(f"{axis} needs one of the levels {listed}: {text!r}")

    return held[said]


def _first_value(query: dict[str, list[str]], name: str, default: str) -> str:
    """The query's value for the name, its first if given twice."""

    return query.get(name, [default])[0]


def _text(status: HTTPStatus, message: str) -> Response:
    """A response of one line of plain text."""

    return Response(status, TEXT, f"{message}\n".encode())
