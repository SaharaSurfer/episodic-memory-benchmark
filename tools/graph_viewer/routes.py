import json
import re
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from mbench.config import BenchmarkConfig
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tools.graph_viewer.export import ScenarioFacts, viewer_export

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


@dataclass(frozen=True)
class Response:
    """What the server answers a request with."""

    status: HTTPStatus
    content_type: str
    body: bytes


@dataclass(frozen=True)
class Viewer:
    """The viewer's routes, over the config and pack loaded at start."""

    config: BenchmarkConfig
    pack: LoadedPack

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
        """The viewer export of the scenario the query names, generated now."""

        levels = self.config.grid.num_sessions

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
        log, _, _ = generate(key, self.pack, self.config.tiers, Uniform())
        facts = ScenarioFacts(
            pack=self.config.pack,
            seed=key.seed,
            num_sessions=key.num_sessions,
            levels=levels,
        )

        body = json.dumps(viewer_export(log, self.pack, facts))
        return Response(HTTPStatus.OK, JSON, body.encode())


def _first_value(query: dict[str, list[str]], name: str, default: str) -> str:
    """The query's value for the name, its first if given twice."""

    return query.get(name, [default])[0]


def _text(status: HTTPStatus, message: str) -> Response:
    """A response of one line of plain text."""

    return Response(status, TEXT, f"{message}\n".encode())
