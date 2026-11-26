import json
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlsplit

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
    "/layout.js": (HERE / "layout.js", SCRIPT),
    **{f"/vendor/{name}": (VENDOR / name, SCRIPT) for name in VENDORED},
}

EXPORT = "/export"
DEFAULT_SEED = 0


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

        path = urlsplit(target).path

        if path == EXPORT:
            return self._export()

        if path in FILES:
            file, content_type = FILES[path]
            return Response(HTTPStatus.OK, content_type, file.read_bytes())

        return Response(
            HTTPStatus.NOT_FOUND, TEXT, f"not found: {path}\n".encode()
        )

    def _export(self) -> Response:
        """The viewer export of the default scenario, generated now."""

        levels = self.config.grid.num_sessions
        key = ScenarioKey(DEFAULT_SEED, min(levels))
        log, _, _ = generate(key, self.pack, self.config.tiers, Uniform())
        facts = ScenarioFacts(
            pack=self.config.pack,
            seed=key.seed,
            num_sessions=key.num_sessions,
            levels=levels,
        )

        body = json.dumps(viewer_export(log, self.pack, facts))
        return Response(HTTPStatus.OK, JSON, body.encode())
