import json
import re
from http import HTTPStatus
from pathlib import Path

import pytest

from mbench.config import load_config
from mbench.packs.loader import load
from mbench.packs.lookup import find_pack
from tools.graph_viewer.__main__ import COMMITTED_CONFIG
from tools.graph_viewer.routes import VENDORED, Viewer

VIEWER_DIR = Path(__file__).resolve().parents[3] / "tools" / "graph_viewer"
PAGE = (VIEWER_DIR / "index.html").read_text()
# The scripts the page loads from the server, in the order it loads them.
PAGE_SCRIPTS = re.findall(r'<script src="([^"]+)">', PAGE)


@pytest.fixture(scope="module")
def viewer() -> Viewer:
    """The viewer over the committed config and its pack."""

    config = load_config(COMMITTED_CONFIG)

    return Viewer(config, load(find_pack(config.pack)))


def test_the_root_gives_the_page(viewer: Viewer) -> None:
    response = viewer.respond("/")

    assert response.status == HTTPStatus.OK
    assert response.content_type == "text/html; charset=utf-8"
    assert response.body == PAGE.encode()


def test_the_page_loads_the_library_then_the_layout_script() -> None:
    assert PAGE_SCRIPTS == [
        *(f"/vendor/{name}" for name in VENDORED),
        "/layout.js",
    ]


@pytest.mark.parametrize("script", PAGE_SCRIPTS)
def test_every_script_of_the_page_is_served(
    viewer: Viewer, script: str
) -> None:
    response = viewer.respond(script)

    assert response.status == HTTPStatus.OK
    assert response.content_type == "text/javascript; charset=utf-8"
    assert response.body == (VIEWER_DIR / script.lstrip("/")).read_bytes()


def test_the_export_route_gives_seed_0_at_the_smallest_level(
    viewer: Viewer,
) -> None:
    response = viewer.respond("/export")

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    exported = json.loads(response.body)
    assert exported["schema"] == "graph-viewer-export/1"
    assert exported["meta"]["seed"] == 0
    assert exported["meta"]["num_sessions"] == min(
        viewer.config.grid.num_sessions
    )
    assert exported["entities"]


@pytest.mark.parametrize(
    "target",
    [
        "/nothing",
        "/index.html",
        "/routes.py",
        "/vendor/",
        "/vendor/other.js",
        "/../benchmark.toml",
        "/vendor/../../../benchmark.toml",
        "/vendor/..%2f..%2f..%2fbenchmark.toml",
    ],
    ids=[
        "unknown",
        "page_by_file_name",
        "a_file_of_the_viewer",
        "vendor_directory",
        "unknown_library_file",
        "parent_directory",
        "through_vendor",
        "escaped_slashes",
    ],
)
def test_any_other_path_is_not_found(viewer: Viewer, target: str) -> None:
    response = viewer.respond(target)

    assert response.status == HTTPStatus.NOT_FOUND
    assert response.content_type == "text/plain; charset=utf-8"
