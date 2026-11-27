import json
import re
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote

import pytest

from mbench.config import load_config
from mbench.packs.loader import load
from mbench.packs.lookup import find_pack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tools.graph_viewer.__main__ import COMMITTED_CONFIG
from tools.graph_viewer.export import ScenarioFacts, viewer_export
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


def test_the_page_loads_the_library_then_the_picture_then_the_layout() -> None:
    assert PAGE_SCRIPTS == [
        *(f"/vendor/{name}" for name in VENDORED),
        "/picture.js",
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


def test_a_named_seed_and_level_give_that_scenarios_export(
    viewer: Viewer,
) -> None:
    config = viewer.config
    key = ScenarioKey(seed=7, num_sessions=sorted(config.grid.num_sessions)[1])
    log, _, _ = generate(key, viewer.pack, config.tiers, Uniform())
    facts = ScenarioFacts(
        pack=config.pack,
        seed=key.seed,
        num_sessions=key.num_sessions,
        levels=config.grid.num_sessions,
    )

    response = viewer.respond(
        f"/export?seed={key.seed}&num_sessions={key.num_sessions}"
    )

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    exported = json.loads(response.body)
    assert exported["meta"]["seed"] == key.seed
    assert exported["meta"]["num_sessions"] == key.num_sessions
    assert exported == json.loads(
        json.dumps(viewer_export(log, viewer.pack, facts))
    )


def test_a_seed_alone_is_at_the_smallest_level(viewer: Viewer) -> None:
    exported = json.loads(viewer.respond("/export?seed=4").body)

    assert exported["meta"]["seed"] == 4
    assert exported["meta"]["num_sessions"] == min(
        viewer.config.grid.num_sessions
    )


def test_leading_zeros_name_the_same_seed_and_level(viewer: Viewer) -> None:
    exported = json.loads(
        viewer.respond("/export?seed=007&num_sessions=08").body
    )

    assert exported["meta"]["seed"] == 7
    assert exported["meta"]["num_sessions"] == 8


def test_the_same_seed_and_level_give_equal_exports(viewer: Viewer) -> None:
    target = "/export?seed=11&num_sessions=8"

    first, second = viewer.respond(target), viewer.respond(target)

    assert first.status == HTTPStatus.OK
    assert first.body == second.body


@pytest.mark.parametrize("seed", ["-1", "two", "1.5", "", " 3", "+3", "1_000"])
def test_a_seed_not_a_whole_number_of_0_or_more_is_refused(
    viewer: Viewer, seed: str
) -> None:
    response = viewer.respond(f"/export?seed={quote(seed)}")

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.content_type == "text/plain; charset=utf-8"
    assert response.body.decode() == (
        f"seed needs a whole number of 0 or more: {seed!r}\n"
    )


@pytest.mark.parametrize("num_sessions", ["7", "eight", ""])
def test_a_num_sessions_outside_the_levels_is_refused_listing_them(
    viewer: Viewer, num_sessions: str
) -> None:
    levels = ", ".join(map(str, viewer.config.grid.num_sessions))

    response = viewer.respond(f"/export?num_sessions={quote(num_sessions)}")

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.content_type == "text/plain; charset=utf-8"
    assert response.body.decode() == (
        f"num_sessions needs one of the levels {levels}: {num_sessions!r}\n"
    )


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
