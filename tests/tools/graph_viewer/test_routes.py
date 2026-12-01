import json
import re
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote

import pytest

from mbench.scenario.key import ScenarioKey
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from tools.graph_viewer import routes
from tools.graph_viewer.export import SCHEMA
from tools.graph_viewer.routes import VENDORED, ExportCache, Viewer
from tools.graph_viewer.scenario import ScenarioExport, scenario_export

VIEWER_DIR = Path(__file__).resolve().parents[3] / "tools" / "graph_viewer"
PAGE = (VIEWER_DIR / "index.html").read_text()
# The scripts the page loads from the server, in the order it loads them.
PAGE_SCRIPTS = re.findall(r'<script src="([^"]+)">', PAGE)


@pytest.fixture(scope="module")
def viewer() -> Viewer:
    """The viewer over the committed config and its pack."""

    return Viewer(load_benchmark(COMMITTED_CONFIG))


def test_the_page_reads_the_schema_the_server_writes() -> None:
    picture = (VIEWER_DIR / "picture.js").read_text()

    (read,) = re.findall(r'const SCHEMA = "([^"]+)";', picture)
    assert read == SCHEMA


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
    levels = viewer.benchmark.config.grid.num_sessions

    response = viewer.respond("/export")

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    exported = json.loads(response.body)
    assert exported["schema"] == SCHEMA
    assert exported["meta"]["seed"] == 0
    assert exported["meta"]["num_sessions"] == min(levels)
    assert exported["entities"]


def test_a_named_seed_and_level_give_that_scenarios_export(
    viewer: Viewer,
) -> None:
    config = viewer.benchmark.config
    levels = sorted(config.grid.num_sessions)
    # The smallest level is the default, so the next one shows the level is
    # read; it is the cheapest to generate of the others.
    assert len(levels) > 1, "the config needs a level beside the default"
    key = ScenarioKey(seed=7, num_sessions=levels[1])
    expected = scenario_export(viewer.benchmark, key).export

    response = viewer.respond(
        f"/export?seed={key.seed}&num_sessions={key.num_sessions}"
    )

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    exported = json.loads(response.body)
    # Stated here, not taken from `expected`: no other test checks that the
    # pack and the levels come from the config and the rest from the key.
    assert exported["meta"] == {
        "pack": config.pack,
        "seed": key.seed,
        "num_sessions": key.num_sessions,
        "levels": list(config.grid.num_sessions),
    }
    assert exported == json.loads(json.dumps(expected))


def test_a_seed_alone_is_at_the_smallest_level(viewer: Viewer) -> None:
    levels = viewer.benchmark.config.grid.num_sessions

    exported = json.loads(viewer.respond("/export?seed=4").body)

    assert exported["meta"]["seed"] == 4
    assert exported["meta"]["num_sessions"] == min(levels)


def test_leading_zeros_name_the_same_seed_and_level(viewer: Viewer) -> None:
    exported = json.loads(
        viewer.respond("/export?seed=007&num_sessions=08").body
    )

    assert exported["meta"]["seed"] == 7
    assert exported["meta"]["num_sessions"] == 8


def test_a_scenario_asked_for_again_is_not_generated_again(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated: list[ScenarioKey] = []

    def counted(benchmark: Benchmark, key: ScenarioKey) -> ScenarioExport:
        generated.append(key)
        return scenario_export(benchmark, key)

    monkeypatch.setattr(routes, "scenario_export", counted)
    # Its own viewer, which has kept nothing yet.
    fresh = Viewer(viewer.benchmark)

    first = fresh.respond("/export?seed=11")
    # Another spelling of the same key.
    again = fresh.respond("/export?seed=011")
    other = fresh.respond("/export?seed=12")

    smallest = min(viewer.benchmark.config.grid.num_sessions)
    assert generated == [ScenarioKey(11, smallest), ScenarioKey(12, smallest)]
    assert again == first
    assert other.body != first.body


def test_a_full_cache_drops_the_export_asked_for_longest_ago() -> None:
    cache = ExportCache(capacity=2)
    one, two, three = (ScenarioKey(seed, 8) for seed in (1, 2, 3))
    cache.put(one, b"one")
    cache.put(two, b"two")
    # Asked for since `two` was, so `two` is now the oldest.
    assert cache.get(one) == b"one"

    cache.put(three, b"three")

    assert cache.get(two) is None
    assert cache.get(one) == b"one"
    assert cache.get(three) == b"three"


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
    levels = ", ".join(map(str, viewer.benchmark.config.grid.num_sessions))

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
