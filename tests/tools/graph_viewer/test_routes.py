import ast
import json
import re
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote, urlencode

import pytest

from mbench.batch_directory import SavedTaskError, read_task, write_task
from mbench.build_pass import write_batch
from mbench.challenge.construction import (
    Challenge,
    EvaluationKey,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell, Grid
from mbench.core.records.log import Log
from mbench.packs.finance.values import LastFour, MonetaryAmount
from mbench.packs.spec import LoadedPack
from mbench.saved_task import SavedTask, UnfilledSavedTask
from mbench.scenario.key import ScenarioKey
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, TaskParameters, TaskPlace, task_on
from mbench.task_builder import (
    ChallengeConstruction,
    Task,
    TaskBuilder,
    UnfilledTask,
    generate_backbone,
)
from tests.batches import (
    mixed_cells,
    refusing_one_cell,
    write_mixed_batch,
)
from tools.graph_viewer import challenge, routes, scenario, timing
from tools.graph_viewer.challenge import challenge_export
from tools.graph_viewer.export import SCHEMA, ScenarioFacts
from tools.graph_viewer.routes import (
    DEFAULT_SEED,
    VENDORED,
    ExportCache,
    Kept,
    Viewer,
)
from tools.graph_viewer.scenario import ScenarioExport, scenario_export
from tools.graph_viewer.timing import Stopwatch

VIEWER_DIR = Path(__file__).resolve().parents[3] / "tools" / "graph_viewer"
PAGE = (VIEWER_DIR / "index.html").read_text()
# The scripts the page loads from the server, in the order it loads them.
PAGE_SCRIPTS = re.findall(r'<script src="([^"]+)">', PAGE)


@pytest.fixture(scope="module")
def viewer() -> Viewer:
    """The viewer over the committed config and its pack."""

    return Viewer(load_benchmark(COMMITTED_CONFIG))


def _untimed(response: routes.Response) -> routes.Response:
    """The response without its headers, which a kept answer marks cached."""

    return replace(response, headers=())


class Clock:
    """A clock for the stopwatch that moves only when the test moves it."""

    def __init__(self) -> None:
        """Start at 0 seconds."""

        self.now = 0.0

    def __call__(self) -> float:
        """The time in seconds."""

        return self.now

    def taking[**P, R](
        self, seconds: float, work: Callable[P, R]
    ) -> Callable[P, R]:
        """The work, each run of it taking the seconds on this clock."""

        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            self.now += seconds
            return work(*args, **kwargs)

        return run


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """The stopwatch's clock, standing still unless a test moves it."""

    clock = Clock()
    monkeypatch.setattr(timing, "perf_counter", clock)

    return clock


def test_the_page_reads_the_schema_the_server_writes() -> None:
    picture = (VIEWER_DIR / "picture.js").read_text()

    (read,) = re.findall(r'const SCHEMA = "([^"]+)";', picture)
    assert read == SCHEMA


def test_the_root_gives_the_page(viewer: Viewer) -> None:
    response = viewer.respond("/")

    assert response.status == HTTPStatus.OK
    assert response.content_type == "text/html; charset=utf-8"
    assert response.body == PAGE.encode()


def test_the_page_loads_the_library_then_its_own_scripts() -> None:
    assert PAGE_SCRIPTS == [
        *(f"/vendor/{name}" for name in VENDORED),
        "/picture.js",
        "/status.js",
        "/chips.js",
        "/address.js",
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


def test_the_export_route_gives_seed_0_at_the_first_level(
    viewer: Viewer,
) -> None:
    levels = viewer.benchmark.config.grid.num_sessions

    response = viewer.respond("/export")

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    exported = json.loads(response.body)
    assert exported["schema"] == SCHEMA
    assert exported["meta"]["seed"] == 0
    assert exported["meta"]["num_sessions"] == levels[0]
    assert exported["entities"]


def test_a_named_seed_and_level_give_that_scenarios_export(
    viewer: Viewer,
) -> None:
    config = viewer.benchmark.config
    levels = config.grid.num_sessions
    # The first level is the default, so the next one shows the level is
    # read; listed ascending, it is the cheapest to generate of the others.
    assert len(levels) > 1, "the config needs a level beside the default"
    key = ScenarioKey(seed=7, num_sessions=levels[1])
    expected = scenario_export(viewer.benchmark, key, Stopwatch()).export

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


def test_a_seed_alone_is_at_the_first_level(viewer: Viewer) -> None:
    levels = viewer.benchmark.config.grid.num_sessions

    exported = json.loads(viewer.respond("/export?seed=4").body)

    assert exported["meta"]["seed"] == 4
    assert exported["meta"]["num_sessions"] == levels[0]


def test_a_scenario_asked_for_again_is_not_generated_again_but_keeps_its_time(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    generated: list[ScenarioKey] = []

    def counted(
        benchmark: Benchmark, key: ScenarioKey, stopwatch: Stopwatch
    ) -> ScenarioExport:
        generated.append(key)
        return scenario_export(benchmark, key, stopwatch)

    monkeypatch.setattr(routes, "scenario_export", counted)
    monkeypatch.setattr(
        scenario, "generate_backbone", clock.taking(0.2, generate_backbone)
    )
    # Its own viewer, which has kept nothing yet.
    fresh = Viewer(viewer.benchmark)

    first = fresh.respond("/export?seed=11")
    # Another spelling of the same key.
    again = fresh.respond("/export?seed=011")
    other = fresh.respond("/export?seed=12")

    first_level = viewer.benchmark.config.grid.num_sessions[0]
    assert generated == [
        ScenarioKey(11, first_level),
        ScenarioKey(12, first_level),
    ]
    assert first.headers == (("Server-Timing", "backbone;dur=200.0"),)
    # The time it took when it was made, though answering took none.
    assert again.headers == (
        ("Server-Timing", 'backbone;dur=200.0;desc="cached"'),
    )
    assert _untimed(again) == _untimed(first)
    assert other.body != first.body


def test_a_full_cache_drops_the_export_asked_for_longest_ago() -> None:
    cache = ExportCache[ScenarioKey, Kept](capacity=2)
    one, two, three = (ScenarioKey(seed, 8) for seed in (1, 2, 3))
    kept = {key: Kept(str(key).encode(), {}) for key in (one, two, three)}
    cache.put(one, kept[one])
    cache.put(two, kept[two])
    # Asked for since `two` was, so `two` is now the oldest.
    assert cache.get(one) == kept[one]

    cache.put(three, kept[three])

    assert cache.get(two) is None
    assert cache.get(one) == kept[one]
    assert cache.get(three) == kept[three]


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


# The export reads only num_sessions of a cell's axes, so its refusal is
# its own.
def test_a_num_sessions_outside_the_levels_is_refused_listing_them(
    viewer: Viewer,
) -> None:
    levels = viewer.benchmark.config.grid.num_sessions
    assert 7 not in levels, "the config needs 7 not to be a level"
    listed = ", ".join(map(str, levels))

    response = viewer.respond("/export?num_sessions=7")

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.content_type == "text/plain; charset=utf-8"
    assert response.body.decode() == (
        f"num_sessions needs one of the levels {listed}: '7'\n"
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


# A backbone named in the query, other than the default. Every backbone
# takes EASY with one draw; this one also takes HARD's task of task seed 3,
# as some others don't.
SEED = 4
# A cell every backbone of the committed config takes at its smallest level.
EASY = ChallengeSpec(
    versions=1, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)
# A harder cell, which draws a cue, injects lures and walks a hop.
HARD = ChallengeSpec(
    versions=2, mode=Mode.DATED, lures=1, status=Status.CONFLICTING, hops=1
)


def _cell_query(cell: Cell) -> dict[str, object]:
    """The cell's levels as a route's query names them."""

    spec = cell.spec

    return {
        "num_sessions": cell.num_sessions,
        "versions": spec.versions,
        "mode": spec.mode.value,
        "lures": spec.lures,
        "status": spec.status.value,
        "hops": spec.hops,
    }


def _challenge_target(task_seed: int, cell: Cell, /, **given: str) -> str:
    """The challenge route's target for the cell's task of that seed."""

    query: dict[str, object] = {
        "task_seed": task_seed,
        **_cell_query(cell),
        # In place of a level or the seed, text the route may refuse.
        **given,
    }

    return "/challenge?" + urlencode(query)


def _smallest(viewer: Viewer, spec: ChallengeSpec) -> Cell:
    """The cell of the spec at the config's first level, its smallest."""

    return Cell(viewer.benchmark.config.grid.num_sessions[0], spec)


def _narrowed(benchmark: Benchmark, grid: Grid) -> Viewer:
    """A viewer over the benchmark with the grid in place of its own."""

    config = replace(benchmark.config, grid=grid)

    return Viewer(replace(benchmark, config=config))


def _patch_build(
    monkeypatch: pytest.MonkeyPatch,
    construction: Callable[[], ChallengeConstruction] = lambda: (
        construct_challenge
    ),
) -> list[tuple[TaskParameters, int]]:
    """Build the viewer's tasks with fresh constructions, recording each."""

    built: list[tuple[TaskParameters, int]] = []

    @dataclass(frozen=True)
    class Recording(TaskBuilder):
        """The viewer's task builder, recording each build."""

        def build(
            self,
            benchmark: Benchmark,
            parameters: TaskParameters,
            draws: int | None = None,
        ) -> Task | UnfilledTask:
            """The build with a fresh construction, once recorded."""

            assert draws is not None, "the viewer always says how many draws"
            built.append((parameters, draws))
            # A fresh construction each build, so one that refuses only its
            # first backbone refuses it in every build; the viewer's timed
            # generation is kept.
            fresh = TaskBuilder(
                generation=self.generation, construction=construction()
            )
            return fresh.build(benchmark, parameters, draws)

    # The viewer's alone, so a test's own builds go unrecorded.
    monkeypatch.setattr(challenge, "TaskBuilder", Recording)

    return built


def test_the_grid_route_gives_every_axis_levels_from_the_config(
    viewer: Viewer,
) -> None:
    grid = viewer.benchmark.config.grid

    response = viewer.respond("/grid")

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    assert json.loads(response.body) == {
        "num_sessions": list(grid.num_sessions),
        "versions": list(grid.versions),
        "mode": [mode.value for mode in grid.mode],
        "lures": list(grid.lures),
        "status": [status.value for status in grid.status],
        "hops": list(grid.hops),
        "backbone_draws": viewer.benchmark.config.challenge.backbone_draws,
        "batch": None,
    }


def test_the_grid_route_follows_a_config_of_other_levels(
    viewer: Viewer,
) -> None:
    grid = viewer.benchmark.config.grid
    narrowed = _narrowed(
        viewer.benchmark, replace(grid, lures=(0, 1), status=(Status.ABSENT,))
    )

    levels = json.loads(narrowed.respond("/grid").body)

    assert levels["lures"] == [0, 1]
    assert levels["status"] == ["absent"]


def test_the_grid_route_gives_the_configs_cap_of_backbone_draws(
    viewer: Viewer,
) -> None:
    benchmark = viewer.benchmark
    config = benchmark.config
    challenge_config = replace(config.challenge, backbone_draws=2)
    capped = Viewer(
        replace(benchmark, config=replace(config, challenge=challenge_config))
    )

    assert json.loads(capped.respond("/grid").body)["backbone_draws"] == 2


@pytest.mark.parametrize("spec", [EASY, HARD], ids=["easy", "hard"])
def test_the_challenge_route_gives_the_export_of_the_cells_task(
    viewer: Viewer, spec: ChallengeSpec
) -> None:
    benchmark = viewer.benchmark
    cell = _smallest(viewer, spec)
    parameters = task_on(cell, SEED, 3)
    task = TaskBuilder().build(benchmark, parameters, draws=1)
    assert isinstance(task, Task), "the cell needs a task its backbone fits"
    expected = challenge_export(
        task.challenge,
        spec,
        benchmark.pack,
        ScenarioFacts(
            pack=benchmark.config.pack,
            seed=SEED,
            num_sessions=cell.num_sessions,
            levels=benchmark.config.grid.num_sessions,
        ),
    )

    response = viewer.respond(_challenge_target(3, cell, seed=str(SEED)))

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    exported = json.loads(response.body)
    assert exported["schema"] == SCHEMA
    # Stated here, not taken from `expected`: the levels asked are the
    # cell's, on the level of sessions asked.
    assert exported["challenge"]["cell"] == {
        "versions": spec.versions,
        "mode": spec.mode.value,
        "lures": spec.lures,
        "status": spec.status.value,
        "hops": spec.hops,
    }
    assert exported["meta"]["num_sessions"] == cell.num_sessions
    assert exported["meta"]["seed"] == SEED
    assert exported == json.loads(json.dumps(expected))


def test_the_same_levels_and_seed_give_the_same_task(viewer: Viewer) -> None:
    cell = _smallest(viewer, HARD)
    # Each its own viewer, so neither answer is one kept by the other.
    first = Viewer(viewer.benchmark).respond(_challenge_target(4, cell))
    again = Viewer(viewer.benchmark).respond(_challenge_target(4, cell))
    other = Viewer(viewer.benchmark).respond(_challenge_target(5, cell))

    assert first.status == HTTPStatus.OK
    # Each was built, so only their times may differ.
    assert _untimed(again) == _untimed(first)
    assert other.body != first.body


def test_a_task_asked_for_again_is_not_built_again_but_keeps_its_times(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    built = _patch_build(
        monkeypatch, lambda: clock.taking(0.1, construct_challenge)
    )
    # Unequal times, so a figure for both together, or the two swapped,
    # shows.
    monkeypatch.setattr(
        challenge, "generate_backbone", clock.taking(0.5, generate_backbone)
    )
    fresh = Viewer(viewer.benchmark)
    cell = _smallest(viewer, EASY)

    first = fresh.respond(_challenge_target(1, cell))
    again = fresh.respond(_challenge_target(1, cell))

    assert built == [(task_on(cell, DEFAULT_SEED, 1), 1)]
    # The cell takes the first backbone, so one of each ran.
    assert first.headers == (
        ("Server-Timing", "backbone;dur=500.0, challenge;dur=100.0"),
    )
    assert again.headers == (
        (
            "Server-Timing",
            'backbone;dur=500.0;desc="cached", '
            'challenge;dur=100.0;desc="cached"',
        ),
    )
    assert _untimed(again) == _untimed(first)


def _no_candidate(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """Challenge construction, its every challenge reported as none left."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)

    return NoCandidateLeft(outcome.report)


def test_an_unfilled_task_is_refused_with_its_refusals_by_reason(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = viewer.benchmark
    cell = _smallest(viewer, HARD)
    draws = benchmark.config.challenge.backbone_draws
    unfilled = TaskBuilder(construction=_no_candidate).build(
        benchmark, task_on(cell, DEFAULT_SEED, 2)
    )
    assert isinstance(unfilled, UnfilledTask)
    refusals: Counter[str] = Counter()
    for draw in unfilled.draws:
        refusals.update(
            {str(reason): n for reason, n in draw.construction.refusals.items()}
        )
    assert +refusals, "the cell's backbones need some candidate refused"
    _patch_build(monkeypatch, lambda: _no_candidate)

    response = Viewer(benchmark).respond(
        _challenge_target(2, cell, draws=str(draws))
    )

    assert response.status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert response.content_type == "text/plain; charset=utf-8"
    message = response.body.decode()
    assert message.startswith(f"unfilled after {draws} backbone draws: ")
    assert message.endswith("\n") and message.count("\n") == 1
    candidates = sum(draw.construction.candidates for draw in unfilled.draws)
    assert f"{candidates} candidates" in message
    for reason, count in refusals.items():
        # A reason no candidate was refused for is left out.
        assert (f"{reason} {count}" in message) == (count > 0)


@pytest.mark.parametrize(
    ("axis", "level"),
    [
        ("versions", "3"),
        ("mode", "sometime"),
        ("lures", "9"),
        ("status", "unknown"),
        ("hops", "2"),
        ("num_sessions", "7"),
    ],
)
def test_a_level_the_config_does_not_hold_is_refused_listing_them(
    viewer: Viewer, axis: str, level: str
) -> None:
    held = json.loads(viewer.respond("/grid").body)[axis]
    target = _challenge_target(0, _smallest(viewer, EASY), **{axis: level})

    response = viewer.respond(target)

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.content_type == "text/plain; charset=utf-8"
    listed = ", ".join(map(str, held))
    assert response.body.decode() == (
        f"{axis} needs one of the levels {listed}: {level!r}\n"
    )


def test_a_level_left_out_of_the_config_is_refused(viewer: Viewer) -> None:
    grid = viewer.benchmark.config.grid
    narrowed = _narrowed(viewer.benchmark, replace(grid, lures=(0, 1)))
    cell = _smallest(viewer, replace(EASY, lures=2))

    response = narrowed.respond(_challenge_target(0, cell))

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.body.decode() == "lures needs one of the levels 0, 1: '2'\n"


@pytest.mark.parametrize("seed", ["-1", "two", ""])
def test_a_task_seed_not_a_whole_number_is_refused(
    viewer: Viewer, seed: str
) -> None:
    target = _challenge_target(0, _smallest(viewer, EASY), task_seed=seed)

    response = viewer.respond(target)

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.body.decode() == (
        f"task_seed needs a whole number of 0 or more: {seed!r}\n"
    )


def test_the_viewer_builds_a_challenge_only_through_the_task_builder() -> None:
    names: set[str] = set()
    for path in VIEWER_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                names.update(alias.name for alias in node.names)

    assert "construct_challenge" not in names
    assert "TaskBuilder" in names


@pytest.mark.parametrize("task_seed", [1, 2])
def test_a_challenge_is_built_on_the_backbone_asked(
    viewer: Viewer, task_seed: int
) -> None:
    cell = _smallest(viewer, EASY)
    backbone = json.loads(viewer.respond(f"/export?seed={SEED}").body)

    target = _challenge_target(task_seed, cell, seed=str(SEED))
    task = json.loads(viewer.respond(target).body)

    # Node ids are drawn from the backbone's seed, so another backbone's
    # would not match.
    nodes = {row["id"] for row in [*backbone["entities"], *backbone["values"]]}
    base = {
        node for node, row in task["roles"].items() if row["origin"] == "base"
    }
    assert base == nodes
    # A task dates the sessions its own way, but their tiers are the
    # backbone's.
    assert [s["tier_name"] for s in task["sessions"]] == [
        s["tier_name"] for s in backbone["sessions"]
    ]


def _refusing_the_first_backbone() -> ChallengeConstruction:
    """Challenge construction that finds none left on its first backbone."""

    first = True

    def construction(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        nonlocal first
        if first:
            first = False
            return _no_candidate(base, pack, config, spec, task_seed)
        return construct_challenge(base, pack, config, spec, task_seed)

    return construction


def test_with_draws_left_out_a_misfit_backbone_is_unfilled_after_one_draw(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_build(monkeypatch, _refusing_the_first_backbone)
    target = _challenge_target(1, _smallest(viewer, EASY), seed=str(SEED))

    response = Viewer(viewer.benchmark).respond(target)

    assert response.status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert response.body.decode().startswith("unfilled after 1 backbone draw: ")


def test_with_draws_at_the_cap_a_misfit_backbone_is_redrawn(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = viewer.benchmark
    cap = benchmark.config.challenge.backbone_draws
    cell = _smallest(viewer, EASY)
    task = TaskBuilder(construction=_refusing_the_first_backbone()).build(
        benchmark, task_on(cell, SEED, 1), draws=cap
    )
    assert isinstance(task, Task) and len(task.draws) == 2, task
    redrawn = task.draws[-1].generation.key.seed
    assert redrawn != SEED
    _patch_build(monkeypatch, _refusing_the_first_backbone)

    response = Viewer(benchmark).respond(
        _challenge_target(1, cell, seed=str(SEED), draws=str(cap))
    )

    assert response.status == HTTPStatus.OK
    assert json.loads(response.body)["meta"]["seed"] == redrawn


# The draws asked, given the config's cap. A seed's tests cover the other
# ways text is not a whole number.
@pytest.mark.parametrize(
    "draws_of",
    [lambda _cap: "0", lambda cap: str(cap + 1), lambda _cap: "two"],
    ids=["none", "above_the_cap", "not_a_number"],
)
def test_draws_outside_one_to_the_cap_are_refused_naming_the_range(
    viewer: Viewer, draws_of: Callable[[int], str]
) -> None:
    cap = viewer.benchmark.config.challenge.backbone_draws
    asked = draws_of(cap)
    target = _challenge_target(0, _smallest(viewer, EASY), draws=asked)

    response = viewer.respond(target)

    assert response.status == HTTPStatus.BAD_REQUEST
    assert response.content_type == "text/plain; charset=utf-8"
    assert response.body.decode() == (
        f"draws needs a whole number from 1 to {cap}: {asked!r}\n"
    )


def test_a_task_asked_with_other_draws_is_built_again(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _patch_build(monkeypatch)
    fresh = Viewer(viewer.benchmark)
    cell = _smallest(viewer, EASY)

    for draws in ("1", "2", "2", "01"):
        response = fresh.respond(_challenge_target(1, cell, draws=draws))
        assert response.status == HTTPStatus.OK

    # "01" is 1 again, kept.
    assert [draws for _, draws in built] == [1, 2]


# The seed the listed batch was written with.
LISTED_SEED = 7
# The viewer opens saved tasks of its config's levels alone, so the listed
# batch is written at the committed grid's first level: SIMPLEST, and
# REFUSED, which it leaves unfilled.
LISTED_LEVEL = 16
LISTED_FILLED, LISTED_UNFILLED = mixed_cells(LISTED_LEVEL)


@pytest.fixture(scope="module")
def listed(viewer: Viewer, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A written batch of a filled cell and an unfilled one, two tasks each."""

    out = tmp_path_factory.mktemp("listed") / "batch"
    write_mixed_batch(viewer.benchmark, out, LISTED_SEED, level=LISTED_LEVEL)

    return out


def _tasks_target(directory: Path | str) -> str:
    """The list route's target for the directory."""

    return "/tasks?" + urlencode({"dir": str(directory)})


def _levels(versions: int) -> dict[str, object]:
    """A cell of the listed batch as the list route gives it, by its levels."""

    return {
        "num_sessions": 16,
        "versions": versions,
        "mode": "latest",
        "lures": 0,
        "status": "answerable",
        "hops": 0,
    }


def _listed_task(versions: int, index: int, filled: bool) -> dict[str, object]:
    """A task of the listed batch as the list route gives it."""

    return {"cell": _levels(versions), "index": index, "filled": filled}


def test_the_list_route_gives_a_complete_batchs_seed_and_every_task(
    viewer: Viewer, listed: Path
) -> None:
    response = viewer.respond(_tasks_target(listed))

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    assert json.loads(response.body) == {
        "batch_seed": LISTED_SEED,
        "complete": True,
        "tasks": [
            _listed_task(1, 0, filled=True),
            _listed_task(1, 1, filled=True),
            _listed_task(2, 0, filled=False),
            _listed_task(2, 1, filled=False),
        ],
    }


def test_the_list_route_gives_an_incomplete_batchs_tasks_present(
    viewer: Viewer, listed: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(listed, copy)
    (copy / "batch.json").rename(copy / "batch.partial.json")
    shutil.rmtree(copy / "tasks" / "16-2-latest-0-answerable-0" / "1")

    answer = json.loads(viewer.respond(_tasks_target(copy)).body)

    assert answer == {
        "batch_seed": LISTED_SEED,
        "complete": False,
        "tasks": [
            _listed_task(1, 0, filled=True),
            _listed_task(1, 1, filled=True),
            _listed_task(2, 0, filled=False),
        ],
    }


def test_a_stray_file_in_a_batch_leaves_its_listing_as_it_was(
    viewer: Viewer, listed: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(listed, copy)
    (copy / "notes.txt").write_text("mine")
    (copy / "tasks" / "notes.txt").write_text("mine")
    task = copy / "tasks" / "16-1-latest-0-answerable-0" / "0"
    (task / "notes.txt").write_text("mine")

    response = viewer.respond(_tasks_target(copy))

    assert response == viewer.respond(_tasks_target(listed))


def _refused_with(response: routes.Response) -> str:
    """The refusal's line of text, once checked to be one."""

    return _line_with(response, HTTPStatus.BAD_REQUEST)


def _line_with(response: routes.Response, status: HTTPStatus) -> str:
    """The response's line of text, once checked to be one of that status."""

    assert response.status == status
    assert response.content_type == "text/plain; charset=utf-8"
    text = response.body.decode()
    assert text.endswith("\n")
    assert "\n" not in text[:-1]

    return text[:-1]


def test_a_directory_the_reader_refuses_is_refused_with_its_line(
    viewer: Viewer, tmp_path: Path
) -> None:
    (tmp_path / "notes.txt").write_text("mine")

    response = viewer.respond(_tasks_target(tmp_path))

    assert _refused_with(response) == f"{tmp_path}: no batch here"


@pytest.mark.parametrize(
    "target",
    ["/tasks", "/tasks?dir=", "/tasks?other=x"],
    ids=["no_query", "empty", "no_dir"],
)
def test_a_list_request_naming_no_directory_is_refused(
    viewer: Viewer, target: str
) -> None:
    response = viewer.respond(target)

    assert _refused_with(response) == "dir needs a batch directory's path"


def test_the_grid_route_gives_the_batch_directory_the_viewer_started_with(
    viewer: Viewer, listed: Path
) -> None:
    started = Viewer(viewer.benchmark, batch=listed)

    assert json.loads(started.respond("/grid").body)["batch"] == str(listed)


def _saved_target(directory: Path, cell: Cell, index: int) -> str:
    """The saved-task route's target for the batch's task of the cell."""

    query = {"dir": str(directory), **_cell_query(cell), "index": index}

    return "/saved?" + urlencode(query)


def _saved(
    viewer: Viewer, directory: Path, cell: Cell, index: int
) -> SavedTask:
    """The batch's saved task of the cell, as the reader gives it, filled."""

    saved = read_task(viewer.benchmark, directory, TaskPlace(cell, index))
    assert isinstance(saved, SavedTask), saved

    return saved


def _ended_on(saved: SavedTask) -> int:
    """The scenario seed a filled saved task ended on."""

    seed = saved.metadata.ended_on_scenario_seed
    assert seed is not None, saved

    return seed


MATCHES = {"matches": True, "target_spec": [], "evaluation_key": []}


def test_the_saved_task_route_gives_the_export_and_that_it_matches(
    viewer: Viewer, listed: Path
) -> None:
    response = viewer.respond(_saved_target(listed, LISTED_FILLED, 1))

    assert response.status == HTTPStatus.OK
    assert response.content_type == "application/json"
    answer = json.loads(response.body)
    assert answer.keys() == {"metadata", "export", "comparison"}
    assert answer["comparison"] == MATCHES
    saved = _saved(viewer, listed, LISTED_FILLED, 1)
    assert answer["metadata"] == {
        "cell": _levels(1),
        "index": 1,
        "batch_seed": LISTED_SEED,
        "task_seed": saved.metadata.task_seed,
        "first_scenario_seed": saved.metadata.first_scenario_seed,
        "ended_on_scenario_seed": _ended_on(saved),
        "backbone_draws": saved.metadata.backbone_draws,
    }


def test_a_saved_tasks_export_is_the_challenge_routes_for_its_seeds(
    viewer: Viewer, listed: Path
) -> None:
    saved = _saved(viewer, listed, LISTED_FILLED, 0)
    target = _challenge_target(
        saved.metadata.task_seed,
        LISTED_FILLED,
        seed=str(_ended_on(saved)),
        draws="1",
    )
    # Each its own viewer, so neither answer is one kept by the other.
    challenge_answer = Viewer(viewer.benchmark).respond(target)

    response = Viewer(viewer.benchmark).respond(
        _saved_target(listed, LISTED_FILLED, 0)
    )

    assert challenge_answer.status == HTTPStatus.OK
    assert json.loads(response.body)["export"] == json.loads(
        challenge_answer.body
    )


def test_a_task_that_redrew_its_backbone_is_rebuilt_in_one_draw_on_its_last(
    viewer: Viewer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    benchmark = viewer.benchmark
    write_batch(
        benchmark,
        BatchParameters(LISTED_SEED, (LISTED_FILLED,), 1),
        tmp_path,
        builder=TaskBuilder(construction=_refusing_the_first_backbone()),
    )
    saved = _saved(viewer, tmp_path, LISTED_FILLED, 0)
    ended_on = _ended_on(saved)
    assert saved.metadata.backbone_draws == 2
    assert ended_on != saved.metadata.first_scenario_seed
    built = _patch_build(monkeypatch)

    response = Viewer(benchmark).respond(
        _saved_target(tmp_path, LISTED_FILLED, 0)
    )

    assert built == [
        (task_on(LISTED_FILLED, ended_on, saved.metadata.task_seed), 1)
    ]
    answer = json.loads(response.body)
    assert answer["comparison"] == MATCHES
    assert answer["export"]["meta"]["seed"] == ended_on


@pytest.fixture
def copied(listed: Path, tmp_path: Path) -> Path:
    """A copy of the listed batch, for a test to alter."""

    copy = tmp_path / "batch"
    shutil.copytree(listed, copy)

    return copy


def _resave(
    benchmark: Benchmark,
    directory: Path,
    index: int,
    alter: Callable[[Challenge], Challenge],
) -> None:
    """Write the batch's task of the filled cell again, altered, as built."""

    saved = read_task(benchmark, directory, TaskPlace(LISTED_FILLED, index))
    rebuild = saved.metadata.quick_rebuild
    task = TaskBuilder().build(
        benchmark, rebuild.parameters, draws=rebuild.draws
    )
    assert isinstance(task, Task), task
    altered = replace(task, challenge=alter(task.challenge))

    write_task(
        benchmark,
        directory,
        LISTED_SEED,
        TaskPlace(LISTED_FILLED, index),
        altered,
        (),
    )


def _keyed(
    alter: Callable[[EvaluationKey], EvaluationKey],
) -> Callable[[Challenge], Challenge]:
    """The alteration of a challenge by that of its evaluation key."""

    return lambda built: replace(
        built, evaluation_key=alter(built.evaluation_key)
    )


def test_the_comparison_follows_the_saved_file_though_the_rebuild_is_kept(
    viewer: Viewer, copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = viewer.benchmark
    built = _patch_build(monkeypatch)
    fresh = Viewer(benchmark)
    target = _saved_target(copied, LISTED_FILLED, 0)
    first = fresh.respond(target)
    _resave(
        benchmark,
        copied,
        0,
        _keyed(lambda key: replace(key, oracle_sessions=())),
    )

    again = fresh.respond(target)

    assert json.loads(first.body)["comparison"] == MATCHES
    assert json.loads(again.body)["comparison"] == {
        "matches": False,
        "target_spec": [],
        "evaluation_key": ["oracle_sessions"],
    }
    # The rebuild was kept; only the file was read again.
    assert len(built) == 1
    assert dict(again.headers)["Server-Timing"].endswith('desc="cached"')


def test_a_saved_task_named_without_every_level_of_its_cell_is_refused(
    viewer: Viewer, listed: Path
) -> None:
    query = {"dir": str(listed), **_cell_query(LISTED_FILLED), "index": 0}
    del query["versions"], query["hops"]

    response = viewer.respond("/saved?" + urlencode(query))

    assert _refused_with(response) == (
        "a saved task needs every level of its cell: versions, hops left out"
    )


def _comparison(viewer: Viewer, directory: Path) -> object:
    """The comparison the saved-task route gives for the copy's first task."""

    response = Viewer(viewer.benchmark).respond(
        _saved_target(directory, LISTED_FILLED, 0)
    )
    assert response.status == HTTPStatus.OK, response.body

    return json.loads(response.body)["comparison"]


def test_a_task_saved_with_another_gold_differs_in_gold(
    viewer: Viewer, copied: Path
) -> None:
    saved = _saved(viewer, copied, LISTED_FILLED, 0)
    gold = saved.evaluation_key.gold
    assert isinstance(gold, MonetaryAmount), gold
    other = gold.payload + Decimal("1.00")
    _resave(
        viewer.benchmark,
        copied,
        0,
        _keyed(lambda key: replace(key, gold=replace(gold, payload=other))),
    )

    assert _comparison(viewer, copied) == {
        "matches": False,
        "target_spec": [],
        "evaluation_key": ["gold"],
    }


def _anchored_elsewhere(built: Challenge) -> Challenge:
    """The challenge with its question's anchor naming another entity."""

    selector = built.target_spec.selector
    # Another last four, not no anchor at all, so the question is still
    # formulated as the task is saved.
    values = selector.anchor.values
    assert values["lastFour"] != LastFour("0000"), values
    anchor = replace(
        selector.anchor, values={**values, "lastFour": LastFour("0000")}
    )
    target_spec = replace(
        built.target_spec, selector=replace(selector, anchor=anchor)
    )

    return replace(built, target_spec=target_spec)


def test_a_task_saved_with_another_target_spec_differs_in_its_field(
    viewer: Viewer, copied: Path
) -> None:
    _resave(viewer.benchmark, copied, 0, _anchored_elsewhere)

    assert _comparison(viewer, copied) == {
        "matches": False,
        "target_spec": ["selector"],
        "evaluation_key": [],
    }


def test_every_differing_field_is_named_under_its_own_object(
    viewer: Viewer, copied: Path
) -> None:
    rekeyed = _keyed(
        lambda key: replace(key, gold=None, gold_sessions=(), cue_fallbacks=())
    )

    _resave(
        viewer.benchmark,
        copied,
        0,
        lambda built: rekeyed(_anchored_elsewhere(built)),
    )

    # cue_fallbacks was empty already, so it is not named.
    assert _comparison(viewer, copied) == {
        "matches": False,
        "target_spec": ["selector"],
        "evaluation_key": ["gold", "gold_sessions"],
    }


def _unfilled_with(response: routes.Response) -> str:
    """The unfilled task's line of text, once checked to be one."""

    return _line_with(response, HTTPStatus.UNPROCESSABLE_ENTITY)


def test_a_saved_task_whose_rebuild_is_unfilled_no_longer_builds(
    viewer: Viewer, listed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = viewer.benchmark
    saved = _saved(viewer, listed, LISTED_FILLED, 0)
    parameters = task_on(
        LISTED_FILLED, _ended_on(saved), saved.metadata.task_seed
    )
    unfilled = TaskBuilder(construction=_no_candidate).build(
        benchmark, parameters, draws=1
    )
    assert isinstance(unfilled, UnfilledTask), unfilled
    _patch_build(monkeypatch, lambda: _no_candidate)

    response = Viewer(benchmark).respond(
        _saved_target(listed, LISTED_FILLED, 0)
    )

    assert _unfilled_with(response) == (
        f"no longer builds: {challenge.unfilled_text(unfilled)}"
    )


def _unfilled_saved(
    viewer: Viewer, directory: Path, index: int
) -> UnfilledSavedTask:
    """The batch's saved task of the refused cell, as the reader gives it."""

    saved = read_task(
        viewer.benchmark, directory, TaskPlace(LISTED_UNFILLED, index)
    )
    assert isinstance(saved, UnfilledSavedTask), saved

    return saved


def test_a_saved_unfilled_task_answers_as_challenge_does_at_its_draws(
    viewer: Viewer, listed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = viewer.benchmark
    cap = benchmark.config.challenge.backbone_draws
    metadata = _unfilled_saved(viewer, listed, 1).metadata
    built = _patch_build(monkeypatch, lambda: refusing_one_cell)
    asked = _challenge_target(
        metadata.task_seed,
        LISTED_UNFILLED,
        seed=str(metadata.first_scenario_seed),
        draws=str(cap),
    )
    challenge_answer = Viewer(benchmark).respond(asked)

    response = Viewer(benchmark).respond(
        _saved_target(listed, LISTED_UNFILLED, 1)
    )

    # An unfilled task took the cap of draws, which its rebuild is given.
    assert metadata.backbone_draws == cap
    assert built[-1] == (metadata.full_rebuild.parameters, cap)
    assert _unfilled_with(response) == _unfilled_with(challenge_answer)
    assert _unfilled_with(response).startswith(
        f"unfilled after {cap} backbone draws: "
    )


def test_a_saved_unfilled_task_that_builds_now_differs(
    viewer: Viewer, listed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_build(monkeypatch)

    response = Viewer(viewer.benchmark).respond(
        _saved_target(listed, LISTED_UNFILLED, 0)
    )

    assert _line_with(response, HTTPStatus.CONFLICT) == (
        "unfilled when saved, but its rebuild builds"
    )


def test_a_saved_task_of_a_level_the_config_lacks_is_refused_naming_it(
    viewer: Viewer, listed: Path
) -> None:
    grid = viewer.benchmark.config.grid
    narrowed = _narrowed(viewer.benchmark, replace(grid, versions=(1,)))

    response = narrowed.respond(_saved_target(listed, LISTED_UNFILLED, 0))

    assert _refused_with(response) == "versions needs one of the levels 1: '2'"


@pytest.mark.parametrize(
    "document",
    [
        "{not json",
        '{"metadata": {}}',
        '{"metadata": {}, "target_spec": {}}',
    ],
    ids=["not_json", "bad_metadata", "no_key"],
)
def test_a_saved_task_the_reader_refuses_is_refused_with_its_message(
    viewer: Viewer, copied: Path, document: str
) -> None:
    path = copied / "tasks" / "16-1-latest-0-answerable-0" / "0" / "task.json"
    path.write_text(document)
    with pytest.raises(SavedTaskError) as refused:
        read_task(viewer.benchmark, copied, TaskPlace(LISTED_FILLED, 0))

    response = viewer.respond(_saved_target(copied, LISTED_FILLED, 0))

    assert _refused_with(response) == str(refused.value)
