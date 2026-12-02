import json
import re
from collections import OrderedDict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, fields
from http import HTTPStatus
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from mbench.challenge.construction import EvaluationKey, TargetSpec
from mbench.challenge.spec import ChallengeSpec
from mbench.config import CELL_AXES, Cell
from mbench.saved_task import (
    Json,
    SavedTask,
    SavedTaskError,
    UnfilledSavedTask,
    cell_form,
    json_form,
    list_batch,
    read_task,
)
from mbench.scenario.key import ScenarioKey
from mbench.startup import Benchmark
from mbench.task import TaskParameters, task_on
from mbench.task_builder import UnfilledTask
from tools.graph_viewer.challenge import TaskExport, task_export, unfilled_text
from tools.graph_viewer.scenario import scenario_export
from tools.graph_viewer.timing import Step, Stopwatch, server_timing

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
# request names no file on disk itself, but the list and saved-task routes'
# may name a batch directory, which only the saved-task reader opens; their
# answers hold only what the reader parsed.
FILES = {
    "/": (HERE / "index.html", HTML),
    "/picture.js": (HERE / "picture.js", SCRIPT),
    "/status.js": (HERE / "status.js", SCRIPT),
    "/chips.js": (HERE / "chips.js", SCRIPT),
    "/address.js": (HERE / "address.js", SCRIPT),
    "/layout.js": (HERE / "layout.js", SCRIPT),
    **{f"/vendor/{name}": (VENDOR / name, SCRIPT) for name in VENDORED},
}

EXPORT = "/export"
CHALLENGE = "/challenge"
GRID = "/grid"
TASKS = "/tasks"
SAVED = "/saved"
DEFAULT_SEED = 0
# The backbone draws a task gets when the query names none: the backbone on
# screen alone.
DEFAULT_DRAWS = 1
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
    # Each header beyond the content's type and length, as name and value.
    headers: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Kept:
    """An export body and the milliseconds each step of making it took."""

    body: bytes
    spent: Mapping[Step, float]

    def response(self, cached: bool) -> Response:
        """The body as JSON, with its times; marked cached if it was kept."""

        timing = ("Server-Timing", server_timing(self.spent, cached))

        return Response(HTTPStatus.OK, JSON, self.body, (timing,))


@dataclass(frozen=True)
class KeptTask(Kept):
    """A task's export body and times, with what a saved task is compared on."""

    target_spec: TargetSpec
    evaluation_key: EvaluationKey


class ExportCache[K: Hashable, V: Kept]:
    """The latest export bodies asked for, by what they are the export of."""

    def __init__(self, capacity: int) -> None:
        """Start with none kept, to hold at most `capacity`."""

        self._capacity = capacity
        self._kept: OrderedDict[K, V] = OrderedDict()
        # The server answers each request on a thread of its own.
        self._lock = Lock()

    def get(self, key: K) -> V | None:
        """The key's body and times if kept, now the last to be dropped."""

        with self._lock:
            kept = self._kept.get(key)
            if kept is not None:
                self._kept.move_to_end(key)

            return kept

    def put(self, key: K, kept: V) -> None:
        """Keep the key's body and times, dropping the longest unasked."""

        with self._lock:
            self._kept[key] = kept
            self._kept.move_to_end(key)
            while len(self._kept) > self._capacity:
                self._kept.popitem(last=False)


@dataclass(frozen=True)
class Viewer:
    """The viewer's routes, over the benchmark loaded at start."""

    benchmark: Benchmark
    # The batch directory the page lists at start, if the command named one.
    batch: Path | None = None
    # A scenario is its key's alone under one benchmark, and a task its
    # parameters' and backbone draws', so a kept export never goes stale.
    _exports: ExportCache[ScenarioKey, Kept] = field(
        default_factory=lambda: ExportCache(EXPORTS_KEPT),
        init=False,
        repr=False,
        compare=False,
    )
    _tasks: ExportCache[tuple[TaskParameters, int], KeptTask] = field(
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
            if path == TASKS:
                return self._listing(query)
            if path == SAVED:
                return self._saved(query)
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
        kept = self._exports.get(key)
        if kept is not None:
            return kept.response(cached=True)

        # Outside the lock, so one slow scenario holds up no other; two
        # requests for the same new key each generate it, to equal bodies.
        stopwatch = Stopwatch()
        export = scenario_export(self.benchmark, key, stopwatch).export
        made = Kept(json.dumps(export).encode(), stopwatch.spent)
        self._exports.put(key, made)

        return made.response(cached=False)

    def _challenge(self, query: dict[str, list[str]]) -> Response:
        """The export of the query's task, built on the backbone it names."""

        config = self.benchmark.config

        # The backbone on screen, read as the export reads it.
        seed = _seed(query, "seed")
        task_seed = _seed(query, "task_seed")
        draws = _draws(query, config.challenge.backbone_draws)
        parameters = task_on(self._cell(query), seed, task_seed)

        built = self._task(parameters, draws)
        if isinstance(built, UnfilledTask):
            return _text(HTTPStatus.UNPROCESSABLE_ENTITY, unfilled_text(built))
        kept, cached = built

        return kept.response(cached)

    def _saved(self, query: dict[str, list[str]]) -> Response:
        """The query's saved task rebuilt, and whether it matches the file."""

        directory = _directory(query)
        # The cell names the file, so no axis is taken as its first level.
        left_out = [axis for axis in CELL_AXES if axis not in query]
        if left_out:
            raise Refused(
                "a saved task needs every level of its cell:"
                f" {', '.join(left_out)} left out"
            )
        cell = self._cell(query)
        index = _index(query)

        # Read on every request, kept rebuild or not: the file may change
        # under the server.
        try:
            saved = read_task(self.benchmark, directory, cell, index)
        except SavedTaskError as error:
            raise Refused(str(error)) from error
        if not isinstance(saved, SavedTask):
            return self._saved_unfilled(saved)
        metadata = saved.metadata
        assert metadata.ended_on_scenario_seed is not None, metadata

        # One draw on the backbone the task ended on rebuilds it without
        # its redraws.
        parameters = task_on(
            cell, metadata.ended_on_scenario_seed, metadata.task_seed
        )
        built = self._task(parameters, 1)
        # A mismatch with no picture to draw, so its text says why.
        if isinstance(built, UnfilledTask):
            return _text(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                f"no longer builds: {unfilled_text(built)}",
            )
        kept, cached = built

        written = json_form(metadata)
        assert isinstance(written, dict), written
        # The comparison sits beside the export, which stays the one the
        # challenge route gives for the same task.
        answer = Kept(
            b"".join(
                (
                    b'{"metadata": ',
                    json.dumps({**written, "cell": cell_form(cell)}).encode(),
                    b', "export": ',
                    kept.body,
                    b', "comparison": ',
                    json.dumps(_comparison(saved, kept)).encode(),
                    b"}",
                )
            ),
            kept.spent,
        )

        return answer.response(cached)

    def _saved_unfilled(self, saved: UnfilledSavedTask) -> Response:
        """Why no backbone took the saved task, rebuilt as its batch was."""

        # From its first backbone at the config's cap, as the challenge route
        # answers the same task, and kept if it now builds.
        cap = self.benchmark.config.challenge.backbone_draws
        built = self._task(saved.metadata.parameters, cap)
        if isinstance(built, UnfilledTask):
            return _text(HTTPStatus.UNPROCESSABLE_ENTITY, unfilled_text(built))

        # A mismatch too, but the saved file holds no key to name fields of.
        return _text(
            HTTPStatus.CONFLICT, "unfilled when saved, but its rebuild builds"
        )

    def _cell(self, query: dict[str, list[str]]) -> Cell:
        """The query's cell; an axis left out takes its first level."""

        grid = self.benchmark.config.grid
        # num_sessions, as the export reads it, takes its smallest.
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

        return Cell(num_sessions, spec)

    def _task(
        self, parameters: TaskParameters, draws: int
    ) -> tuple[KeptTask, bool] | UnfilledTask:
        """The task built in up to that many draws, and whether it was kept."""

        kept = self._tasks.get((parameters, draws))
        if kept is not None:
            return kept, True

        stopwatch = Stopwatch()
        built = task_export(self.benchmark, parameters, stopwatch, draws)
        if isinstance(built, UnfilledTask):
            # Not kept: the config may not change under the server, but an
            # unfilled task is rare and its message is cheap to redo.
            return built
        made = _kept_task(built, stopwatch)
        self._tasks.put((parameters, draws), made)

        return made, False

    def _listing(self, query: dict[str, list[str]]) -> Response:
        """The batch the query's directory holds: its seed and its tasks."""

        # Read on every request: a batch being written changes under the
        # server.
        try:
            listing = list_batch(self.benchmark, _directory(query))
        except SavedTaskError as error:
            raise Refused(str(error)) from error

        answer = {
            "batch_seed": listing.batch_seed,
            "complete": listing.complete,
            "tasks": [
                {
                    "cell": cell_form(task.cell),
                    "index": task.index,
                    "filled": task.filled,
                }
                for task in listing.tasks
            ],
        }

        return Response(HTTPStatus.OK, JSON, json.dumps(answer).encode())

    def _grid(self) -> Response:
        """Every axis's levels, the draws cap and the batch to list at start."""

        config = self.benchmark.config
        grid = config.grid
        levels = {
            "num_sessions": grid.num_sessions,
            "versions": grid.versions,
            "mode": grid.mode,
            "lures": grid.lures,
            "status": grid.status,
            "hops": grid.hops,
            "backbone_draws": config.challenge.backbone_draws,
            "batch": None if self.batch is None else str(self.batch),
        }

        return Response(HTTPStatus.OK, JSON, json.dumps(levels).encode())


def _kept_task(built: TaskExport, stopwatch: Stopwatch) -> KeptTask:
    """The built task as kept: its export's body, times and comparands."""

    return KeptTask(
        json.dumps(built.export).encode(),
        stopwatch.spent,
        built.target_spec,
        built.evaluation_key,
    )


def _comparison(saved: SavedTask, rebuilt: KeptTask) -> dict[str, Json]:
    """Whether the rebuild matches the saved task, and each field it doesn't."""

    target_spec = _differing(saved.target_spec, rebuilt.target_spec)
    evaluation_key = _differing(saved.evaluation_key, rebuilt.evaluation_key)

    return {
        "matches": not target_spec and not evaluation_key,
        "target_spec": target_spec,
        "evaluation_key": evaluation_key,
    }


def _differing[T: TargetSpec | EvaluationKey](
    saved: T, rebuilt: T
) -> list[Json]:
    """The names of the top-level fields the two hold unequal, in order."""

    return [
        each.name
        for each in fields(saved)
        if getattr(saved, each.name) != getattr(rebuilt, each.name)
    ]


def _directory(query: dict[str, list[str]]) -> Path:
    """The query's batch directory; refused if it names none."""

    directory = _first_value(query, "dir", "")
    if not directory:
        raise Refused("dir needs a batch directory's path")

    return Path(directory)


def _index(query: dict[str, list[str]]) -> int:
    """The query's task index; refused if left out or not a whole number."""

    text = _first_value(query, "index", "")
    if not WHOLE_NUMBER.fullmatch(text):
        raise Refused(f"index needs a whole number of 0 or more: {text!r}")

    return int(text)


def _seed(query: dict[str, list[str]], name: str) -> int:
    """The query's seed of that name, 0 if left out; refused if not one."""

    text = _first_value(query, name, str(DEFAULT_SEED))
    if not WHOLE_NUMBER.fullmatch(text):
        raise Refused(f"{name} needs a whole number of 0 or more: {text!r}")

    return int(text)


def _draws(query: dict[str, list[str]], cap: int) -> int:
    """The query's backbone draws, 1 if left out; refused outside 1 to cap."""

    text = _first_value(query, "draws", str(DEFAULT_DRAWS))
    if not WHOLE_NUMBER.fullmatch(text) or not 1 <= int(text) <= cap:
        raise Refused(f"draws needs a whole number from 1 to {cap}: {text!r}")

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
