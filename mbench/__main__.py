import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from mbench import challenge_report
from mbench.batch_directory import batch_file
from mbench.build_pass import CompleteAlready, write_batch
from mbench.config import (
    CELL_AXES,
    BenchmarkConfig,
    Cell,
    Grid,
    Tiers,
    UnknownLevel,
)
from mbench.core.llm_client.client import LlmClient
from mbench.core.llm_client.real_client import (
    MissingApiKeyError,
    RealClient,
    api_key,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.packs.spec import LoadedPack
from mbench.pass_run import (
    PassStoppedError,
    TaskInterruptedError,
    Workers,
    refusing,
)
from mbench.render_pass import render_batch
from mbench.rendering.turn_loop import Broker
from mbench.scenario.catalogue import Scenario, catalogue, render
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.startup import (
    COMMITTED_CONFIG,
    Benchmark,
    BenchmarkLoadError,
    start_benchmark,
)
from mbench.task import BatchParameters, TaskPlace
from mbench.task_builder import build_batch

DEFAULT_SEEDS = 10
DEFAULT_TASKS = 1
DEFAULT_SEED = 0
DEFAULT_JOBS = 1

CATALOGUE = "catalogue"
CHALLENGE = "challenge"
BUILD = "build"
RENDER = "render"

FAILED = 1
# The shell's status for a command stopped by Ctrl-C (128 + SIGINT).
INTERRUPTED = 130

# Read from the working directory, where the command is run: dotenv's own
# search starts beside this file, or in the working directory under a tracer.
DOTENV = Path(".env")


class CellError(ValueError):
    """A cell option naming no cell of the config's grid."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the subcommand the arguments name; the exit status."""

    # Before anything is built; a variable already in the environment wins.
    load_dotenv(DOTENV)
    options = _parser().parse_args(_with_subcommand(argv))
    config_path: Path = options.config

    try:
        benchmark = start_benchmark(config_path)
    except BenchmarkLoadError as error:
        return _fail(str(error))

    if options.subcommand == CHALLENGE:
        return _challenge(benchmark, options)
    if options.subcommand == BUILD:
        return _build(benchmark, options)
    if options.subcommand == RENDER:
        return _render(benchmark, options)

    return _catalogue(benchmark, options)


def _with_subcommand(argv: Sequence[str] | None) -> list[str]:
    """The arguments, led by the catalogue subcommand when none is named."""

    args = list(sys.argv[1:] if argv is None else argv)

    # The command took no subcommand before the challenge one, so its
    # invocations still run; only a named subcommand or help passes as is.
    named = [CATALOGUE], [CHALLENGE], [BUILD], [RENDER], ["-h"], ["--help"]
    if args[:1] in named:
        return args

    return [CATALOGUE, *args]


def _catalogue(benchmark: Benchmark, options: Namespace) -> int:
    """Print the catalogue report of a batch of backbones; the exit status."""

    config, pack = benchmark.config, benchmark.pack
    seeds = range(options.seeds)
    batch = [_scenario(key, pack, config.tiers) for key in _keys(config, seeds)]

    print(_catalogue_heading(config, seeds))
    print(render(catalogue(batch, pack)), end="")

    return 0


def _challenge(benchmark: Benchmark, options: Namespace) -> int:
    """Print the challenge report of a batch of tasks; the exit status."""

    try:
        cells = _cells(options.cell, benchmark.config.grid)
    except CellError as error:
        return _fail(str(error))

    tasks, regeneration_log = build_batch(
        benchmark,
        BatchParameters(
            batch_seed=options.seed,
            cells=tuple(cells),
            tasks_per_cell=options.tasks,
        ),
    )

    batch = [
        (task.parameters, [draw.construction for draw in task.draws])
        for task in tasks
    ]
    report = challenge_report.challenge_report(batch, regeneration_log)

    print(
        f"Pack {benchmark.config.pack!r}, seed {options.seed},"
        f" {options.tasks} tasks per cell\n"
    )
    print(challenge_report.render(report), end="")

    return 0


def _build(benchmark: Benchmark, options: Namespace) -> int:
    """Write a batch of tasks to the out directory; the exit status."""

    out: Path = options.out

    try:
        cells = _cells(options.cell, benchmark.config.grid)
    except CellError as error:
        return _fail(str(error))

    try:
        result = write_batch(
            benchmark,
            BatchParameters(
                batch_seed=options.seed,
                cells=tuple(cells),
                tasks_per_cell=options.tasks,
            ),
            out,
            resume=options.resume,
            jobs=options.jobs,
        )
    except PassStoppedError as error:
        return _fail(str(error))
    # The tasks before it stay whole, so the line says how to build the rest.
    except TaskInterruptedError as interrupt:
        return _fail(
            f"{interrupt}; the tasks before it stay in {out}, and --resume"
            " builds the rest",
            status=INTERRUPTED,
        )

    if isinstance(result, CompleteAlready):
        print(f"The batch in {out} is complete already; nothing to build")
        return 0

    tasks = len(result.built) + len(result.skipped)
    print(f"Wrote {tasks} tasks, {len(result.unfilled)} unfilled, to {out}")

    return 0


def _render(benchmark: Benchmark, options: Namespace) -> int:
    """Render a built batch's tasks to their dialogues; the exit status."""

    batch: Path = options.batch
    recordings: Path = options.recordings

    try:
        cells = (
            None
            if options.cell is None
            else _cells(options.cell, benchmark.config.grid)
        )
    except CellError as error:
        return _fail(str(error))

    # Checked here, not in the client a test replaces, and before any
    # refusal, so a run without the key stops before its first task.
    if not options.strict:
        try:
            api_key()
        except MissingApiKeyError as error:
            return _fail(
                f"{error}; set it in the environment or in {DOTENV} in the"
                " working directory, or replay with --strict"
            )

    # Refused before a client is built, as the pass refuses before a call.
    if recordings.exists() and not recordings.is_dir():
        return _fail(f"{recordings}: is not a directory")

    # Strict replay builds no real client, so a release rebuilds with no key
    # and no call: a missing recording is an error naming its cassette.
    client = RecordingClient(
        None if options.strict else real_client(), recordings
    )

    try:
        places = _chosen_places(batch, cells, options.tasks)
        with _threads(options.jobs) as workers:
            summary = render_batch(
                benchmark,
                batch,
                places=places,
                renderer=Broker(benchmark.config.broker),
                client=client,
                workers=workers,
            )
    except PassStoppedError as error:
        return _fail(str(error))
    # A run takes every task not marked rendered, so a rerun is the resume.
    except TaskInterruptedError as interrupt:
        return _fail(
            f"{interrupt}; the tasks before it stay rendered in {batch}, and"
            " a rerun renders the rest",
            status=INTERRUPTED,
        )

    print(
        f"Rendered {len(summary.rendered)} tasks,"
        f" {len(summary.render_failed)} render-failed,"
        f" {len(summary.skipped)} done already,"
        f" {len(summary.unfilled)} unfilled, in {batch}"
    )

    return 0


def _chosen_places(
    batch: Path, cells: Sequence[Cell] | None, tasks: int | None
) -> list[TaskPlace] | None:
    """The places the options choose, or None for every one of the batch."""

    if cells is None and tasks is None:
        return None

    with refusing(batch):
        found = batch_file(batch)
    # The pass refuses a directory holding no batch before it reads a place.
    if found is None:
        return []

    # A place the batch doesn't hold is refused by the pass, so a cell not in
    # it, or a count above the batch's, is named rather than left out.
    batch_parameters = found.parameters
    chosen = replace(
        batch_parameters,
        cells=batch_parameters.cells if cells is None else tuple(cells),
        tasks_per_cell=batch_parameters.tasks_per_cell
        if tasks is None
        else tasks,
    )
    return [place for place, _ in chosen.tasks()]


def real_client() -> LlmClient:
    """The client that calls the provider; a test puts a fake in its place."""

    return RealClient()


@contextmanager
def _threads(jobs: int) -> Iterator[Workers | None]:
    """Workers of that many threads, or none to run in this one."""

    if jobs == 1:
        yield None
        return

    # Threads, not processes: the jobs wait on calls, and they share the one
    # recording client, which keeps no cassette open twice.
    with ThreadPoolExecutor(jobs) as pool:
        yield Workers(pool, jobs)


def _cells(
    options: Sequence[Mapping[str, str]] | None, grid: Grid
) -> list[Cell]:
    """The cells the options name, or one per status for none."""

    # The grid's first cell at each of its statuses, for a quick first run.
    if not options:
        return [grid.cell({"status": str(status)}) for status in grid.status]

    cells = [_cell(levels, grid) for levels in options]

    # A cell named twice would merge its tasks into one block.
    for index, cell in enumerate(cells):
        if cell in cells[:index]:
            raise CellError(f"a cell is named twice: {options[index]}")

    return cells


def _cell(levels: Mapping[str, str], grid: Grid) -> Cell:
    """The grid's cell with the named levels, the rest at their first."""

    try:
        return grid.cell(levels)
    except UnknownLevel as error:
        raise CellError(str(error)) from error


def _keys(config: BenchmarkConfig, seeds: range) -> list[ScenarioKey]:
    """One key per (seed, `num_sessions` level), seed by seed."""

    return [
        ScenarioKey(seed, level)
        for seed in seeds
        for level in config.grid.num_sessions
    ]


def _scenario(key: ScenarioKey, pack: LoadedPack, tiers: Tiers) -> Scenario:
    """The backbone the key decides, as the catalogue report reads it."""

    base_log, _, report = generate(key, pack, tiers, Uniform())

    return key, base_log, report


def _catalogue_heading(config: BenchmarkConfig, seeds: range) -> str:
    """The line saying which batch the catalogue report below measures."""

    levels = ", ".join(str(level) for level in config.grid.num_sessions)

    return (
        f"Pack {config.pack!r}, seeds {seeds.start} to {seeds.stop - 1},"
        f" num_sessions {levels}\n"
    )


def _parser() -> ArgumentParser:
    """The command's subcommands and their options."""

    parser = ArgumentParser(
        prog="python -m mbench",
        description=(
            "Measure the benchmark config's pack, build a batch of tasks and"
            " save it, or render a saved batch. With no subcommand, runs"
            f" {CATALOGUE}."
        ),
    )
    subcommands = parser.add_subparsers(dest="subcommand", required=True)

    catalogue_parser = subcommands.add_parser(
        CATALOGUE,
        description=(
            "Generate one backbone per (seed, num_sessions level) of the"
            " benchmark config and print the catalogue report. Writes"
            " nothing."
        ),
    )
    catalogue_parser.add_argument(
        "--seeds",
        type=_positive,
        default=DEFAULT_SEEDS,
        help=f"how many seeds, from 0 (default {DEFAULT_SEEDS})",
    )
    _config_option(catalogue_parser)

    challenge_parser = subcommands.add_parser(
        CHALLENGE,
        description=(
            "Build a batch of tasks for the chosen cells and print the"
            " challenge report. Writes nothing."
        ),
    )
    _cell_options(challenge_parser)

    build_parser = subcommands.add_parser(
        BUILD,
        description=(
            "Build a batch of tasks for the chosen cells and save it to a"
            " directory."
        ),
    )
    _cell_options(build_parser)
    build_parser.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help=(
            "the directory to save the batch to, missing or empty unless"
            " resuming; point it outside the repository, which would track"
            " every file"
        ),
    )
    build_parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "go on with the stopped batch in --out, which must have the same"
            " cells, tasks and seed: skip every task already saved and build"
            " the rest. It can't tell that the code or a config changed since"
            " the batch began, so a release is built from clean"
        ),
    )
    build_parser.add_argument(
        "--jobs",
        type=_positive,
        default=DEFAULT_JOBS,
        help=(
            "how many worker processes build tasks at once; the batch is the"
            f" same for any number (default {DEFAULT_JOBS}, in this process)"
        ),
    )

    render_parser = subcommands.add_parser(
        RENDER,
        description=(
            "Render each task of a built batch to its dialogue, answering"
            " every LLM call from the recording store and recording each new"
            " one there. Takes every task not yet rendered."
        ),
    )
    render_parser.add_argument(
        "--batch",
        type=Path,
        required=True,
        metavar="DIR",
        help="the directory of a complete batch, as build saved it",
    )
    render_parser.add_argument(
        "--recordings",
        type=Path,
        required=True,
        metavar="DIR",
        help=(
            "the recording store: a directory kept outside the repository,"
            " made on the first call if missing"
        ),
    )
    render_parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "strict replay: answer every call from the store and make none;"
            " a missing recording is an error naming its cassette"
        ),
    )
    _cell_option(render_parser, "render", "every cell of the batch")
    render_parser.add_argument(
        "--tasks",
        type=_positive,
        metavar="K",
        help=(
            "render only the first K tasks of each chosen cell; a later run"
            " without it renders the rest (default: every task)"
        ),
    )
    render_parser.add_argument(
        "--jobs",
        type=_positive,
        default=DEFAULT_JOBS,
        help=(
            "how many threads render tasks at once"
            f" (default {DEFAULT_JOBS}, in this thread)"
        ),
    )
    _config_option(render_parser)

    return parser


def _cell_options(parser: ArgumentParser) -> None:
    """Add the options naming a batch: its cells, tasks, seed and config."""

    _cell_option(parser, "build", "the grid's first cell at each status")
    parser.add_argument(
        "--tasks",
        type=_positive,
        default=DEFAULT_TASKS,
        help=f"tasks per cell (default {DEFAULT_TASKS})",
    )
    parser.add_argument(
        "--seed",
        type=_whole,
        default=DEFAULT_SEED,
        help=f"the seed the task seeds fork from (default {DEFAULT_SEED})",
    )
    _config_option(parser)


def _cell_option(parser: ArgumentParser, verb: str, default: str) -> None:
    """Add the repeatable option naming a cell to work on."""

    parser.add_argument(
        "--cell",
        type=_assignments,
        action="append",
        metavar="AXIS=LEVEL[,AXIS=LEVEL...]",
        help=(
            f"a cell to {verb}, repeatable; an axis not named takes the"
            f" grid's first level (axes: {', '.join(CELL_AXES)}; default:"
            f" {default})"
        ),
    )


def _config_option(parser: ArgumentParser) -> None:
    """Add the option naming the benchmark config."""

    parser.add_argument(
        "--config",
        type=Path,
        default=COMMITTED_CONFIG,
        help="the benchmark config (default: the committed benchmark.toml)",
    )


def _assignments(text: str) -> dict[str, str]:
    """The axis levels a cell option names, read from the option."""

    levels: dict[str, str] = {}

    for part in text.split(","):
        axis, equals, level = part.partition("=")
        axis, level = axis.strip(), level.strip()
        if not equals or not level:
            raise ArgumentTypeError(f"needs AXIS=LEVEL: {part!r}")
        if axis not in CELL_AXES:
            raise ArgumentTypeError(
                f"no axis {axis!r}; the axes are {', '.join(CELL_AXES)}"
            )
        if axis in levels:
            raise ArgumentTypeError(f"{axis} is named twice: {text!r}")
        levels[axis] = level

    return levels


def _positive(text: str) -> int:
    """A whole number of one or more, read from an option."""

    number = _number(text)

    if number < 1:
        raise ArgumentTypeError(f"needs a whole number of 1 or more: {text!r}")

    return number


def _whole(text: str) -> int:
    """A whole number of zero or more, read from an option."""

    number = _number(text)

    if number < 0:
        raise ArgumentTypeError(f"needs a whole number of 0 or more: {text!r}")

    return number


def _number(text: str) -> int:
    """The whole number written, or -1 for anything else."""

    try:
        return int(text)
    except ValueError:
        # Not a number reads as below every bound, so both mistakes get the
        # one message.
        return -1


def _fail(message: str, status: int = FAILED) -> int:
    """Say what went wrong on standard error; the failing exit status."""

    print(f"error: {message}", file=sys.stderr)

    return status


if __name__ == "__main__":
    sys.exit(main())
