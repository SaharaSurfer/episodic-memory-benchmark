import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from mbench import challenge_report
from mbench.challenge.spec import ChallengeSpec
from mbench.config import CELL_AXES, BenchmarkConfig, Cell, Grid, Tiers
from mbench.packs.spec import LoadedPack
from mbench.saved_task import (
    BatchRefusedError,
    SavedTaskError,
    TaskFailedError,
    TaskInterruptedError,
    list_batch,
    write_batch,
)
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
from mbench.task_builder import build_batch

DEFAULT_SEEDS = 10
DEFAULT_TASKS = 1
DEFAULT_SEED = 0
DEFAULT_JOBS = 1

CATALOGUE = "catalogue"
CHALLENGE = "challenge"
BUILD = "build"

FAILED = 1
# The shell's status for a command stopped by Ctrl-C (128 + SIGINT).
INTERRUPTED = 130


class CellError(ValueError):
    """A cell option naming no cell of the config's grid."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the subcommand the arguments name; the exit status."""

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

    return _catalogue(benchmark, options)


def _with_subcommand(argv: Sequence[str] | None) -> list[str]:
    """The arguments, led by the catalogue subcommand when none is named."""

    args = list(sys.argv[1:] if argv is None else argv)

    # The command took no subcommand before the challenge one, so its
    # invocations still run; only a named subcommand or help passes as is.
    if args[:1] in ([CATALOGUE], [CHALLENGE], [BUILD], ["-h"], ["--help"]):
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
        benchmark, cells, options.tasks, options.seed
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
        complete_already = write_batch(
            benchmark,
            cells,
            options.tasks,
            options.seed,
            out,
            resume=options.resume,
            jobs=options.jobs,
        )
    # A batch file a resume can't read is refused like any other batch.
    except (
        CellError,
        BatchRefusedError,
        SavedTaskError,
        TaskFailedError,
    ) as error:
        return _fail(str(error))
    # The tasks before it stay whole, so the line says how to build the rest.
    except TaskInterruptedError as interrupt:
        return _fail(
            f"{interrupt}; the tasks before it stay in {out}, and --resume"
            " builds the rest",
            status=INTERRUPTED,
        )
    # An out directory that can't be made, say under a file, is the user's
    # to fix, so it gets a line rather than a traceback.
    except OSError as error:
        return _fail(f"{error.filename or out}: {error.strerror or error}")

    if complete_already:
        print(f"The batch in {out} is complete already; nothing to build")
        return 0

    # Counted from what the directory holds, so the line says what was saved.
    tasks = list_batch(benchmark, out).tasks
    unfilled = sum(not task.filled for task in tasks)
    print(f"Wrote {len(tasks)} tasks, {unfilled} unfilled, to {out}")

    return 0


def _cells(
    options: Sequence[Mapping[str, str]] | None, grid: Grid
) -> list[Cell]:
    """The cells the options name, or one per status for none."""

    first = grid.cells()[0]
    # The grid's first cell at each of its statuses, for a quick first run.
    if not options:
        return [
            Cell(first.num_sessions, replace(first.spec, status=status))
            for status in grid.status
        ]

    cells = [_cell(levels, grid, first) for levels in options]

    # A cell named twice would merge its tasks into one block.
    for index, cell in enumerate(cells):
        if cell in cells[:index]:
            raise CellError(f"a cell is named twice: {options[index]}")

    return cells


def _cell(levels: Mapping[str, str], grid: Grid, first: Cell) -> Cell:
    """The grid's cell with the named levels, the rest the first cell's."""

    named: dict[str, Any] = {}
    for axis in CELL_AXES:
        known = getattr(grid, axis)
        if axis not in levels:
            named[axis] = first.level(axis)
            continue

        # Each level is matched by how it is written, enumerations included.
        matching = [level for level in known if str(level) == levels[axis]]
        if not matching:
            written = ", ".join(str(level) for level in known)
            raise CellError(
                f"{axis} = {levels[axis]} is not a level of the grid"
                f" ({written})"
            )
        named[axis] = matching[0]

    num_sessions = named.pop("num_sessions")

    return Cell(num_sessions, ChallengeSpec(**named))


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
            "Measure the benchmark config's pack, or build a batch of tasks"
            f" and save it. With no subcommand, runs {CATALOGUE}."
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

    return parser


def _cell_options(parser: ArgumentParser) -> None:
    """Add the options naming a batch: its cells, tasks, seed and config."""

    parser.add_argument(
        "--cell",
        type=_assignments,
        action="append",
        metavar="AXIS=LEVEL[,AXIS=LEVEL...]",
        help=(
            "a cell to build, repeatable; an axis not named takes the grid's"
            f" first level (axes: {', '.join(CELL_AXES)}; default: the grid's"
            " first cell at each status)"
        ),
    )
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
