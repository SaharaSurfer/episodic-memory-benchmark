import sys
import tomllib
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from time import sleep

from dotenv import load_dotenv

from mbench import challenge_report
from mbench.build_pass import CompleteAlready, write_batch
from mbench.config import (
    CELL_AXES,
    BenchmarkConfig,
    Cell,
    Grid,
    Tiers,
    UnknownLevel,
)
from mbench.core.llm_client.batch_transport import BatchTransport
from mbench.core.llm_client.client import LlmClient, LlmClientError
from mbench.core.llm_client.real_batch_transport import RealBatchTransport
from mbench.core.llm_client.real_client import MissingApiKeyError, RealClient
from mbench.core.llm_client.recording import (
    RecordingClient,
    RecordingStoreError,
)
from mbench.evaluation.batch_path import (
    Collected,
    Ended,
    PendingBatchError,
    Waiting,
)
from mbench.evaluation.cost_report import (
    TASKS_PER_LEVEL,
    cost_report,
    cost_text,
    projection,
    projection_text,
    render_usages,
)
from mbench.evaluation.dry_run import dry_run, dry_run_text
from mbench.evaluation.evaluation_config import (
    COMMITTED_EVALUATION_CONFIG,
    BadEvaluationConfig,
    CallPath,
    EvaluationConfig,
    SubjectSettings,
    load_evaluation_config,
)
from mbench.evaluation.pooled_runs import BatchRun, read_runs
from mbench.evaluation.round_report import (
    report_text,
    round_report,
    save_report,
)
from mbench.evaluation.run import (
    EvaluationSummary,
    UnknownSubjectError,
    choose_subjects,
    evaluate_batch,
)
from mbench.evaluation.run_directory import (
    REPORT_FILE,
    PendingBatch,
    RunFileError,
    read_pending_batch,
)
from mbench.evaluation.subject_texts import (
    SubjectTextError,
    SubjectTexts,
    load_subject_texts,
)
from mbench.packs.spec import LoadedPack
from mbench.pass_run import (
    PassStoppedError,
    TaskFailedError,
    TaskInterruptedError,
    Workers,
)
from mbench.render_pass import render_batch
from mbench.rendering.broker import Broker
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
from mbench.task import BatchParameters, CellsAndCount
from mbench.task_builder import build_batch
from mbench.tuning_list import (
    COMMITTED_TUNING_LIST,
    TUNING_TASKS_PER_CELL,
    BadTuningList,
    load_tuning_list,
)

DEFAULT_SEEDS = 10
DEFAULT_TASKS = 1
DEFAULT_SEED = 0
DEFAULT_JOBS = 1

CATALOGUE = "catalogue"
CHALLENGE = "challenge"
BUILD = "build"
RENDER = "render"
EVALUATE = "evaluate"
REPORT = "report"
COST = "cost"

FAILED = 1
# The shell's status for a command stopped by Ctrl-C (128 + SIGINT).
INTERRUPTED = 130
# An evaluation that did all it can while a batch is pending, or after one
# ended with no rows: a rerun goes on, collecting the batch once it
# finishes or submitting the ended one's requests again (sysexits' "try
# again later").
BATCH_PENDING = 75
# How long `evaluate --wait` waits between looks at a pending batch.
POLL_SECONDS = 60

# Read from the working directory, where the command is run: dotenv's own
# search starts beside this file, or in the working directory under a tracer.
DOTENV = Path(".env")


class CellError(ValueError):
    """A cell option naming no cell of the config's grid."""


class StartError(Exception):
    """A run that cannot start: an option, a config, the key or the store."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the subcommand the arguments name; the exit status."""

    # Before anything is built; a variable already in the environment wins.
    load_dotenv(DOTENV)
    parser = _parser()
    options = parser.parse_args(_with_subcommand(argv))
    config_path: Path = options.config
    if options.subcommand == BUILD:
        _refuse_options_beside_the_tuning_list(parser, options)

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
    if options.subcommand == EVALUATE:
        return _evaluate(benchmark, options)
    if options.subcommand == REPORT:
        return _report(options)
    if options.subcommand == COST:
        return _cost(options)

    return _catalogue(benchmark, options)


def _with_subcommand(argv: Sequence[str] | None) -> list[str]:
    """The arguments, led by the catalogue subcommand when none is named."""

    args = list(sys.argv[1:] if argv is None else argv)

    # The command took no subcommand before the challenge one, so its
    # invocations still run; only a named subcommand or help passes as is.
    named = [
        CATALOGUE,
        CHALLENGE,
        BUILD,
        RENDER,
        EVALUATE,
        REPORT,
        COST,
        "-h",
        "--help",
    ]
    if args[:1] in [[name] for name in named]:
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

    tasks_per_cell = _tasks_per_cell(options)

    try:
        cells = _cells(options.cell, benchmark.config.grid)
    except CellError as error:
        return _fail(str(error))

    tasks, regeneration_log = build_batch(
        benchmark,
        BatchParameters(
            batch_seed=options.seed,
            cells=tuple(cells),
            tasks_per_cell=tasks_per_cell,
        ),
    )

    batch = [
        (task.parameters, [draw.construction for draw in task.draws])
        for task in tasks
    ]
    report = challenge_report.challenge_report(batch, regeneration_log)

    print(
        f"Pack {benchmark.config.pack!r}, seed {options.seed},"
        f" {tasks_per_cell} tasks per cell\n"
    )
    print(challenge_report.render(report), end="")

    return 0


def _refuse_options_beside_the_tuning_list(
    parser: ArgumentParser, options: Namespace
) -> None:
    """End the run, as a usage error, if build names cells beside a list."""

    # The list names its cells and takes one task from each, so neither
    # option has anything left to say.
    if options.tuning_list is None:
        return
    for option, given in [("--cell", options.cell), ("--tasks", options.tasks)]:
        if given is not None:
            parser.error(f"argument --tuning-list: not allowed with {option}")


def _build(benchmark: Benchmark, options: Namespace) -> int:
    """Write a batch of tasks to the out directory; the exit status."""

    out: Path = options.out
    grid = benchmark.config.grid

    try:
        if options.tuning_list is None:
            cells = tuple(_cells(options.cell, grid))
            tasks_per_cell = _tasks_per_cell(options)
        else:
            cells = _tuning_cells(options.tuning_list, grid)
            tasks_per_cell = TUNING_TASKS_PER_CELL
    except CellError as error:
        return _fail(str(error))

    try:
        result = write_batch(
            benchmark,
            BatchParameters(
                batch_seed=options.seed,
                cells=cells,
                tasks_per_cell=tasks_per_cell,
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
        places = _places(options, benchmark.config.grid)
        client = _recording_client(options.strict, recordings)
    except (CellError, StartError) as error:
        return _fail(str(error))

    try:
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


def _evaluate(benchmark: Benchmark, options: Namespace) -> int:
    """Have the Subjects answer a rendered batch into a run; the status."""

    out: Path = options.out
    resume_hint = (
        f"the units answered stay in {out}, and a rerun answers the rest"
    )

    # Every option, both configs, the key and the store before the batch is
    # read, so a run that can't start says so before any unit's work.
    try:
        places = _places(options, benchmark.config.grid)
        config = _evaluation_config(options.evaluation_config)
        chosen = choose_subjects(config, options.subject)
        texts = load_subject_texts()
    except (
        CellError,
        StartError,
        SubjectTextError,
        UnknownSubjectError,
    ) as error:
        return _fail(str(error))

    if options.dry_run:
        return _dry_run(benchmark, options, config, texts, places)

    # Strict replay submits nothing, so it needs no transport; nor does a
    # run whose Subjects all answer call by call.
    batched = any(subject.path is CallPath.BATCH for subject in chosen)
    try:
        client = _recording_client(options.strict, options.recordings)
        transport = (
            _batch_transport() if batched and not options.strict else None
        )
    except StartError as error:
        return _fail(str(error))

    # Strict replay leaves a batch pending alone, so a stop names none.
    with_pending = () if options.strict else chosen
    try:
        with _threads(options.jobs) as workers:
            summary = evaluate_batch(
                benchmark,
                config,
                texts,
                options.batch,
                out,
                client,
                workers,
                places=places,
                subjects=options.subject,
                transport=transport,
                between_polls=_say_and_wait if options.wait else None,
            )
    # Each stop names the batches pending, so a paid one is never only in
    # its file.
    except TaskFailedError as error:
        return _fail(
            f"{error}; {resume_hint}{_pending_note(out, with_pending)}"
        )
    except (PassStoppedError, PendingBatchError) as error:
        return _fail(f"{error}{_pending_note(out, with_pending)}")
    except LlmClientError as error:
        return _fail(
            f"the Batch API failed: {error}; every batch submitted is saved"
            f" in {out}, and a rerun goes on from there"
            f"{_pending_note(out, with_pending)}"
        )
    # A unit's answer file is its done mark, so a rerun is the resume.
    except TaskInterruptedError as interrupt:
        return _fail(
            f"{interrupt}; {resume_hint}{_pending_note(out, with_pending)}",
            status=INTERRUPTED,
        )
    # Outside the units, while the batches are submitted, collected or
    # waited on.
    except KeyboardInterrupt:
        return _fail(
            f"interrupted; {resume_hint}{_pending_note(out, with_pending)}",
            status=INTERRUPTED,
        )

    print(
        f"Answered {len(summary.answered)} units,"
        f" {len(summary.skipped)} done already; left out"
        f" {len(summary.unfilled)} unfilled tasks and"
        f" {len(summary.render_failed)} render-failed; in {out}"
    )

    return _batches_status(summary)


def _pending_note(out: Path, chosen: Sequence[SubjectSettings]) -> str:
    """The batches the run holds pending, for a stop's message; or nothing."""

    pending = []
    for subject in chosen:
        # Best effort: the stop being reported matters more than a file
        # that can't be read.
        try:
            batch = read_pending_batch(out, subject.name)
        except RunFileError:
            continue
        if batch is not None:
            pending.append(f"subject {batch.subject}'s {batch.batch_id}")
    if not pending:
        return ""

    return (
        f"; batches pending: {', '.join(pending)}; once they finish, a rerun"
        " collects them"
    )


def _batches_status(summary: EvaluationSummary) -> int:
    """Say what became of the batches and how to collect any; the status."""

    collect = "once it finishes, rerun the command to collect it"
    outcome = summary.batches
    for seen in outcome.seen:
        if seen.submitted:
            submitted = (
                f"Submitted subject {seen.pending.subject}'s"
                f" {len(seen.pending.custom_ids)} requests as batch"
                f" {seen.pending.batch_id}"
            )
            print(
                f"{submitted}; {collect}"
                if isinstance(seen.end, Waiting)
                else submitted
            )
    for seen in outcome.seen:
        if isinstance(seen.end, Collected):
            print(
                f"Collected subject {seen.pending.subject}'s batch"
                f" {seen.pending.batch_id} into its cassettes"
            )
    for seen in outcome.waiting:
        if not seen.submitted:
            print(
                f"Subject {seen.pending.subject}'s batch"
                f" {seen.pending.batch_id} is pending; {collect}"
            )
    for seen in outcome.seen:
        if isinstance(seen.end, Ended):
            print(
                f"Subject {seen.pending.subject}'s batch"
                f" {seen.pending.batch_id} ended {seen.end.status} with no"
                " rows; rerun the command to submit its requests again"
            )

    # An ended batch's units, like a pending one's, are answered only by a
    # later run.
    return BATCH_PENDING if outcome.pending else 0


def _say_and_wait(pending: PendingBatch) -> None:
    """Say the batch is still running, and wait before it is looked at again."""

    print(
        f"Subject {pending.subject}'s batch {pending.batch_id} is still"
        f" running; looking again in {POLL_SECONDS} seconds",
        flush=True,
    )
    sleep(POLL_SECONDS)


def _dry_run(
    benchmark: Benchmark,
    options: Namespace,
    config: EvaluationConfig,
    texts: SubjectTexts,
    places: CellsAndCount | None,
) -> int:
    """Print what evaluating the batch would call; the exit status."""

    # No real client and no key: the dry run reads the store as strict
    # replay does, so a run can be approved before the key is set.
    try:
        estimate = dry_run(
            benchmark,
            config,
            texts,
            options.batch,
            options.out,
            options.recordings,
            places=places,
            subjects=options.subject,
        )
    except (RecordingStoreError, PassStoppedError) as error:
        return _fail(str(error))

    print(dry_run_text(estimate), end="")

    return 0


def _report(options: Namespace) -> int:
    """Print how the Subjects answered the runs, pooled; the status."""

    try:
        pairs = _batch_runs(options.batch, options.run)
        config = _evaluation_config(options.evaluation_config)
        read = read_runs(config, pairs)
        report = round_report(config, read)
    except (StartError, PassStoppedError) as error:
        return _fail(str(error))

    print(report_text(report), end="")
    # After the text, so a run that can't be written to still gets it.
    try:
        save_report(report)
    except PassStoppedError as error:
        return _fail(str(error))

    return 0


def _cost(options: Namespace) -> int:
    """Print what the runs' answers cost per task, pooled; the status."""

    try:
        pairs = _batch_runs(options.batch, options.run)
        config = _evaluation_config(options.evaluation_config)
        read = read_runs(config, pairs)
        usages = render_usages(options.recordings, read.rendered)
        report = cost_report(config, read, usages)
    except (StartError, PassStoppedError) as error:
        return _fail(str(error))

    projected = projection(config, report, options.levels or report.levels)
    print(cost_text(report), end="")
    print()
    print(projection_text(projected, options.budget_left), end="")

    return 0


def _batch_runs(
    batches: Sequence[Path], runs: Sequence[Path]
) -> list[BatchRun]:
    """Each batch with the run given in its place among the runs."""

    if len(batches) != len(runs):
        raise StartError(
            "give one --run per --batch, in the same order:"
            f" {_count(len(batches), 'batch', 'batches')} and"
            f" {_count(len(runs), 'run', 'runs')}"
        )

    return [
        BatchRun(batch, run) for batch, run in zip(batches, runs, strict=True)
    ]


def _count(count: int, one: str, more: str) -> str:
    """The count with its noun, singular for one."""

    return f"{count} {one if count == 1 else more}"


def _places(options: Namespace, grid: Grid) -> CellsAndCount | None:
    """The tasks the cell and count options choose; None for every one."""

    if options.cell is None and options.tasks is None:
        return None

    cells = None if options.cell is None else tuple(_cells(options.cell, grid))

    return CellsAndCount(cells, options.tasks)


def _recording_client(strict: bool, recordings: Path) -> RecordingClient:
    """The client over the recording store, calling out unless strict."""

    # The key, then the store, before the batch is read, so a run without
    # the key stops before its first task. Strict replay builds no real
    # client, so a release rebuilds with no key and no call: a missing
    # recording is an error naming its cassette.
    try:
        return RecordingClient(None if strict else real_client(), recordings)
    except MissingApiKeyError as error:
        raise _key_missing(error) from error
    except RecordingStoreError as error:
        raise StartError(str(error)) from error


def _evaluation_config(path: Path) -> EvaluationConfig:
    """The evaluation config in the file, or why it can't be read."""

    try:
        return load_evaluation_config(path)
    except OSError as error:
        raise StartError(f"{path}: {error.strerror or error}") from error
    except tomllib.TOMLDecodeError as error:
        raise StartError(f"{path}: not TOML: {error}") from error
    except BadEvaluationConfig as error:
        raise StartError(f"{path}: {error}") from error


def real_client() -> LlmClient:
    """The client that calls the provider; a test puts a fake in its place."""

    return RealClient()


def _batch_transport() -> BatchTransport:
    """The transport for batch-path Subjects, or why it can't be built."""

    try:
        return real_batch_transport()
    except MissingApiKeyError as error:
        raise _key_missing(error) from error


def _key_missing(error: MissingApiKeyError) -> StartError:
    """The start error for a missing key, saying where to set it."""

    return StartError(
        f"{error}; set it in the environment or in {DOTENV} in the working"
        " directory, or replay with --strict"
    )


def real_batch_transport() -> BatchTransport:
    """The transport that submits to the Batch API; a test fakes it."""

    return RealBatchTransport()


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


def _tuning_cells(path: Path, grid: Grid) -> tuple[Cell, ...]:
    """The cells of the tuning list at the path, at the grid's levels."""

    # Said as the config's own faults are: the file, then what is wrong.
    try:
        return load_tuning_list(path, grid)
    except OSError as error:
        raise CellError(f"{path}: {error.strerror or error}") from error
    except tomllib.TOMLDecodeError as error:
        raise CellError(f"{path}: not TOML: {error}") from error
    except BadTuningList as error:
        raise CellError(f"{path}: {error}") from error


def _tasks_per_cell(options: Namespace) -> int:
    """The tasks per cell the options name, or the default."""

    # The option has no default of its own, so build can tell it was given.
    tasks: int | None = options.tasks

    return DEFAULT_TASKS if tasks is None else tasks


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
            " save it, render a saved batch, evaluate a rendered one, or"
            " report an evaluation and what it cost. With no subcommand,"
            f" runs {CATALOGUE}."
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
        "--tuning-list",
        type=Path,
        metavar="FILE",
        help=(
            "build a tuning round's batch: one task from each cell the list"
            " names, in its order, each num_sessions rank read as the"
            " config's level; not with --cell or --tasks (the committed list"
            f" is {COMMITTED_TUNING_LIST.name})"
        ),
    )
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
    _recording_options(render_parser)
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

    evaluate_parser = subcommands.add_parser(
        EVALUATE,
        description=(
            "Have each Subject of the evaluation config answer each task of a"
            " rendered batch under every condition, writing one scored answer"
            " file per task and Subject to the run directory. Answers every"
            " LLM call from the recording store and records each new one"
            " there. Takes every task and Subject not yet answered."
        ),
    )
    evaluate_parser.add_argument(
        "--batch",
        type=Path,
        required=True,
        metavar="DIR",
        help="the directory of a rendered batch, as render left it",
    )
    evaluate_parser.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help=(
            "the run directory: missing, or a run of the same batch to go on"
            " with; anywhere but inside the batch"
        ),
    )
    _recording_options(evaluate_parser)
    evaluate_parser.add_argument(
        "--subject",
        action="append",
        metavar="NAME",
        help=(
            "a Subject to answer, by its name in the evaluation config,"
            " repeatable (default: every Subject)"
        ),
    )
    _cell_option(evaluate_parser, "evaluate", "every cell of the batch")
    evaluate_parser.add_argument(
        "--tasks",
        type=_positive,
        metavar="K",
        help=(
            "answer only the first K tasks of each chosen cell; a later run"
            " without it answers the rest (default: every task)"
        ),
    )
    evaluate_parser.add_argument(
        "--jobs",
        type=_positive,
        default=DEFAULT_JOBS,
        help=(
            "how many threads answer at once, each a task and Subject"
            f" (default {DEFAULT_JOBS}, in this thread)"
        ),
    )
    evaluate_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "make every check a run makes, then print per Subject the units"
            " done, the calls recorded and to make, the bytes to send and the"
            " largest request against its limit; writes nothing, calls"
            " nothing and needs no key"
        ),
    )
    evaluate_parser.add_argument(
        "--wait",
        action="store_true",
        help=(
            "once the sync Subjects are answered, wait for each batch pending,"
            f" looking every {POLL_SECONDS} seconds, then collect it and"
            " answer its Subject's tasks; Ctrl-C stops the wait and leaves the"
            " batch to a later run (default: leave it to a later run)"
        ),
    )
    _evaluation_config_option(evaluate_parser)
    _config_option(evaluate_parser)

    report_parser = subcommands.add_parser(
        REPORT,
        description=(
            "Print how each Subject of the evaluation config answered the"
            " tasks of one or more evaluation runs, pooled: accuracy, answer"
            " classes, citations, the level curve, the stopping rule's"
            " readings, the tasks left out and the units not yet answered."
            " Reads the runs' answer files, calls nothing, and writes the"
            f" numbers to {REPORT_FILE} in the first run."
        ),
    )
    _pair_options(report_parser)

    cost_parser = subcommands.add_parser(
        COST,
        description=(
            "Print what each Subject of the evaluation config's answers to"
            " the tasks of one or more evaluation runs cost, pooled: per"
            " condition and num_sessions level, the mean input, output,"
            " reasoning and context tokens and dollars per task, and how many"
            " calls reported no cost and were priced from the config, at half"
            " for a batch-path Subject, or reported no usage and were left"
            " out; and the render cost per session at each level, from the"
            " render cassettes of the tasks answered, naming any task with"
            " none. Then all of it projected to num_sessions levels at"
            f" {TASKS_PER_LEVEL} tasks each, input tokens taken as linear in"
            " num_sessions, evaluation and render apart and summed, against"
            " the budget left if given. Reads the runs' answer files and the"
            " recording store and calls nothing. Writes nothing."
        ),
    )
    _pair_options(cost_parser)
    cost_parser.add_argument(
        "--recordings",
        type=Path,
        required=True,
        metavar="DIR",
        help="the recording store the batches were rendered with",
    )
    cost_parser.add_argument(
        "--levels",
        type=_positive,
        nargs="+",
        metavar="N",
        help=(
            "the num_sessions levels to project the cost to, measured or not"
            " (default: the levels of the batches)"
        ),
    )
    cost_parser.add_argument(
        "--budget-left",
        type=_dollars,
        metavar="DOLLARS",
        help=(
            "the dollars left of the budget, to compare the projected total"
            " with; when it's over, each Subject's share is printed"
        ),
    )

    return parser


def _pair_options(parser: ArgumentParser) -> None:
    """Add the options naming the batches, their runs and both configs."""

    parser.add_argument(
        "--batch",
        type=Path,
        action="append",
        required=True,
        metavar="DIR",
        help=(
            "the directory of a batch a run answers; given again for each"
            " batch pooled, such as an extension"
        ),
    )
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        required=True,
        metavar="DIR",
        help=(
            "a run directory, as evaluate left it; one per --batch, in the"
            " same order"
        ),
    )
    _evaluation_config_option(parser)
    _config_option(parser)


def _recording_options(parser: ArgumentParser) -> None:
    """Add the options naming the recording store and strict replay."""

    parser.add_argument(
        "--recordings",
        type=Path,
        required=True,
        metavar="DIR",
        help=(
            "the recording store: a directory kept outside the repository,"
            " made on the first call if missing"
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "strict replay: answer every call from the store and make none;"
            " a missing recording is an error naming its cassette"
        ),
    )


def _cell_options(parser: ArgumentParser) -> None:
    """Add the options naming a batch: its cells, tasks, seed and config."""

    _cell_option(parser, "build", "the grid's first cell at each status")
    parser.add_argument(
        "--tasks",
        type=_positive,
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


def _evaluation_config_option(parser: ArgumentParser) -> None:
    """Add the option naming the evaluation config."""

    parser.add_argument(
        "--evaluation-config",
        type=Path,
        default=COMMITTED_EVALUATION_CONFIG,
        help="the evaluation config (default: the committed evaluation.toml)",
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


def _dollars(text: str) -> Fraction:
    """An amount of dollars, zero or more, read from an option."""

    try:
        dollars = Fraction(text)
    except (ValueError, ZeroDivisionError):
        dollars = Fraction(-1)

    if dollars < 0:
        raise ArgumentTypeError(f"needs dollars of 0 or more: {text!r}")

    return dollars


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
