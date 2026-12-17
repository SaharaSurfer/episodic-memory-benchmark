import ast
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NoReturn

import pytest

from mbench import __main__ as command
from mbench.batch_directory import (
    Pass,
    is_done,
    list_batch,
    metadata,
    place_name,
)
from mbench.build_pass import BuildSummary, CompleteAlready
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.checked_rebuild import checked_rebuild
from mbench.config import Cell, load_config
from mbench.core.llm_client.batch_transport import (
    BatchItem,
    BatchRow,
    BatchState,
    BatchStatus,
    BilledCost,
    RowError,
)
from mbench.core.llm_client.client import (
    LlmClient,
    LlmClientError,
    LlmResponse,
)
from mbench.core.llm_client.real_client import API_KEY_VARIABLE
from mbench.core.llm_client.recording import cassette_file
from mbench.core.regeneration_log import RegenerationLog
from mbench.evaluation.run import RunInterruptedError, RunStoppedError
from mbench.evaluation.run_directory import (
    PendingBatch,
    read_ended_batches,
    read_pending_batch,
    write_pending,
)
from mbench.evaluation.units import Unit
from mbench.pass_run import (
    BatchRefusedError,
    PassStoppedError,
    TaskFailedError,
    TaskInterruptedError,
)
from mbench.render_pass import cassette_label, render_input
from mbench.startup import (
    COMMITTED_CONFIG,
    Benchmark,
    BenchmarkLoadError,
    start_benchmark,
)
from mbench.task import BatchParameters, TaskParameters, TaskPlace
from mbench.task_builder import Task, UnfilledTask
from mbench.tuning_list import COMMITTED_TUNING_LIST
from tests.batches import (
    SIMPLEST,
    SIMPLEST_ABSENT_NAME,
    SIMPLEST_NAME,
    SIMPLEST_PLACES,
    SIMPLEST_TASKS,
)
from tests.benchmark_config import FINANCE_LINE, LEVEL, SMALL, write_config
from tests.core.llm_client.fake_batch_transport import (
    FakeBatchTransport,
    rows_answering,
)
from tests.core.llm_client.fake_client import (
    FakeClient,
    echo,
    in_order,
    no_call,
)
from tests.directory import files
from tests.rendering.scripts import passing_script
from tests.runs import answered_units

# Runs the command with every open for writing recorded, wherever it points,
# and lists them on standard error once the command is done. Bytecode is off,
# so the imports' own caches don't show as the command's writes.
RECORD_WRITES = """\
import os, runpy, sys

WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND
writes = []

def record(event, args):
    if event == "open":
        path, mode, flags = args
        if mode is None and flags & WRITE_FLAGS or set(str(mode)) & set("wax+"):
            writes.append(str(path))
    elif event in {"os.mkdir", "os.rename", "os.remove", "os.rmdir"}:
        writes.append(str(args[0]))

sys.addaudithook(record)
sys.argv = ["mbench", *sys.argv[1:]]
try:
    runpy.run_module("mbench", run_name="__main__")
finally:
    print("writes:", writes, file=sys.stderr)
"""

# A run of each subcommand that writes nothing, and a line its report prints
# for that run.
RUNS = {
    "catalogue": (["--seeds", "2"], "Catalogue report: 2 scenarios"),
    "challenge": (
        ["challenge", "--cell", "versions=2", "--tasks", "2"],
        "Challenge report: 2 tasks in 1 cells",
    ),
}


# The key a run in default mode finds, though no test builds the real client.
STAND_IN_KEY = "stand-in-key"
# The task a stopped run's error names.
SECOND = TaskPlace(SIMPLEST, 1)


@pytest.fixture(scope="module", autouse=True)
def away_from_the_repository_dotenv(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Commands run from an empty directory, with a stand-in key set."""

    # The command reads `.env` in the working directory, so a test run from
    # the repository would read the author's own key. Module-scoped, so that
    # the module's fixtures run their commands under it too.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("working-directory"))
        patch.setenv(API_KEY_VARIABLE, STAND_IN_KEY)
        yield


def _python(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Python run from the repo root in a fresh process, as a reader runs it."""

    return subprocess.run(
        [sys.executable, *args],
        cwd=COMMITTED_CONFIG.parent,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


def test_two_seeds_of_the_default_config_print_each_tiers_lengths(
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = load_config(COMMITTED_CONFIG)

    assert command.main(["--seeds", "2"]) == 0

    out = capsys.readouterr().out
    scenarios = 2 * len(config.grid.num_sessions)
    assert out.startswith(f"Pack {config.pack!r}, seeds 0 to 1,")
    assert f"Catalogue report: {scenarios} scenarios" in out
    for tier in range(len(config.tiers.mix)):
        assert f"\n  tier {tier}: " in out


@pytest.mark.parametrize(("args", "line"), RUNS.values(), ids=RUNS.keys())
def test_the_same_options_print_the_same_report_under_any_hash_seed(
    tmp_path: Path, args: list[str], line: str
) -> None:
    # In separate processes, so a report built in set order shows: one
    # process hashes strings the same way every time, and would hide it.
    run = ["-m", "mbench", *args, "--config", str(write_config(tmp_path))]

    first, second = (
        _python(*run, env={"PYTHONHASHSEED": seed}) for seed in ("1", "2")
    )

    assert first.returncode == 0, first.stderr
    assert line in first.stdout
    assert first.stdout == second.stdout


# Run as a reader runs it, outside pytest's warning filters, so standard error
# is what the reader sees.
@pytest.mark.parametrize(("args", "line"), RUNS.values(), ids=RUNS.keys())
def test_a_run_writes_nothing_to_disk_and_warns_in_one_line(
    tmp_path: Path, args: list[str], line: str
) -> None:
    config = write_config(tmp_path)

    done = _python(
        "-c",
        RECORD_WRITES,
        *args,
        "--config",
        str(config),
        env={"PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert done.returncode == 0, done.stderr
    assert line in done.stdout
    assert done.stderr == f"{FINANCE_LINE}writes: []\n"


def test_a_benchmark_that_fails_to_load_ends_with_its_whole_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(path: Path) -> None:
        raise BenchmarkLoadError("what went wrong\n- a detail")

    monkeypatch.setattr(command, "start_benchmark", refused)

    assert command.main([]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "error: what went wrong\n- a detail\n"


@pytest.mark.parametrize("seeds", ["0", "-1", "two"])
def test_a_seed_count_not_one_or_more_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], seeds: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(
            ["--seeds", seeds, "--config", str(write_config(tmp_path))]
        )

    assert raised.value.code != 0
    assert f"needs a whole number of 1 or more: {seeds!r}" in (
        capsys.readouterr().err
    )


def test_it_runs_as_a_module_of_mbench(tmp_path: Path) -> None:
    config = tmp_path / "absent.toml"

    done = _python("-m", "mbench", "--config", str(config))

    assert done.returncode == 1
    assert done.stderr.startswith("error: ")
    assert "Traceback" not in done.stderr


def test_the_catalogue_subcommand_prints_what_the_bare_command_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(write_config(tmp_path))

    assert command.main(["--seeds", "1", "--config", config]) == 0
    bare = capsys.readouterr().out
    assert command.main(["catalogue", "--seeds", "1", "--config", config]) == 0

    assert capsys.readouterr().out == bare


def test_the_challenge_command_builds_one_cell_per_status_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(write_config(tmp_path))

    assert command.main(["challenge", "--config", config]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Pack 'finance', seed 0, 1 tasks per cell\n")
    assert "Challenge report: 3 tasks in 3 cells\n" in out
    # The grid's first cell, at each status in the grid's order.
    blocks = [
        f"\nnum_sessions {LEVEL}, versions 1, latest, lures 0, {status},"
        " hops 0\n"
        for status in ("answerable", "conflicting", "absent")
    ]
    at = [out.index(block) for block in blocks]
    assert at == sorted(at)
    # The lines themselves are the report's tests'; here, that each block
    # runs to the last of them.
    assert out.count("\n  decoy conflict steps: ") == len(blocks)


def test_options_choose_the_cells_the_tasks_and_the_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "challenge",
        "--cell",
        "versions=2",
        "--cell",
        f"num_sessions={LEVEL}, versions=4",
        "--tasks",
        "2",
        "--seed",
        "5",
        "--config",
        str(write_config(tmp_path)),
    ]

    assert command.main(args) == 0

    out = capsys.readouterr().out
    assert out.startswith("Pack 'finance', seed 5, 2 tasks per cell\n")
    assert "Challenge report: 4 tasks in 2 cells\n" in out
    for versions in (2, 4):
        assert (
            f"\nnum_sessions {LEVEL}, versions {versions}, latest, lures 0,"
            " answerable, hops 0\n  tasks: 2, "
        ) in out


type Batch = tuple[
    tuple[Task | UnfilledTask, ...], RegenerationLog[TaskParameters]
]


# A stand-in builder, so the test reads the seed the command passed rather
# than guessing it from what the reports count.
@pytest.mark.parametrize("seed", [0, 5])
def test_the_seed_option_is_the_batchs_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    seeds: list[int] = []

    def no_tasks(benchmark: Benchmark, batch: BatchParameters) -> Batch:
        seeds.append(batch.batch_seed)
        return (), RegenerationLog[TaskParameters]()

    monkeypatch.setattr(command, "build_batch", no_tasks)
    args = ["challenge", "--seed", str(seed)]

    assert command.main([*args, "--config", str(write_config(tmp_path))]) == 0
    assert seeds == [seed]


@pytest.mark.parametrize(
    "subcommand", [["challenge"], ["build", "--out", "batch"]]
)
def test_a_cell_off_the_grid_ends_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], subcommand: list[str]
) -> None:
    args = [
        *subcommand,
        "--cell",
        "versions=3",
        "--config",
        str(write_config(tmp_path)),
    ]

    assert command.main(args) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "error: versions needs one of the levels 1, 2, 4: '3'"
    )


# The axes left out take the first cell's levels, so both name one cell.
def test_a_cell_named_twice_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(write_config(tmp_path))
    args = ["challenge", "--cell", "versions=1", "--cell", "hops=0"]

    assert command.main([*args, "--config", config]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1].startswith(
        "error: a cell is named twice: "
    )


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        ("colour=red", "no axis 'colour'"),
        ("versions", "needs AXIS=LEVEL: 'versions'"),
        ("versions=1,versions=2", "versions is named twice"),
    ],
    ids=["unknown_axis", "no_level", "an_axis_twice"],
)
def test_a_cell_option_not_written_as_axis_levels_is_refused(
    capsys: pytest.CaptureFixture[str], cell: str, message: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["challenge", "--cell", cell])

    assert raised.value.code != 0
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--tasks", "0", "needs a whole number of 1 or more: '0'"),
        ("--seed", "-1", "needs a whole number of 0 or more: '-1'"),
        ("--seed", "x", "needs a whole number of 0 or more: 'x'"),
    ],
)
def test_a_task_count_or_seed_out_of_range_is_refused(
    capsys: pytest.CaptureFixture[str], option: str, value: str, message: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["challenge", option, value])

    assert raised.value.code != 0
    assert message in capsys.readouterr().err


def test_build_writes_the_batch_the_options_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, out = write_config(tmp_path), tmp_path / "batch"
    args = [
        "build",
        "--cell",
        "versions=2",
        "--cell",
        "versions=4",
        "--tasks",
        "2",
        "--seed",
        "5",
        "--config",
        str(config),
        "--out",
        str(out),
    ]

    assert command.main(args) == 0

    listing = list_batch(start_benchmark(config), out)
    assert listing.complete
    assert listing.parameters.batch_seed == 5
    assert [cell.spec.versions for cell in listing.parameters.cells] == [2, 4]
    assert listing.parameters.tasks_per_cell == 2
    assert len(listing.tasks) == 4


# Three levels, for the committed tuning list's three ranks.
def _config_at_levels(folder: Path, levels: tuple[int, int, int]) -> Path:
    """A config at the given num_sessions levels, in the folder."""

    listed = ", ".join(str(level) for level in levels)

    return write_config(
        folder,
        SMALL.replace(
            f"num_sessions = [{LEVEL}]", f"num_sessions = [{listed}]"
        ),
    )


def _build_tuning_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    levels: tuple[int, int, int],
) -> tuple[int, BatchParameters]:
    """Build the committed tuning list at the levels; status and batch."""

    asked: list[BatchParameters] = []

    # A stand-in build pass keeps the test from building 30 real tasks.
    def write_batch(
        _: Benchmark, parameters: BatchParameters, *__: object, **___: object
    ) -> BuildSummary:
        """Each of the batch's places, as built."""

        asked.append(parameters)
        built = tuple(place for place, _ in parameters.tasks())
        return BuildSummary(built=built, skipped=(), unfilled=())

    monkeypatch.setattr(command, "write_batch", write_batch)
    folder = tmp_path / "_".join(str(level) for level in levels)
    folder.mkdir()
    args = [
        "build",
        "--tuning-list",
        str(COMMITTED_TUNING_LIST),
        "--seed",
        "7",
        "--config",
        str(_config_at_levels(folder, levels)),
        "--out",
        str(tmp_path / "batch"),
    ]

    status = command.main(args)

    [parameters] = asked
    return status, parameters


def test_build_with_the_tuning_list_writes_its_30_tasks_in_its_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    levels = (4, 8, 12)

    status, parameters = _build_tuning_list(tmp_path, monkeypatch, levels)

    assert status == 0
    assert capsys.readouterr().out.startswith("Wrote 30 tasks, 0 unfilled")
    assert parameters.batch_seed == 7
    assert parameters.tasks_per_cell == 1
    assert len(parameters.cells) == 30
    # The committed list's first two cells and its last, in its order.
    assert parameters.cells[:2] == (
        Cell(4, ChallengeSpec(1, Mode.LATEST, 0, Status.ANSWERABLE, 0)),
        Cell(4, ChallengeSpec(2, Mode.LATEST, 1, Status.ANSWERABLE, 1)),
    )
    assert parameters.cells[29] == Cell(
        12, ChallengeSpec(4, Mode.DATED, 2, Status.ABSENT, 0)
    )
    assert Counter(cell.num_sessions for cell in parameters.cells) == {
        level: 10 for level in levels
    }


def test_the_tuning_list_builds_at_the_configs_own_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, low = _build_tuning_list(tmp_path, monkeypatch, (4, 8, 12))
    _, high = _build_tuning_list(tmp_path, monkeypatch, (8, 12, 16))

    assert Counter(cell.num_sessions for cell in high.cells) == {
        8: 10,
        12: 10,
        16: 10,
    }
    assert (high.cells[0], high.cells[29]) == (
        Cell(8, ChallengeSpec(1, Mode.LATEST, 0, Status.ANSWERABLE, 0)),
        Cell(16, ChallengeSpec(4, Mode.DATED, 2, Status.ABSENT, 0)),
    )
    # The same cells, rank by rank: only num_sessions moved.
    assert [cell.spec for cell in low.cells] == [
        cell.spec for cell in high.cells
    ]


@pytest.mark.parametrize(
    ("option", "named"),
    [(["--cell", "versions=2"], "--cell"), (["--tasks", "2"], "--tasks")],
    ids=["cell", "tasks"],
)
def test_the_tuning_list_with_a_cell_or_task_count_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    option: list[str],
    named: str,
) -> None:
    args = ["build", "--tuning-list", str(COMMITTED_TUNING_LIST), *option]

    with pytest.raises(SystemExit) as raised:
        command.main([*args, "--out", str(tmp_path / "batch")])

    assert raised.value.code == 2
    assert f"--tuning-list: not allowed with {named}" in (
        capsys.readouterr().err
    )


# The committed list holds three ranks; the tests' config has one level.
def test_a_tuning_list_the_config_cant_take_ends_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, out = _build(tmp_path, "--tuning-list", str(COMMITTED_TUNING_LIST))

    assert status == 1
    assert not out.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: {COMMITTED_TUNING_LIST}: cells[10].num_sessions: no rank 1;"
        " the grid's ranks are 0 to 0"
    )


def test_a_tuning_list_not_found_ends_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "tuning.toml"

    status, _ = _build(tmp_path, "--tuning-list", str(missing))

    assert status == 1
    last = capsys.readouterr().err.splitlines()[-1]
    assert last.startswith(f"error: {missing}: ")
    assert "No such file or directory" in last


def test_a_tuning_list_not_toml_ends_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "tuning.toml"
    broken.write_text("cells = [\n")

    status, _ = _build(tmp_path, "--tuning-list", str(broken))

    assert status == 1
    assert (
        capsys.readouterr()
        .err.splitlines()[-1]
        .startswith(f"error: {broken}: not TOML: ")
    )


def _returning(
    result: BuildSummary | CompleteAlready,
) -> Callable[..., BuildSummary | CompleteAlready]:
    """A stand-in build pass, returning that whatever it is asked."""

    def write_batch(*_: object, **__: object) -> BuildSummary | CompleteAlready:
        """The given result."""

        return result

    return write_batch


def _raising(error: BaseException) -> Callable[..., NoReturn]:
    """A stand-in build pass, raising that whatever it is asked."""

    def write_batch(*_: object, **__: object) -> NoReturn:
        """The given error, raised."""

        raise error

    return write_batch


def _build(tmp_path: Path, *options: str) -> tuple[int, Path]:
    """Run the build command into the test's out directory; status and out."""

    config, out = write_config(tmp_path), tmp_path / "batch"
    args = ["build", *options, "--config", str(config), "--out", str(out)]

    return command.main(args), out


def test_build_counts_the_tasks_built_and_skipped_and_the_unfilled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, second, third = (TaskPlace(SIMPLEST, index) for index in range(3))
    summary = BuildSummary(
        built=(second, third), skipped=(first,), unfilled=(third,)
    )
    monkeypatch.setattr(command, "write_batch", _returning(summary))

    status, out = _build(tmp_path)

    assert status == 0
    assert capsys.readouterr().out == f"Wrote 3 tasks, 1 unfilled, to {out}\n"


def test_build_resume_of_a_complete_batch_says_so(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(command, "write_batch", _returning(CompleteAlready()))

    status, out = _build(tmp_path, "--resume")

    assert status == 0
    assert capsys.readouterr().out == (
        f"The batch in {out} is complete already; nothing to build\n"
    )


@pytest.mark.parametrize(
    ("error", "line"),
    [
        (
            BatchRefusedError("batch: holds files already"),
            "error: batch: holds files already",
        ),
        (
            TaskFailedError(
                SECOND, place_name(SECOND), RuntimeError("no backbone")
            ),
            f"error: task {SIMPLEST_NAME} index 1: RuntimeError: no backbone",
        ),
        (
            PassStoppedError("reports/0.json: No such file or directory"),
            "error: reports/0.json: No such file or directory",
        ),
    ],
    ids=["refused", "task failed", "stopped"],
)
def test_build_stopped_says_why_in_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: PassStoppedError,
    line: str,
) -> None:
    monkeypatch.setattr(command, "write_batch", _raising(error))

    status, _ = _build(tmp_path)

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    # The pack's load warnings may come before it.
    assert captured.err.endswith(f"\n{line}\n")


def test_build_interrupted_names_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interrupt = TaskInterruptedError(SECOND, place_name(SECOND))
    monkeypatch.setattr(command, "write_batch", _raising(interrupt))

    status, out = _build(tmp_path)

    assert status == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: task {SIMPLEST_NAME} index 1: interrupted; the tasks"
        f" before it stay in {out}, and --resume builds the rest"
    )


def test_build_needs_an_out_directory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["build", "--tasks", "1"])

    assert raised.value.code == 2
    assert "the following arguments are required: --out" in (
        capsys.readouterr().err
    )


# Run as a reader runs it, so a write anywhere else shows.
def test_build_writes_only_under_its_out_directory(tmp_path: Path) -> None:
    config, out = write_config(tmp_path), tmp_path / "batch"

    done = _python(
        "-c",
        RECORD_WRITES,
        "build",
        "--config",
        str(config),
        "--out",
        str(out),
        env={"PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout == f"Wrote 3 tasks, 0 unfilled, to {out}\n"
    *warnings, writes = done.stderr.splitlines()
    assert "".join(f"{line}\n" for line in warnings) == FINANCE_LINE
    written = [
        Path(path) for path in ast.literal_eval(writes.removeprefix("writes: "))
    ]
    assert written
    assert all(path.is_relative_to(out) for path in written)


# Run as a reader runs it: a worker's output goes to the command's own
# standard error, which pytest's capture of `main` would miss.
def test_build_in_several_jobs_warns_once(tmp_path: Path) -> None:
    config, out = write_config(tmp_path), tmp_path / "batch"
    args = ["build", "--tasks", "2", "--jobs", "3", "--config", str(config)]

    done = _python("-m", "mbench", *args, "--out", str(out))

    assert done.returncode == 0, done.stderr
    assert done.stdout == f"Wrote 6 tasks, 0 unfilled, to {out}\n"
    assert done.stderr == FINANCE_LINE


@pytest.mark.parametrize("jobs", ["0", "-1", "x"])
def test_build_refuses_jobs_not_one_or_more(
    capsys: pytest.CaptureFixture[str], jobs: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["build", "--out", "batch", "--jobs", jobs])

    assert raised.value.code == 2
    assert f"needs a whole number of 1 or more: {jobs!r}" in (
        capsys.readouterr().err
    )


def _interrupted_once_a_task_is_saved(
    args: list[str], out: Path
) -> subprocess.CompletedProcess[str]:
    """Run the build as a reader does, and press Ctrl-C once it saves one."""

    # In a session of its own, so the interrupt reaches the command and its
    # workers, as a terminal's does, and not pytest.
    running = subprocess.Popen(
        [sys.executable, "-m", "mbench", *args, "--out", str(out)],
        cwd=COMMITTED_CONFIG.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + 60
    while not any(out.glob("tasks/*/*/task.json")):
        assert running.poll() is None, running.communicate()
        assert time.monotonic() < deadline, "no task was saved"
        time.sleep(0.05)
    os.killpg(running.pid, signal.SIGINT)
    stdout, stderr = running.communicate(timeout=60)

    return subprocess.CompletedProcess(
        running.args, running.returncode, stdout, stderr
    )


def test_build_interrupted_in_jobs_resumes_to_one_built_in_one_go(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    args = ["build", "--tasks", "3", "--config", str(config)]
    out, whole = tmp_path / "batch", tmp_path / "whole"

    stopped = _interrupted_once_a_task_is_saved([*args, "--jobs", "2"], out)

    assert stopped.returncode == 130, stopped.stderr
    assert stopped.stderr.splitlines()[-1].endswith(
        f": interrupted; the tasks before it stay in {out}, and --resume"
        " builds the rest"
    )
    # The tasks running when it came finished, and no file is left part-way.
    assert not list(out.rglob("*.tmp"))
    assert not list_batch(start_benchmark(config), out).complete
    resume = [*args, "--jobs", "4", "--out", str(out), "--resume"]
    assert command.main(resume) == 0
    assert command.main([*args, "--out", str(whole)]) == 0
    assert files(out) == files(whole)


@pytest.mark.parametrize("subcommand", ["catalogue", "challenge", "cost"])
def test_the_subcommands_that_write_nothing_say_so(
    capsys: pytest.CaptureFixture[str], subcommand: str
) -> None:
    with pytest.raises(SystemExit):
        command.main([subcommand, "--help"])

    assert "Writes nothing." in " ".join(capsys.readouterr().out.split())


def test_the_whole_commands_help_leaves_writing_to_its_subcommands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        command.main(["--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert "Writes nothing" not in out
    assert "build" in out


def test_the_out_help_says_to_point_it_outside_the_repository(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        command.main(["build", "--help"])

    assert "outside the repository" in " ".join(capsys.readouterr().out.split())


def test_the_resume_help_says_a_release_is_built_from_clean(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        command.main(["build", "--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert "--resume" in out
    assert "a release is built from clean" in out


# The render command's batch: two tasks of the simplest cell, all filled,
# at SIMPLEST_PLACES.
RENDER_ARGS = ["--cell", "status=answerable", "--tasks", "2", "--seed", "7"]


@dataclass(frozen=True)
class FirstRender:
    """A built batch, and a copy of it rendered once on the fake client."""

    config: Path
    built: Path
    batch: Path
    store: Path
    status: int
    out: str


def _not_built() -> NoReturn:
    """Fail the test: the command should have built no real client."""

    raise AssertionError("a real client was built")


def _render(config: Path, batch: Path, store: Path, *options: str) -> list[str]:
    """The render command's arguments over the batch and the store."""

    return [
        "render",
        "--config",
        str(config),
        "--batch",
        str(batch),
        "--recordings",
        str(store),
        *options,
    ]


@pytest.fixture(scope="module")
def first_render(tmp_path_factory: pytest.TempPathFactory) -> FirstRender:
    """Two tasks built by the command, then rendered by it once."""

    root = tmp_path_factory.mktemp("render")
    config, built = write_config(root), root / "built"
    build = ["build", *RENDER_ARGS, "--config", str(config)]
    assert command.main([*build, "--out", str(built)]) == 0

    benchmark = start_benchmark(config)
    rebuilt = [
        checked_rebuild(benchmark, built, place) for place in SIMPLEST_PLACES
    ]
    per_turn = benchmark.config.broker.disclosures_per_turn
    script = [
        response
        for task in rebuilt
        for response in passing_script(
            render_input(benchmark, task),
            per_turn,
        )
    ]

    batch = Path(shutil.copytree(built, root / "batch"))
    store = root / "store"
    out = io.StringIO()
    with (
        pytest.MonkeyPatch.context() as patch,
        in_order(script) as respond,
        redirect_stdout(out),
    ):
        patch.setattr(command, "real_client", lambda: FakeClient(respond))
        status = command.main(_render(config, batch, store))

    return FirstRender(
        config=config,
        built=built,
        batch=batch,
        store=store,
        status=status,
        out=out.getvalue(),
    )


def test_render_gives_every_task_its_dialogue_and_its_marker(
    first_render: FirstRender,
) -> None:
    batch = first_render.batch

    assert first_render.status == 0
    assert first_render.out == (
        f"Rendered 2 tasks, 0 render-failed, 0 done already, 0 unfilled,"
        f" in {batch}\n"
    )
    for index in range(2):
        task = batch / f"tasks/{SIMPLEST_NAME}" / str(index)
        assert (task / "dialogue.jsonl").read_text()
        assert (task / ".render.done").exists()


def test_a_second_render_takes_nothing_and_calls_nothing(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch = Path(shutil.copytree(first_render.batch, tmp_path / "batch"))
    store = Path(shutil.copytree(first_render.store, tmp_path / "store"))
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(_render(first_render.config, batch, store))

    assert status == 0
    assert capsys.readouterr().out == (
        f"Rendered 0 tasks, 0 render-failed, 2 done already, 0 unfilled,"
        f" in {batch}\n"
    )
    assert files(batch) == files(first_render.batch)
    assert files(store) == files(first_render.store)


def test_strict_on_a_fresh_store_names_the_cassette_and_builds_no_client(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch = Path(shutil.copytree(first_render.built, tmp_path / "batch"))
    store = tmp_path / "store"
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(
        _render(first_render.config, batch, store, "--strict")
    )

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    line = captured.err.splitlines()[-1]
    assert line.startswith(
        f"error: task {SIMPLEST_NAME} index 0: MissingRecordingError:"
    )
    benchmark = start_benchmark(first_render.config)
    first = checked_rebuild(benchmark, first_render.built, SIMPLEST_PLACES[0])
    assert f"cassette {cassette_label(first.parameters)!r}" in line
    # Strict replay writes nothing to the store, not even its directory.
    assert not store.exists()


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_strict_on_a_copy_with_the_first_store_gives_the_same_bytes(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: str,
) -> None:
    batch = Path(shutil.copytree(first_render.built, tmp_path / "batch"))
    store = Path(shutil.copytree(first_render.store, tmp_path / "store"))
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(
        _render(first_render.config, batch, store, "--strict", "--jobs", jobs)
    )

    assert status == 0
    assert files(batch) == files(first_render.batch)
    assert files(store) == files(first_render.store)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["render", "--recordings", "store"],
            "the following arguments are required: --batch",
        ),
        (
            ["render", "--batch", "batch"],
            "the following arguments are required: --recordings",
        ),
        (
            ["render", "--batch", "b", "--recordings", "s", "--jobs", "0"],
            "needs a whole number of 1 or more: '0'",
        ),
        (
            ["render", "--batch", "b", "--recordings", "s", "--tasks", "0"],
            "needs a whole number of 1 or more: '0'",
        ),
    ],
    ids=["no batch", "no recordings", "no jobs", "no tasks"],
)
def test_render_usage_errors(
    capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(args)

    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def test_render_refuses_a_directory_holding_no_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, batch = write_config(tmp_path), tmp_path / "batch"
    batch.mkdir()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(_render(config, batch, tmp_path / "store"))

    assert status == 1
    assert capsys.readouterr().err.endswith(
        f"\nerror: {batch}: holds no batch\n"
    )


def test_render_refuses_a_recording_store_that_is_not_a_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, store = write_config(tmp_path), tmp_path / "store"
    store.write_text("mine")
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(_render(config, tmp_path / "batch", store))

    assert status == 1
    assert capsys.readouterr().err.endswith(
        f"\nerror: {store}: is not a directory\n"
    )
    assert store.read_text() == "mine"


def test_render_stopped_says_why_in_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = write_config(tmp_path)
    error = TaskFailedError(
        SECOND, place_name(SECOND), RuntimeError("no reply")
    )
    monkeypatch.setattr(command, "render_batch", _raising(error))
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(_render(config, tmp_path / "b", tmp_path / "s"))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(
        f"\nerror: task {SIMPLEST_NAME} index 1: RuntimeError: no reply\n"
    )


def test_render_interrupted_says_a_rerun_renders_the_rest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, batch = write_config(tmp_path), tmp_path / "batch"
    interrupt = TaskInterruptedError(SECOND, place_name(SECOND))
    monkeypatch.setattr(command, "render_batch", _raising(interrupt))
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(_render(config, batch, tmp_path / "store"))

    assert status == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: task {SIMPLEST_NAME} index 1: interrupted; the"
        f" tasks before it stay rendered in {batch}, and a rerun renders the"
        " rest"
    )


def test_render_refuses_a_batch_whose_build_is_unfinished(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch = Path(shutil.copytree(first_render.built, tmp_path / "batch"))
    (batch / f"tasks/{SIMPLEST_NAME}/1/.build.done").unlink()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(
        _render(first_render.config, batch, tmp_path / "store")
    )

    assert status == 1
    assert capsys.readouterr().err.endswith(
        f"\nerror: {batch}: holds tasks without a build marker:"
        f" task {SIMPLEST_NAME} index 1; resume the build first\n"
    )


# A batch of two cells, two tasks each, for the options choosing what is
# rendered.
TWO_CELLS = [
    "--cell",
    "status=answerable",
    "--cell",
    "status=conflicting",
    "--tasks",
    "2",
    "--seed",
    "7",
]
CONFLICTING_CELL = replace(
    SIMPLEST, spec=replace(SIMPLEST.spec, status=Status.CONFLICTING)
)


@dataclass(frozen=True)
class TwoCells:
    """A built batch of two cells, and its config."""

    config: Path
    built: Path


@pytest.fixture(scope="module")
def two_cells(tmp_path_factory: pytest.TempPathFactory) -> TwoCells:
    """Two cells of two tasks each, built by the command."""

    root = tmp_path_factory.mktemp("two-cells")
    config, built = write_config(root), root / "built"
    build = ["build", *TWO_CELLS, "--config", str(config)]
    assert command.main([*build, "--out", str(built)]) == 0

    return TwoCells(config=config, built=built)


def _passing_script(
    config: Path, batch: Path, places: Sequence[TaskPlace]
) -> list[LlmResponse]:
    """A passing response for every turn of the places' tasks, in order."""

    benchmark = start_benchmark(config)
    per_turn = benchmark.config.broker.disclosures_per_turn
    script: list[LlmResponse] = []
    for place in places:
        task = checked_rebuild(benchmark, batch, place)
        script.extend(passing_script(render_input(benchmark, task), per_turn))

    return script


def _render_on_script(
    config: Path,
    batch: Path,
    store: Path,
    places: Sequence[TaskPlace],
    *options: str,
) -> tuple[int, str]:
    """Render with a fake answering exactly the places' tasks, in order."""

    script = _passing_script(config, batch, places)
    out = io.StringIO()
    with (
        pytest.MonkeyPatch.context() as patch,
        in_order(script) as respond,
        redirect_stdout(out),
    ):
        patch.setattr(command, "real_client", lambda: FakeClient(respond))
        status = command.main(_render(config, batch, store, *options))

    return status, out.getvalue()


def _rendered(batch: Path) -> set[TaskPlace]:
    """The batch's places marked rendered."""

    parameters = BatchParameters(
        batch_seed=7, cells=(SIMPLEST, CONFLICTING_CELL), tasks_per_cell=2
    )
    return {
        place
        for place, _ in parameters.tasks()
        if is_done(batch, place, Pass.RENDER)
    }


def test_a_cell_option_renders_only_that_cells_tasks(
    two_cells: TwoCells, tmp_path: Path
) -> None:
    batch = Path(shutil.copytree(two_cells.built, tmp_path / "batch"))
    chosen = [TaskPlace(CONFLICTING_CELL, index) for index in range(2)]

    status, out = _render_on_script(
        two_cells.config,
        batch,
        tmp_path / "store",
        chosen,
        "--cell",
        "status=conflicting",
    )

    assert status == 0
    assert out == (
        f"Rendered 2 tasks, 0 render-failed, 0 done already, 0 unfilled,"
        f" in {batch}\n"
    )
    assert _rendered(batch) == set(chosen)


def test_a_task_count_renders_the_first_tasks_of_each_cell_and_a_rerun_the_rest(
    two_cells: TwoCells, tmp_path: Path
) -> None:
    batch = Path(shutil.copytree(two_cells.built, tmp_path / "batch"))
    store = tmp_path / "store"
    firsts = [TaskPlace(cell, 0) for cell in (SIMPLEST, CONFLICTING_CELL)]
    seconds = [TaskPlace(cell, 1) for cell in (SIMPLEST, CONFLICTING_CELL)]

    status, _ = _render_on_script(
        two_cells.config, batch, store, firsts, "--tasks", "1"
    )

    assert status == 0
    assert _rendered(batch) == set(firsts)

    # The script holds the second tasks' turns only, so a first task
    # rendered again would run it out.
    status, out = _render_on_script(two_cells.config, batch, store, seconds)

    assert status == 0
    assert out == (
        f"Rendered 2 tasks, 0 render-failed, 2 done already, 0 unfilled,"
        f" in {batch}\n"
    )
    assert _rendered(batch) == {*firsts, *seconds}


def test_a_cell_off_the_grid_is_refused_by_render_as_by_build(
    two_cells: TwoCells,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(
        _render(
            two_cells.config,
            two_cells.built,
            tmp_path / "store",
            "--cell",
            "versions=3",
        )
    )

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "error: versions needs one of the levels 1, 2, 4: '3'"
    )


def test_a_place_not_of_the_batch_is_refused_naming_every_one(
    two_cells: TwoCells,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch = Path(shutil.copytree(two_cells.built, tmp_path / "batch"))
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(
        _render(
            two_cells.config,
            batch,
            tmp_path / "store",
            "--cell",
            "status=absent",
            "--cell",
            "status=answerable",
            "--tasks",
            "3",
        )
    )

    assert status == 1
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"error: {batch}: can't render"
        f" task {SIMPLEST_ABSENT_NAME} index 0, which is not of the batch;"
        f" task {SIMPLEST_ABSENT_NAME} index 1, which is not of the batch;"
        f" task {SIMPLEST_ABSENT_NAME} index 2, which is not of the batch;"
        f" task {SIMPLEST_NAME} index 2, which is not of the batch"
    )
    assert _rendered(batch) == set()


def _without_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the key, so that whatever sets it later is undone too."""

    # Set first, so that the undo removes a key the command loads from `.env`.
    monkeypatch.setenv(API_KEY_VARIABLE, STAND_IN_KEY)
    monkeypatch.delenv(API_KEY_VARIABLE)


def test_render_with_no_key_fails_before_any_task_naming_the_variable(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch = Path(shutil.copytree(first_render.built, tmp_path / "batch"))
    store = tmp_path / "store"
    _without_the_key(monkeypatch)
    monkeypatch.chdir(tmp_path)

    status = command.main(_render(first_render.config, batch, store))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: {API_KEY_VARIABLE} is unset or empty: a real client needs"
        " OpenRouter's API key; set it in the environment or in .env in the"
        " working directory, or replay with --strict"
    )
    assert files(batch) == files(first_render.built)
    assert not store.exists()


def test_an_empty_key_in_the_environment_wins_and_its_dotenv_value_is_not_said(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    batch = Path(shutil.copytree(first_render.built, tmp_path / "batch"))
    (tmp_path / ".env").write_text(f"{API_KEY_VARIABLE}=sk-or-secret-value\n")
    monkeypatch.setenv(API_KEY_VARIABLE, "")
    monkeypatch.chdir(tmp_path)

    status = command.main(
        _render(first_render.config, batch, tmp_path / "store")
    )

    assert status == 1
    captured = capsys.readouterr()
    assert API_KEY_VARIABLE in captured.err
    assert "secret" not in captured.out + captured.err
    assert files(batch) == files(first_render.built)


def test_a_key_only_in_dotenv_gets_the_run_past_the_check(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = Path(shutil.copytree(first_render.batch, tmp_path / "batch"))
    store = Path(shutil.copytree(first_render.store, tmp_path / "store"))
    (tmp_path / ".env").write_text(f"{API_KEY_VARIABLE}=from-dotenv\n")
    _without_the_key(monkeypatch)
    monkeypatch.chdir(tmp_path)
    keys_seen: list[str | None] = []

    def fake_client() -> LlmClient:
        keys_seen.append(os.environ.get(API_KEY_VARIABLE))
        return FakeClient(no_call)

    monkeypatch.setattr(command, "real_client", fake_client)

    status = command.main(_render(first_render.config, batch, store))

    assert status == 0
    assert keys_seen == ["from-dotenv"]


def test_strict_with_no_key_runs(
    first_render: FirstRender,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = Path(shutil.copytree(first_render.built, tmp_path / "batch"))
    store = Path(shutil.copytree(first_render.store, tmp_path / "store"))
    _without_the_key(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(
        _render(first_render.config, batch, store, "--strict")
    )

    assert status == 0
    assert files(batch) == files(first_render.batch)


# Two Subjects, listed small before big, each well over the batch's largest
# request.
EVALUATION_CONFIG = """\
[[subjects]]
name = "small-1"
model = "maker/small-1"
provider = "maker"
card = {}
sampling = {}
path = "sync"
request_bytes = 400_000
input_price = 0.05
output_price = 0.16

[[subjects]]
name = "big"
model = "maker/big"
provider = "maker"
card = {}
sampling = {}
path = "sync"
request_bytes = 400_000
input_price = 2
output_price = 10

[stopping_rule]
big = "big"
small = ["small-1"]
floor = 0.1
ceiling = 0.9
alpha = 0.05
gap = 10
"""


@dataclass(frozen=True)
class FirstEvaluation:
    """The rendered batch, evaluated once on the fake client."""

    config: Path
    evaluation_config: Path
    batch: Path
    run: Path
    store: Path
    status: int
    out: str


def _evaluate(
    first: FirstEvaluation, run: Path, store: Path, *options: str
) -> list[str]:
    """The evaluate command's arguments over the first's batch and configs."""

    return [
        "evaluate",
        "--config",
        str(first.config),
        "--evaluation-config",
        str(first.evaluation_config),
        "--batch",
        str(first.batch),
        "--out",
        str(run),
        "--recordings",
        str(store),
        *options,
    ]


@pytest.fixture(scope="module")
def first_evaluation(
    first_render: FirstRender, tmp_path_factory: pytest.TempPathFactory
) -> FirstEvaluation:
    """The first render's batch, evaluated by the command once."""

    root = tmp_path_factory.mktemp("evaluate")
    evaluation_config = root / "evaluation.toml"
    evaluation_config.write_text(EVALUATION_CONFIG)
    first = FirstEvaluation(
        config=first_render.config,
        evaluation_config=evaluation_config,
        batch=first_render.batch,
        run=root / "run",
        store=root / "store",
        status=-1,
        out="",
    )

    out = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, redirect_stdout(out):
        patch.setattr(command, "real_client", lambda: FakeClient(echo))
        status = command.main(_evaluate(first, first.run, first.store))

    return replace(first, status=status, out=out.getvalue())


def test_evaluate_answers_each_task_with_each_subject_and_says_so(
    first_evaluation: FirstEvaluation,
) -> None:
    run = first_evaluation.run

    assert first_evaluation.status == 0
    assert first_evaluation.out == (
        "Answered 4 units, 0 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
    )
    assert answered_units(first_evaluation.batch, run, ("small-1", "big")) == [
        Unit(place, subject)
        for place in SIMPLEST_PLACES
        for subject in ("small-1", "big")
    ]
    # Their files and the run's own, nothing more.
    assert len(files(run)) == 5


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_strict_replay_into_a_fresh_run_writes_the_same_bytes_with_no_key(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    jobs: str,
) -> None:
    run = tmp_path / "run"
    store = Path(shutil.copytree(first_evaluation.store, tmp_path / "store"))
    _without_the_key(monkeypatch)
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(
        _evaluate(first_evaluation, run, store, "--strict", "--jobs", jobs)
    )

    assert status == 0
    assert capsys.readouterr().out == (
        "Answered 4 units, 0 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
    )
    assert files(run) == files(first_evaluation.run)
    assert files(store) == files(first_evaluation.store)


def test_strict_on_a_fresh_store_names_the_cassette_with_no_key(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _without_the_key(monkeypatch)
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(_evaluate(first_evaluation, run, store, "--strict"))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    line = captured.err.splitlines()[-1]
    assert line.startswith(
        f"error: task {SIMPLEST_NAME} index 0 subject small-1:"
        " MissingRecordingError:"
    )
    task = first_evaluation.batch / "tasks" / SIMPLEST_TASKS[0] / "task.json"
    seed = json.loads(task.read_text())["metadata"]["task_seed"]
    assert f"cassette '{seed}/evaluate/small-1'" in line
    assert not store.exists()
    assert answered_units(first_evaluation.batch, run, ("small-1", "big")) == []


def test_a_subject_option_answers_only_that_subject(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = tmp_path / "run"
    store = Path(shutil.copytree(first_evaluation.store, tmp_path / "store"))
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(
        _evaluate(first_evaluation, run, store, "--strict", "--subject", "big")
    )

    assert status == 0
    assert capsys.readouterr().out == (
        "Answered 2 units, 0 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
    )
    assert answered_units(first_evaluation.batch, run, ("small-1", "big")) == [
        Unit(place, "big") for place in SIMPLEST_PLACES
    ]
    # Their files and the run's own, nothing more.
    assert len(files(run)) == 3
    first = files(first_evaluation.run)
    assert all(data == first[name] for name, data in files(run).items())


def test_an_unknown_subject_is_refused_before_the_key_is_looked_for(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = tmp_path / "run"
    _without_the_key(monkeypatch)

    status = command.main(
        _evaluate(
            first_evaluation, run, tmp_path / "store", "--subject", "medium"
        )
    )

    assert status == 1
    assert capsys.readouterr().err.splitlines()[-1] == (
        "error: no Subject 'medium'; the evaluation config lists small-1, big"
    )
    assert not run.exists()


def test_an_evaluation_config_that_fails_to_load_stops_before_the_key(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = tmp_path / "evaluation.toml"
    broken.write_text(EVALUATION_CONFIG.replace('"sync"', '"slow"', 1))
    first = replace(first_evaluation, evaluation_config=broken)
    _without_the_key(monkeypatch)

    status = command.main(_evaluate(first, tmp_path / "run", tmp_path / "s"))

    assert status == 1
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"error: {broken}: subjects.small-1.path: unknown path 'slow'"
    )


def test_an_evaluation_stopped_fails_with_the_stops_text(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stop = RunStoppedError(
        "why", "how to go on", (PendingBatch("big", "batch-1", ()),)
    )
    monkeypatch.setattr(command, "evaluate_batch", _raising(stop))
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(
        _evaluate(first_evaluation, tmp_path / "run", tmp_path / "s")
    )

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "error: why; how to go on; batches pending: subject big's batch-1;"
        " once they finish, a rerun collects them"
    )


def test_an_evaluation_interrupted_fails_as_ctrl_c_with_the_stops_text(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interrupt = RunInterruptedError("interrupted", "how to go on", ())
    monkeypatch.setattr(command, "evaluate_batch", _raising(interrupt))
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    status = command.main(
        _evaluate(first_evaluation, tmp_path / "run", tmp_path / "s")
    )

    assert status == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == ("error: interrupted; how to go on")


def _big_batched(first: FirstEvaluation, tmp_path: Path) -> FirstEvaluation:
    """The first evaluation's, with the big Subject on the batch path."""

    # The big Subject is listed second.
    head, _, tail = EVALUATION_CONFIG.rpartition('path = "sync"')
    evaluation_config = tmp_path / "evaluation.toml"
    evaluation_config.write_text(head + 'path = "batch"' + tail)

    return replace(first, evaluation_config=evaluation_config)


# What a test's batch of big's ten requests is billed: twice what the
# config's prices, at half, make of echo's calls.
BIG_BILLED = BilledCost(0.00094, 120, 70, is_byok=False)


def _finish(transport: FakeBatchTransport, batch_id: str) -> None:
    """Finish the fake's batch with echo's answer to each request."""

    transport.finish(
        batch_id,
        rows_answering(transport.batches[batch_id], echo),
        BIG_BILLED,
    )


def test_a_batch_subject_is_submitted_and_the_command_exits_pending(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)

    status = command.main(_evaluate(first, run, store))

    assert status == 75
    assert capsys.readouterr().out == (
        "Answered 2 units, 0 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
        "Submitted subject big's 10 requests as batch batch-1; once it"
        " finishes, rerun the command to collect it\n"
    )
    assert answered_units(first.batch, run, ("small-1", "big")) == [
        Unit(place, "small-1") for place in SIMPLEST_PLACES
    ]
    assert read_pending_batch(run, "big") is not None
    # Their files, the pending batch's and the run's own, nothing more.
    assert len(files(run)) == 4


def test_a_rerun_says_a_batch_is_pending_and_collects_it_once_finished(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)
    command.main(_evaluate(first, run, store))
    capsys.readouterr()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(no_call))

    unfinished = command.main(_evaluate(first, run, store))
    unfinished_out = capsys.readouterr().out
    _finish(transport, "batch-1")
    finished = command.main(_evaluate(first, run, store))

    assert unfinished == 75
    assert unfinished_out.splitlines()[-1] == (
        "Subject big's batch batch-1 is pending; once it finishes, rerun the"
        " command to collect it"
    )
    assert finished == 0
    assert capsys.readouterr().out == (
        "Answered 2 units, 2 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
        "Collected subject big's batch batch-1 into its cassettes\n"
    )
    assert list(transport.batches) == ["batch-1"]
    assert answered_units(first.batch, run, ("small-1", "big")) == [
        Unit(place, subject)
        for place in SIMPLEST_PLACES
        for subject in ("small-1", "big")
    ]
    # Their files, the run's own and the ended batch's: the pending
    # batch's is gone.
    assert len(files(run)) == 6
    [ended] = read_ended_batches(run, "big")
    assert (ended.batch_id, ended.ended, ended.billed) == (
        "batch-1",
        BatchStatus.FINISHED,
        BIG_BILLED,
    )


def test_wait_looks_at_the_batch_every_minute_and_collects_it(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        # Finished by the second look.
        _finish(transport, "batch-1")

    monkeypatch.setattr(command, "sleep", sleep)

    status = command.main(_evaluate(first, run, store, "--wait"))

    assert status == 0
    assert slept == [60]
    # The waits are said as they happen, the batches once the run is done.
    assert capsys.readouterr().out == (
        "Subject big's batch batch-1 is still running; looking again in 60"
        " seconds\n"
        "Answered 4 units, 0 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
        "Submitted subject big's 10 requests as batch batch-1\n"
        "Collected subject big's batch batch-1 into its cassettes\n"
    )
    assert len(files(run)) == 6


def test_a_failed_sync_unit_still_names_the_batch_submitted(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    down = LlmClientError(503, "upstream overloaded")
    monkeypatch.setattr(
        command, "real_client", lambda: FakeClient(lambda request: down)
    )
    monkeypatch.setattr(command, "real_batch_transport", FakeBatchTransport)

    status = command.main(_evaluate(first, run, store))

    assert status == 1
    assert (
        capsys.readouterr()
        .err.splitlines()[-1]
        .endswith(
            f"the units answered stay in {run}, and a rerun answers the rest;"
            " batches pending: subject big's batch-1; once they finish, a rerun"
            " collects them"
        )
    )


def test_a_batch_that_ended_is_dropped_saying_a_rerun_submits_it_again(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)
    command.main(_evaluate(first, run, store))
    transport.end("batch-1", BatchStatus.EXPIRED)
    capsys.readouterr()

    status = command.main(_evaluate(first, run, store))

    # Nothing is pending, but the batch's units are still to answer.
    assert status == 75
    assert capsys.readouterr().out == (
        "Answered 0 units, 2 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
        "Subject big's batch batch-1 ended expired with no rows; rerun the"
        " command to submit its requests again\n"
    )
    assert read_pending_batch(run, "big") is None


def test_a_failed_row_stops_the_command_naming_it(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)
    command.main(_evaluate(first, run, store))
    rows = rows_answering(transport.batches["batch-1"], echo)
    failed = BatchRow(rows[0].custom_id, RowError(None, '{"code": 400}'))
    transport.finish("batch-1", (failed, *rows[1:]))
    capsys.readouterr()

    status = command.main(_evaluate(first, run, store))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    # The message itself is the run's; the command stops on it.
    assert captured.err.splitlines()[-1].startswith(
        "error: subject big's batch batch-1 returned rows that failed"
    )
    assert read_pending_batch(run, "big") is None


def test_a_broken_cassette_of_a_batch_subject_is_refused_naming_it(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    seed = metadata(first.batch, SIMPLEST_PLACES[1]).task_seed
    cassette = cassette_file(store, f"{seed}/evaluate/big")
    cassette.parent.mkdir(parents=True)
    # The last line, torn, is dropped as a crash's; the first is broken.
    cassette.write_text("{\n{\n")
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)

    status = command.main(_evaluate(first, run, store))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: cassette {cassette}: line 1 is not whole JSON"
    )
    assert "Traceback" not in captured.err
    assert transport.batches == {}


class _RefusingTransport:
    """A batch transport that fails the test on any use."""

    def submit(self, items: Sequence[BatchItem]) -> str:
        raise AssertionError("a batch was submitted")

    def status(self, batch_id: str) -> BatchState:
        raise AssertionError("a batch was polled")

    def rows(self, batch_id: str, provider: str) -> tuple[BatchRow, ...]:
        raise AssertionError("a batch's rows were fetched")


def test_strict_replay_of_a_batch_subject_uses_no_transport(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = tmp_path / "run"
    store = Path(shutil.copytree(first_evaluation.store, tmp_path / "store"))
    first = _big_batched(first_evaluation, tmp_path)
    # A batch pending from a run that wasn't strict is left alone.
    write_pending(run, PendingBatch("big", "batch-1", ()))
    pending_files = files(run)
    _without_the_key(monkeypatch)
    monkeypatch.setattr(command, "real_client", _not_built)
    monkeypatch.setattr(command, "real_batch_transport", _RefusingTransport)

    status = command.main(_evaluate(first, run, store, "--strict"))

    assert status == 0
    assert capsys.readouterr().out == (
        "Answered 4 units, 0 done already; left out 0 unfilled tasks and 0"
        f" render-failed; in {run}\n"
    )
    assert files(run) == {**files(first_evaluation.run), **pending_files}


def test_a_strict_miss_names_no_pending_batch(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    write_pending(run, PendingBatch("big", "batch-1", ()))
    monkeypatch.setattr(command, "real_client", _not_built)
    monkeypatch.setattr(command, "real_batch_transport", _RefusingTransport)

    status = command.main(_evaluate(first, run, store, "--strict"))

    assert status == 1
    line = capsys.readouterr().err.splitlines()[-1]
    assert "MissingRecordingError" in line
    assert "batch-1" not in line


def test_a_dry_run_prints_what_a_run_would_call_and_writes_nothing(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _without_the_key(monkeypatch)
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(_evaluate(first_evaluation, run, store, "--dry-run"))

    assert status == 0
    assert capsys.readouterr().out == (
        "What a run would call, per Subject (sizes in UTF-8 bytes)\n"
        "Subject  units done  calls recorded  calls to make  bytes to send"
        "  largest request    limit\n"
        "small-1           0               0             10         56,331"
        "           17,944  400,000\n"
        "big               0               0             10         56,331"
        "           17,944  400,000\n"
        "Tasks left out: none\n"
    )
    assert not run.exists()
    assert not store.exists()


def test_a_dry_run_over_a_subjects_limit_is_refused_and_fails(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    capped = tmp_path / "evaluation.toml"
    capped.write_text(
        EVALUATION_CONFIG.replace(
            "request_bytes = 400_000", "request_bytes = 15_000", 1
        )
    )
    first = replace(first_evaluation, evaluation_config=capped)
    run, store = tmp_path / "run", tmp_path / "store"
    _without_the_key(monkeypatch)
    monkeypatch.setattr(command, "real_client", _not_built)

    status = command.main(_evaluate(first, run, store, "--dry-run"))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: {first.batch}: holds requests over their Subject's byte"
        f" limit: task {SIMPLEST_NAME} index 0 subject small-1"
        " graph_full is 15,329 bytes, over 15,000;"
        f" task {SIMPLEST_NAME} index 1 subject small-1"
        " graph_full is 17,944 bytes, over 15,000"
    )
    assert not run.exists()
    assert not store.exists()


def _pooling(
    subcommand: str, first: FirstEvaluation, run: Path, *options: str
) -> list[str]:
    """A pooling command's arguments over the first's batch and its config."""

    return [
        subcommand,
        "--evaluation-config",
        str(first.evaluation_config),
        "--batch",
        str(first.batch),
        "--run",
        str(run),
        *options,
    ]


def _no_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any start of the benchmark fail, as a broken config would."""

    def refused(path: Path) -> None:
        raise BenchmarkLoadError(f"{path}: not loaded")

    monkeypatch.setattr(command, "start_benchmark", refused)


def test_report_prints_the_tables_of_an_evaluated_batch_and_saves_them(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A copy, since the report writes its file into the run.
    run = shutil.copytree(first_evaluation.run, tmp_path / "run")
    # The report reads the runs alone, so it needs no benchmark.
    _no_benchmark(monkeypatch)

    status = command.main(_pooling("report", first_evaluation, run))

    # The fake client's text is no JSON, so every answer is invalid. The
    # later tables' lines are the report's tests'; here, that all twelve
    # print, and that the file holds them.
    assert status == 0
    tables = capsys.readouterr().out.split("\n\n")
    assert len(tables) == 12
    # The only file the report adds to the run.
    [report] = set(files(run)) - set(files(first_evaluation.run))
    saved = json.loads((run / report).read_text())
    assert saved["pairs"] == [
        {"batch": str(first_evaluation.batch), "run": str(run)}
    ]
    assert saved["tallies"]["big"]["graph_full"]["classes"]["invalid"] == 2
    assert "\n\n".join(tables[:2]) + "\n" == (
        "Accuracy per Subject and condition (correct of answered)\n"
        "Subject  closed_book  graph_oracle  dialogue_oracle  graph_full"
        "  dialogue_full\n"
        "small-1     0/2 0.0%      0/2 0.0%         0/2 0.0%    0/2 0.0%"
        "       0/2 0.0%\n"
        "big         0/2 0.0%      0/2 0.0%         0/2 0.0%    0/2 0.0%"
        "       0/2 0.0%\n"
        "\n"
        "Answer class shares per Subject and condition (% of answered)\n"
        "Subject  Condition        Answers  invalid  correct  false_rejection"
        "  hedge  side_picked  over_inclusive  ambiguous  wrong_version"
        "  lure_capture  other_entity  other\n"
        + "".join(
            f"{subject:<7}  {condition:<15}        2    100.0      0.0"
            "              0.0    0.0          0.0             0.0"
            "        0.0            0.0           0.0           0.0    0.0\n"
            for subject in ("small-1", "big")
            for condition in (
                "closed_book",
                "graph_oracle",
                "dialogue_oracle",
                "graph_full",
                "dialogue_full",
            )
        )
    )


def test_report_given_a_batch_without_its_run_fails_saying_so(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = _pooling(
        "report",
        first_evaluation,
        first_evaluation.run,
        "--batch",
        str(tmp_path / "extension"),
    )

    status = command.main(arguments)

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "error: give one --run per --batch, in the same order: 2 batches and"
        " 1 run"
    )


def test_report_on_a_directory_holding_no_run_fails_naming_it(
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = command.main(_pooling("report", first_evaluation, tmp_path))

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        f"error: {tmp_path}: holds no run; evaluate the batch"
    )


def test_cost_prints_and_projects_the_cost_per_task_of_an_evaluated_batch(
    first_render: FirstRender,
    first_evaluation: FirstEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The cost reads the runs and the store alone, so it needs no benchmark.
    _no_benchmark(monkeypatch)

    status = command.main(
        _pooling(
            "cost",
            first_evaluation,
            first_evaluation.run,
            "--recordings",
            str(first_render.store),
            "--levels",
            "16",
            "8",
            "--budget-left",
            "1",
        )
    )

    # Every call of the fake client reports 12 tokens in and 7 out, at
    # $0.00042, and no reasoning tokens; the render made 248 such calls.
    # The config's prices make $0.00000172 of a call for small-1 and
    # $0.000094 for big, so the projection scales them up to what the calls
    # cost; a session renders at $0.00651.
    assert status == 0
    assert capsys.readouterr().out == (
        "Cost per task per Subject, condition and num_sessions level"
        " (means over the tasks answered with usage; tokens and dollars;"
        " reasoning over the tasks reporting it, of all, where some don't)\n"
        "Subject  Condition        num_sessions  tasks  input  output"
        "  reasoning  context   dollars\n"
        + "".join(
            f"{subject:<7}  {condition:<15}  {LEVEL:>12}      2   12.0"
            "     7.0          -      0.0  0.000420\n"
            for subject in ("small-1", "big")
            for condition in (
                "closed_book",
                "graph_oracle",
                "dialogue_oracle",
                "graph_full",
                "dialogue_full",
            )
        )
        + "\n"
        "Calls per Subject: priced from the evaluation config for reporting"
        " no cost (batch-path Subjects at half), and left out of the means"
        " for reporting no usage\n"
        "Subject  calls  priced  no usage\n"
        "small-1     10       0         0\n"
        "big         10       0         0\n"
        "\n"
        "Billed cost per batch-path Subject: none is on the batch path\n"
        "\n"
        "Render cost per num_sessions level, from the render cassettes of the"
        " batches' rendered tasks (2 of 2; those with none named below;"
        " a call reporting no cost adds no dollars)\n"
        "num_sessions  tasks  sessions per task  calls  no cost"
        "  dollars per task  dollars per session\n"
        f"{LEVEL:<12}      2  {LEVEL:>17.1f}    248        0"
        "          0.052080             0.006510\n"
        f"all               2  {LEVEL:>17.1f}    248        0"
        "          0.052080             0.006510\n"
        "\n"
        "Rendered tasks with no render cassette: none\n"
        "\n"
        "Projection basis per Subject and condition, over the num_sessions"
        f" levels measured ({LEVEL}) in the runs named below: input tokens"
        " taken as linear in num_sessions, closed book's input plus the"
        " context tokens per session; output and reasoning held at their"
        " means; the price ratio is the calls' dollars over their tokens' at"
        " the evaluation config's prices\n"
        "Subject  Condition        tasks  closed book input"
        "  context per session  output  reasoning  price ratio\n"
        + "".join(
            f"{subject:<7}  {condition:<15}      2               12.0"
            f"                  0.0     7.0          -  {ratio:>11}\n"
            for subject, ratio in (("small-1", "244.186"), ("big", "4.468"))
            for condition in (
                "closed_book",
                "graph_oracle",
                "dialogue_oracle",
                "graph_full",
                "dialogue_full",
            )
        )
        + "\n"
        "Projected evaluation cost per Subject and num_sessions level, at 108"
        " tasks per level (a task is its five conditions' calls), priced at"
        " the evaluation config's prices (batch-path Subjects at half) times"
        " the price ratio, and a batch-path Subject's times its billed over"
        " priced\n"
        "Subject  num_sessions  input per task  dollars per task  dollars\n"
        f"small-1  {LEVEL:>12}            60.0          0.002100     0.23\n"
        "small-1            16            60.0          0.002100     0.23\n"
        "small-1           all                                       0.45\n"
        f"big      {LEVEL:>12}            60.0          0.002100     0.23\n"
        "big                16            60.0          0.002100     0.23\n"
        "big               all                                       0.45\n"
        "\n"
        "Projected cost per num_sessions level in dollars: the evaluation by"
        " every Subject, and the render at 0.006510 per session, measured"
        " over 2 rendered tasks (0 of 248 calls reporting no cost, so adding"
        " no dollars)\n"
        "num_sessions  tasks  evaluation  render  total\n"
        "8               108        0.45    5.62   6.08\n"
        "16              108        0.45   11.25  11.70\n"
        "all             216        0.91   16.87  17.78\n"
        "\n"
        "The projection rests on these runs\n"
        "Batch" + " " * (len(str(first_evaluation.batch)) - 3) + "Run\n"
        f"{first_evaluation.batch}  {first_evaluation.run}\n"
        "\n"
        "Budget left: 1.00 dollars. The projected total, 17.78, is over it by"
        " 16.78. The Subjects' shares of the total, largest first, and the"
        " render's:\n"
        "Subject   dollars  share\n"
        "small-1      0.45   2.6%\n"
        "big          0.45   2.6%\n"
        "(render)    16.87  94.9%\n"
    )


def test_cost_sets_a_collected_batchs_billed_cost_against_its_priced(
    first_render: FirstRender,
    first_evaluation: FirstEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    first = _big_batched(first_evaluation, tmp_path)
    transport = FakeBatchTransport()
    monkeypatch.setattr(command, "real_client", lambda: FakeClient(echo))
    monkeypatch.setattr(command, "real_batch_transport", lambda: transport)
    monkeypatch.setattr(
        command, "sleep", lambda _: _finish(transport, "batch-1")
    )
    assert command.main(_evaluate(first, run, store, "--wait")) == 0
    capsys.readouterr()

    status = command.main(
        _pooling("cost", first, run, "--recordings", str(first_render.store))
    )

    # Echo's ten calls, 12 tokens in and 7 out each, are priced at $0.00047
    # at half big's prices; the batch was billed twice that.
    assert status == 0
    lines = capsys.readouterr().out.splitlines()
    title = next(
        at for at, line in enumerate(lines) if line.startswith("Billed")
    )
    assert lines[title + 1 : title + 4] == [
        "Subject  batches    billed    priced  billed/priced  not billed"
        "  unfinished  billed, no answers",
        "big            1  0.000940  0.000470          2.000           0"
        "           0            0.000000",
        "",
    ]


@pytest.mark.parametrize("dollars", ["-0.5", "ten", "1/0"])
def test_a_budget_left_not_dollars_of_zero_or_more_is_refused(
    capsys: pytest.CaptureFixture[str], dollars: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["cost", "--budget-left", dollars])

    assert raised.value.code != 0
    assert f"needs dollars of 0 or more: {dollars!r}" in (
        capsys.readouterr().err
    )
