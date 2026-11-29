import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from mbench import __main__ as command
from mbench.config import Cell, load_config
from mbench.core.regeneration_log import RegenerationLog
from mbench.startup import COMMITTED_CONFIG, Benchmark, BenchmarkLoadError
from mbench.task import TaskParameters
from mbench.task_builder import Task, UnfilledTask
from tests.benchmark_config import write_config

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

# A run of each subcommand, and a line its report prints for that run.
RUNS = {
    "catalogue": (["--seeds", "2"], "Catalogue report: 2 scenarios"),
    "challenge": (
        ["challenge", "--cell", "versions=2", "--tasks", "2"],
        "Challenge report: 2 tasks in 1 cells",
    ),
}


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


@pytest.mark.parametrize(("args", "line"), RUNS.values(), ids=RUNS.keys())
def test_a_run_writes_nothing_to_disk(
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
    assert done.stderr.splitlines()[-1] == "writes: []"


def test_a_benchmark_that_fails_to_load_ends_with_its_whole_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(path: Path) -> None:
        raise BenchmarkLoadError("what went wrong\n- a detail")

    monkeypatch.setattr(command, "load_benchmark", refused)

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
        f"\nnum_sessions 8, versions 1, latest, lures 0, {status}, hops 0\n"
        for status in ("answerable", "conflicting", "absent")
    ]
    at = [out.index(block) for block in blocks]
    assert at == sorted(at)


def test_options_choose_the_cells_the_tasks_and_the_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "challenge",
        "--cell",
        "versions=2",
        "--cell",
        "num_sessions=8, versions=4",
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
            f"\nnum_sessions 8, versions {versions}, latest, lures 0,"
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

    def no_tasks(
        benchmark: Benchmark, cells: Sequence[Cell], tasks: int, batch_seed: int
    ) -> Batch:
        seeds.append(batch_seed)
        return (), RegenerationLog[TaskParameters]()

    monkeypatch.setattr(command, "build_batch", no_tasks)
    args = ["challenge", "--seed", str(seed)]

    assert command.main([*args, "--config", str(write_config(tmp_path))]) == 0
    assert seeds == [seed]


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        (
            "versions=3",
            "error: versions = 3 is not a level of the grid (1, 2, 4)\n",
        ),
        # Breaks when dated mode is built: name another unbuilt level then.
        (
            "mode=dated",
            "error: challenge construction: mode = dated is not built yet\n",
        ),
    ],
    ids=["not_a_grid_level", "not_built_yet"],
)
def test_a_cell_the_command_cannot_build_ends_with_a_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    cell: str,
    message: str,
) -> None:
    args = [
        "challenge",
        "--cell",
        cell,
        "--config",
        str(write_config(tmp_path)),
    ]

    assert command.main(args) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == message


# The axes left out take the first cell's levels, so both name one cell.
def test_a_cell_named_twice_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(write_config(tmp_path))
    args = ["challenge", "--cell", "versions=1", "--cell", "hops=0"]

    assert command.main([*args, "--config", config]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: a cell is named twice: ")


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
