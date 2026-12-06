import ast
import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import pytest

from mbench import __main__ as command
from mbench.batch_directory import list_batch
from mbench.build_pass import write_batch
from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.config import BenchmarkConfig, load_config
from mbench.core.records.log import Log
from mbench.core.regeneration_log import RegenerationLog
from mbench.packs.spec import LoadedPack
from mbench.startup import (
    COMMITTED_CONFIG,
    Benchmark,
    BenchmarkLoadError,
    start_benchmark,
)
from mbench.task import BatchParameters, TaskParameters
from mbench.task_builder import ChallengeConstruction, Task, UnfilledTask
from tests.benchmark_config import FINANCE_LINE, write_config
from tests.directory import files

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
        f"\nnum_sessions 8, versions 1, latest, lures 0, {status}, hops 0\n"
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

    def no_tasks(benchmark: Benchmark, batch: BatchParameters) -> Batch:
        seeds.append(batch.batch_seed)
        return (), RegenerationLog[TaskParameters]()

    monkeypatch.setattr(command, "build_batch", no_tasks)
    args = ["challenge", "--seed", str(seed)]

    assert command.main([*args, "--config", str(write_config(tmp_path))]) == 0
    assert seeds == [seed]


def test_a_cell_off_the_grid_ends_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "challenge",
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
    assert capsys.readouterr().out == f"Wrote 4 tasks, 0 unfilled, to {out}\n"


def _none_when_absent(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """Construction, finding no candidate for an absent cell's task."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)
    if spec.status is Status.ABSENT:
        return NoCandidateLeft(outcome.report)

    return outcome


# A stand-in construction, so the count is known: of the default cells, one
# per status, the absent one's tasks are all unfilled.
def test_build_counts_the_unfilled_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, out = write_config(tmp_path), tmp_path / "batch"
    monkeypatch.setattr(
        command,
        "write_batch",
        partial(write_batch, construction=_none_when_absent),
    )
    args = ["build", "--tasks", "2", "--config", str(config)]

    assert command.main([*args, "--out", str(out)]) == 0

    assert capsys.readouterr().out == f"Wrote 6 tasks, 2 unfilled, to {out}\n"


def test_build_uses_an_empty_out_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "batch"
    out.mkdir()
    args = ["build", "--config", str(write_config(tmp_path)), "--out", str(out)]

    assert command.main(args) == 0

    assert capsys.readouterr().out == f"Wrote 3 tasks, 0 unfilled, to {out}\n"
    assert (out / "batch.json").is_file()


def test_build_refuses_an_out_it_cannot_make_in_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    blocker = tmp_path / "a_file"
    blocker.write_text("mine\n")
    out = blocker / "batch"
    args = ["build", "--config", str(config), "--out", str(out)]

    assert command.main(args) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == f"error: {out}: Not a directory"


def _raising_on_the_second(raised: BaseException) -> ChallengeConstruction:
    """Construction, raising that on the batch's second task."""

    built: list[int] = []

    def construction(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """The real construction, until the second task."""

        if task_seed not in built:
            built.append(task_seed)
        if len(built) == 2:
            raise raised

        return construct_challenge(base, pack, config, spec, task_seed)

    return construction


def _build_stopped_by(
    raised: BaseException, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, Path]:
    """Build one cell's two tasks, the second raising; the status and out."""

    config, out = write_config(tmp_path), tmp_path / "batch"
    monkeypatch.setattr(
        command,
        "write_batch",
        partial(write_batch, construction=_raising_on_the_second(raised)),
    )
    args = ["build", "--cell", "versions=1", "--tasks", "2"]

    status = command.main([*args, "--config", str(config), "--out", str(out)])

    return status, out


def test_build_stopped_by_a_task_names_it_and_the_error_in_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out = _build_stopped_by(
        RuntimeError("construction failed"), tmp_path, monkeypatch
    )

    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "error: task 8-1-latest-0-answerable-0 index 1:"
        " RuntimeError: construction failed"
    )
    assert not list_batch(start_benchmark(write_config(tmp_path)), out).complete


def test_build_interrupted_keeps_its_tasks_and_names_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out = _build_stopped_by(KeyboardInterrupt(), tmp_path, monkeypatch)

    assert status == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "error: task 8-1-latest-0-answerable-0 index 1: interrupted; the tasks"
        f" before it stay in {out}, and --resume builds the rest"
    )
    listing = list_batch(start_benchmark(write_config(tmp_path)), out)
    assert not listing.complete
    assert [task.place.index for task in listing.tasks] == [0]


def test_build_resume_finishes_a_stopped_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, out = _build_stopped_by(
        RuntimeError("construction failed"), tmp_path, monkeypatch
    )
    assert status == 1
    monkeypatch.undo()
    capsys.readouterr()
    args = ["build", "--cell", "versions=1", "--tasks", "2", "--resume"]
    config = write_config(tmp_path)

    status = command.main([*args, "--config", str(config), "--out", str(out)])

    assert status == 0
    assert capsys.readouterr().out == f"Wrote 2 tasks, 0 unfilled, to {out}\n"
    assert list_batch(start_benchmark(config), out).complete


def test_build_resume_of_a_complete_batch_says_so_and_builds_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, out = write_config(tmp_path), tmp_path / "batch"
    args = ["build", "--config", str(config), "--out", str(out)]
    assert command.main(args) == 0
    capsys.readouterr()
    monkeypatch.setattr(
        command,
        "write_batch",
        partial(write_batch, construction=_raising_on_the_second(SystemExit())),
    )

    assert command.main([*args, "--resume"]) == 0

    assert capsys.readouterr().out == (
        f"The batch in {out} is complete already; nothing to build\n"
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--seed", "3"], "{out}: holds another batch: its seed is 0, not 3"),
        ([], "{out}: holds no batch to resume"),
    ],
    ids=["another batch", "no batch"],
)
def test_build_refuses_a_resume_in_one_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    message: str,
) -> None:
    config, out = write_config(tmp_path), tmp_path / "batch"
    args = ["build", "--config", str(config), "--out", str(out)]
    # The batch to resume, or a directory holding none.
    if options:
        assert command.main(args) == 0
    else:
        out.mkdir()
        (out / "notes.txt").write_text("mine\n")
    capsys.readouterr()

    assert command.main([*args, *options, "--resume"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == "error: " + message.format(out=out)


def test_build_needs_an_out_directory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["build", "--tasks", "1"])

    assert raised.value.code == 2
    assert "the following arguments are required: --out" in (
        capsys.readouterr().err
    )


def test_build_refuses_a_directory_that_holds_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "batch"
    out.mkdir()
    (out / "notes.txt").write_text("mine\n")
    args = ["build", "--config", str(write_config(tmp_path)), "--out", str(out)]

    assert command.main(args) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    # The pack's load warnings may come before it.
    errors = [
        line for line in captured.err.splitlines() if line.startswith("error")
    ]
    assert errors == [f"error: {out}: holds files already"]
    assert captured.err.endswith(f"{errors[0]}\n")
    assert [path.name for path in out.iterdir()] == ["notes.txt"]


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


@pytest.mark.parametrize("subcommand", ["catalogue", "challenge"])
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
