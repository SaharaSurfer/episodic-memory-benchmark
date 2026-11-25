import os
import subprocess
import sys
from pathlib import Path

import pytest

from mbench.__main__ import COMMITTED_CONFIG, main
from mbench.config import load_config

# The committed config with only its cheapest level, so a run takes a second.
SMALL = """\
pack = "finance"

[tiers]
edges = [8, 16, 28, 44]
mix = [1, 2, 1]

[grid]
num_sessions = [8]
"""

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


def _config(folder: Path, text: str = SMALL) -> Path:
    """A config file holding the text, in the folder."""

    path = folder / "benchmark.toml"
    path.write_text(text)
    return path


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

    assert main(["--seeds", "2"]) == 0

    out = capsys.readouterr().out
    scenarios = 2 * len(config.grid.num_sessions)
    assert out.startswith(f"Pack {config.pack!r}, seeds 0 to 1,")
    assert f"Catalogue report: {scenarios} scenarios" in out
    for tier in range(len(config.tiers.mix)):
        assert f"\n  tier {tier}: " in out


def test_the_same_options_print_the_same_report_under_any_hash_seed(
    tmp_path: Path,
) -> None:
    # In separate processes, so a report built in set order shows: one
    # process hashes strings the same way every time, and would hide it.
    args = ["-m", "mbench", "--seeds", "2", "--config", str(_config(tmp_path))]

    first, second = (
        _python(*args, env={"PYTHONHASHSEED": seed}) for seed in ("1", "2")
    )

    assert first.returncode == 0, first.stderr
    assert "Catalogue report: 2 scenarios" in first.stdout
    assert first.stdout == second.stdout


def test_a_run_writes_nothing_to_disk(tmp_path: Path) -> None:
    config = _config(tmp_path)

    done = _python(
        "-c",
        RECORD_WRITES,
        "--seeds",
        "1",
        "--config",
        str(config),
        env={"PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert done.returncode == 0, done.stderr
    assert "Catalogue report: 1 scenarios" in done.stdout
    assert done.stderr.splitlines()[-1] == "writes: []"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"finance"', '"kites"', "no pack named 'kites'; available: finance"),
        ("[8]", "[7]", "grid.num_sessions"),
    ],
    ids=["unknown_pack", "bad_field"],
)
def test_a_bad_config_ends_with_its_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
    message: str,
) -> None:
    config = _config(tmp_path, SMALL.replace(old, new))

    assert main(["--config", str(config)]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


def test_a_config_not_toml_ends_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path, "pack = \n")

    assert main(["--config", str(config)]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{config}: not TOML" in captured.err


def test_a_missing_config_ends_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "absent.toml"

    assert main(["--config", str(config)]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(config) in captured.err


@pytest.mark.parametrize("seeds", ["0", "-1", "two"])
def test_a_seed_count_not_one_or_more_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], seeds: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--seeds", seeds, "--config", str(_config(tmp_path))])

    assert raised.value.code != 0
    assert f"needs a whole number of 1 or more: {seeds!r}" in (
        capsys.readouterr().err
    )


def test_it_runs_as_a_module_of_mbench(tmp_path: Path) -> None:
    config = _config(tmp_path, SMALL.replace('"finance"', '"kites"'))

    done = _python("-m", "mbench", "--config", str(config))

    assert done.returncode == 1
    assert "available: finance" in done.stderr
    assert "Traceback" not in done.stderr
