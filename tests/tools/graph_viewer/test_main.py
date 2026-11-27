import subprocess
import sys
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from mbench.packs.declared import Pack
from mbench.packs.lookup import find_pack
from tools.graph_viewer import __main__ as command

ROOT = Path(__file__).resolve().parents[3]

# The committed config with only its cheapest level.
SMALL = """\
pack = "finance"

[tiers]
edges = [8, 16, 28, 44]
mix = [1, 2, 1]

[grid]
num_sessions = [8]
"""


@pytest.fixture
def bound(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """The addresses the command listens on, with no socket opened."""

    addresses: list[tuple[str, int]] = []

    class Server:
        """Stands in for the server: records its address, opens no socket."""

        def __init__(
            self,
            address: tuple[str, int],
            handler: type[BaseHTTPRequestHandler],
        ) -> None:
            """Record where the command asked to listen."""

            addresses.append(address)

        def serve_forever(self) -> None:
            """Stop at once, as Ctrl-C would."""

            raise KeyboardInterrupt

        def server_close(self) -> None:
            """Nothing to close."""

    monkeypatch.setattr(command, "ThreadingHTTPServer", Server)

    return addresses


def _config(folder: Path, text: str = SMALL) -> Path:
    """A config file holding the text, in the folder."""

    path = folder / "benchmark.toml"
    path.write_text(text)
    return path


def _ends_with_one_line(
    capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    """The command fails, printing one line holding the message, no more."""

    assert command.main(argv) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1
    assert message in captured.err


@pytest.mark.parametrize(
    ("argv", "port"),
    [([], command.PORT), (["--port", "9123"], 9123)],
    ids=["default_port", "port_option"],
)
def test_the_command_listens_on_loopback_and_prints_the_address(
    bound: list[tuple[str, int]],
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    port: int,
) -> None:
    assert command.main(argv) == 0

    assert bound == [("127.0.0.1", port)]
    assert f"http://127.0.0.1:{port}/" in capsys.readouterr().out


@pytest.mark.parametrize("port", ["0", "-1", "65536", "http"])
def test_a_port_not_from_1_to_65535_is_refused(
    capsys: pytest.CaptureFixture[str], port: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["--port", port])

    assert raised.value.code != 0
    assert f"needs a port from 1 to 65535: {port!r}" in capsys.readouterr().err


def test_a_missing_config_ends_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "absent.toml"

    _ends_with_one_line(capsys, ["--config", str(config)], str(config))


def test_a_config_not_toml_ends_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path, "pack = \n")

    _ends_with_one_line(
        capsys, ["--config", str(config)], f"{config}: not TOML"
    )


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

    _ends_with_one_line(capsys, ["--config", str(config)], message)


def test_a_pack_that_fails_to_load_ends_with_its_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The finance pack with its persona files gone: it fails its load checks.
    def without_personas(name: str) -> Pack:
        return replace(find_pack(name), folder=tmp_path)

    monkeypatch.setattr(command, "find_pack", without_personas)

    _ends_with_one_line(
        capsys,
        ["--config", str(_config(tmp_path))],
        "pack fails its load checks: ",
    )


def test_it_runs_as_a_module_without_a_traceback(tmp_path: Path) -> None:
    config = _config(tmp_path, SMALL.replace('"finance"', '"kites"'))

    done = subprocess.run(
        [sys.executable, "-m", "tools.graph_viewer", "--config", str(config)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 1
    assert len(done.stderr.splitlines()) == 1
    assert "Traceback" not in done.stderr
