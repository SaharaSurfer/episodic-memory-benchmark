import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import pytest

from mbench.startup import Benchmark, BenchmarkLoadError
from tests.benchmark_config import FINANCE_LINE
from tools.graph_viewer import __main__ as command
from tools.graph_viewer.routes import Response, Viewer

ROOT = Path(__file__).resolve().parents[3]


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


def test_starting_on_the_committed_config_warns_in_one_line(
    bound: list[tuple[str, int]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert command.main([]) == 0

    assert capsys.readouterr().err == FINANCE_LINE


@pytest.mark.parametrize("port", ["0", "-1", "65536", "http"])
def test_a_port_not_from_1_to_65535_is_refused(
    capsys: pytest.CaptureFixture[str], port: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        command.main(["--port", port])

    assert raised.value.code != 0
    assert f"needs a port from 1 to 65535: {port!r}" in capsys.readouterr().err


@pytest.fixture
def viewers(monkeypatch: pytest.MonkeyPatch) -> list[Viewer]:
    """The viewers the command serves, as it makes them."""

    made: list[Viewer] = []

    def making(benchmark: Benchmark, batch: Path | None = None) -> Viewer:
        """A viewer as the command asked for it, recorded."""

        viewer = Viewer(benchmark, batch=batch)
        made.append(viewer)
        return viewer

    monkeypatch.setattr(command, "Viewer", making)

    return made


def test_the_tasks_option_hands_the_viewer_its_directory(
    bound: list[tuple[str, int]], viewers: list[Viewer], tmp_path: Path
) -> None:
    assert command.main(["--tasks", str(tmp_path)]) == 0

    [viewer] = viewers
    assert viewer.batch == tmp_path


def test_without_the_tasks_option_the_viewer_has_no_directory(
    bound: list[tuple[str, int]], viewers: list[Viewer]
) -> None:
    assert command.main([]) == 0

    [viewer] = viewers
    assert viewer.batch is None


def test_a_benchmark_that_fails_to_load_ends_with_its_whole_message(
    bound: list[tuple[str, int]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refused(path: Path) -> None:
        raise BenchmarkLoadError("what went wrong\n- a detail")

    monkeypatch.setattr(command, "start_benchmark", refused)

    assert command.main([]) == 1

    captured = capsys.readouterr()
    assert bound == []
    assert captured.out == ""
    assert captured.err == "error: what went wrong\n- a detail\n"


@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_server_sends_a_responses_own_headers() -> None:
    answer = Response(
        HTTPStatus.OK,
        "text/plain",
        b"ok",
        (("Server-Timing", "backbone;dur=1.5"),),
    )
    # Port 0 takes any free port.
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), command._handler(lambda _target: answer)
    )
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        with urlopen(f"http://127.0.0.1:{port}/") as sent:
            headers, body = sent.headers, sent.read()
    finally:
        server.shutdown()
        server.server_close()

    assert body == b"ok"
    assert headers["Content-Type"] == "text/plain"
    assert headers["Server-Timing"] == "backbone;dur=1.5"


def test_it_runs_as_a_module_without_a_traceback(tmp_path: Path) -> None:
    config = tmp_path / "absent.toml"

    done = subprocess.run(
        [sys.executable, "-m", "tools.graph_viewer", "--config", str(config)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 1
    assert done.stderr.startswith("error: ")
    assert "Traceback" not in done.stderr
