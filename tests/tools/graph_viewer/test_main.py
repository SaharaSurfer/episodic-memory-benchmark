from http.server import BaseHTTPRequestHandler

import pytest

from tools.graph_viewer import __main__ as command


def test_the_command_listens_on_loopback_and_prints_the_address(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bound: list[tuple[str, int]] = []

    class Server:
        """Stands in for the server: records its address, opens no socket."""

        def __init__(
            self,
            address: tuple[str, int],
            handler: type[BaseHTTPRequestHandler],
        ) -> None:
            """Record where the command asked to listen."""

            bound.append(address)

        def serve_forever(self) -> None:
            """Stop at once, as Ctrl-C would."""

            raise KeyboardInterrupt

        def server_close(self) -> None:
            """Nothing to close."""

    monkeypatch.setattr(command, "ThreadingHTTPServer", Server)

    assert command.main() == 0

    assert bound == [("127.0.0.1", command.PORT)]
    assert f"http://127.0.0.1:{command.PORT}/" in capsys.readouterr().out
