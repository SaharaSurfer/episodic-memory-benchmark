import sys
import tomllib
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mbench.config import BadConfig, load_config
from mbench.packs.checks.rules import PackLoadError
from mbench.packs.loader import load
from mbench.packs.lookup import NotAPack, find_pack
from tools.graph_viewer.routes import Viewer

COMMITTED_CONFIG = Path(__file__).resolve().parents[2] / "benchmark.toml"
# The loopback address only, so starting the viewer exposes nothing.
LOOPBACK = "127.0.0.1"
PORT = 8765
HIGHEST_PORT = 65535


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the viewer on the loopback address until interrupted."""

    options = _parser().parse_args(argv)
    config_path: Path = options.config
    port: int = options.port

    # A mistake in the config or its pack ends with its message, not a
    # traceback, as the catalogue command does: the reader fixes the file.
    try:
        config = load_config(config_path)
        pack = load(find_pack(config.pack))
    except OSError as error:
        return _fail(f"{config_path}: {error.strerror or error}")
    except tomllib.TOMLDecodeError as error:
        return _fail(f"{config_path}: not TOML: {error}")
    except PackLoadError as error:
        failures = "; ".join(str(failure) for failure in error.failures)
        return _fail(f"{config_path}: pack fails its load checks: {failures}")
    except (BadConfig, NotAPack) as error:
        return _fail(f"{config_path}: {error}")

    server = ThreadingHTTPServer(
        (LOOPBACK, port), _handler(Viewer(config, pack))
    )

    print(f"Graph viewer at http://{LOOPBACK}:{port}/ (Ctrl-C stops it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

    return 0


def _handler(viewer: Viewer) -> type[BaseHTTPRequestHandler]:
    """A request handler that answers every GET from the viewer's routes."""

    class Handler(BaseHTTPRequestHandler):
        """Writes the viewer's response to the request out as HTTP."""

        def do_GET(self) -> None:
            """Answer the request."""

            response = viewer.respond(self.path)

            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.end_headers()
            self.wfile.write(response.body)

    return Handler


def _parser() -> ArgumentParser:
    """The command's options."""

    parser = ArgumentParser(
        prog="python -m tools.graph_viewer",
        description=(
            "Serve the graph viewer on the loopback address. Each scenario is"
            " generated on request; nothing is written to disk."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=COMMITTED_CONFIG,
        help="the benchmark config (default: the committed benchmark.toml)",
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=PORT,
        help=f"the port to listen on (default {PORT})",
    )

    return parser


def _port(text: str) -> int:
    """A port number from 1 to 65535, read from an option."""

    try:
        number = int(text)
    except ValueError:
        # Not a number reads as no port, so both mistakes get the one message.
        number = 0

    if not 1 <= number <= HIGHEST_PORT:
        raise ArgumentTypeError(
            f"needs a port from 1 to {HIGHEST_PORT}: {text!r}"
        )

    return number


def _fail(message: str) -> int:
    """Say what went wrong on standard error; the failing exit status."""

    print(f"error: {message}", file=sys.stderr)

    return 1


if __name__ == "__main__":
    sys.exit(main())
