import sys
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mbench.startup import (
    COMMITTED_CONFIG,
    BenchmarkLoadError,
    start_benchmark,
)
from tools.graph_viewer.routes import Response, Viewer

# The loopback address only, so starting the viewer exposes nothing.
LOOPBACK = "127.0.0.1"
PORT = 8765
HIGHEST_PORT = 65535


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the viewer on the loopback address until interrupted."""

    options = _parser().parse_args(argv)
    config_path: Path = options.config
    port: int = options.port
    batch: Path | None = options.tasks

    try:
        benchmark = start_benchmark(config_path)
    except BenchmarkLoadError as error:
        return _fail(str(error))

    server = ThreadingHTTPServer(
        (LOOPBACK, port), _handler(Viewer(benchmark, batch=batch).respond)
    )

    print(f"Graph viewer at http://{LOOPBACK}:{port}/ (Ctrl-C stops it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

    return 0


def _handler(
    respond: Callable[[str], Response],
) -> type[BaseHTTPRequestHandler]:
    """A request handler that answers every GET by `respond`'s response."""

    class Handler(BaseHTTPRequestHandler):
        """Writes the response to the request out as HTTP."""

        def do_GET(self) -> None:
            """Answer the request."""

            response = respond(self.path)

            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            for name, value in response.headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(response.body)

    return Handler


def _parser() -> ArgumentParser:
    """The command's options."""

    parser = ArgumentParser(
        prog="python -m tools.graph_viewer",
        description=(
            "Serve the graph viewer on the loopback address. Each scenario is"
            " generated when first asked for and kept in memory, and a batch"
            " directory is only read: nothing is written to disk."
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
    parser.add_argument(
        "--tasks",
        type=Path,
        metavar="DIR",
        help="a batch directory, listed on the page at start (default: none)",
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
