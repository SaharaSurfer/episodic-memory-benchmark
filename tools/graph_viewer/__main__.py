import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mbench.config import load_config
from mbench.packs.loader import load
from mbench.packs.lookup import find_pack
from tools.graph_viewer.routes import Viewer

COMMITTED_CONFIG = Path(__file__).resolve().parents[2] / "benchmark.toml"
# The loopback address only, so starting the viewer exposes nothing.
LOOPBACK = "127.0.0.1"
PORT = 8765


def main() -> int:
    """Serve the viewer on the loopback address until interrupted."""

    config = load_config(COMMITTED_CONFIG)
    viewer = Viewer(config, load(find_pack(config.pack)))
    server = ThreadingHTTPServer((LOOPBACK, PORT), _handler(viewer))

    print(f"Graph viewer at http://{LOOPBACK}:{PORT}/ (Ctrl-C stops it)")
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


if __name__ == "__main__":
    sys.exit(main())
