"""Loopback endpoint inside the local development guest. No guest network device."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES


@contextmanager
def model_relay(forward: Callable[[bytes], bytes]) -> Iterator[None]:
    """Relay only the body of a bounded non-streaming model request."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            self.connection.settimeout(5)
            size = self.headers.get('Content-Length', '')
            if (
                self.path != '/v1/chat/completions'
                or 'Transfer-Encoding' in self.headers
                or not size.isdigit()
                or len(size) > 7
                or not 0 < int(size) <= MAX_WIRE_BYTES
            ):
                self.send_error(400)
                return
            body = self.rfile.read(int(size))
            if len(body) != int(size):
                return
            response = forward(body)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with HTTPServer(('127.0.0.1', 8765), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()
