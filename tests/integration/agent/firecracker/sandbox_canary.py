"""Synthetic endpoints installed exclusively in the disposable KVM canary profile."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from deploy.marie_sandbox.guest import main


class SyntheticHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != '/health':
            self.send_error(404)
            return
        self._send(b'ready')

    def do_POST(self) -> None:
        size = int(self.headers.get('Content-Length', '0'))
        if self.path != '/v1/chat/completions' or not 0 < size < 65536:
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(size))
        if body['model'] != 'deployment-model' or 'canary' not in str(body['messages']):
            self.send_error(403)
            return
        self._send(
            json.dumps(
                {
                    'id': 'synthetic',
                    'object': 'chat.completion',
                    'created': 1,
                    'model': body['model'],
                    'choices': [
                        {
                            'index': 0,
                            'finish_reason': 'stop',
                            'message': {
                                'role': 'assistant',
                                'content': 'canary passed',
                            },
                        }
                    ],
                    'usage': {
                        'prompt_tokens': 1,
                        'completion_tokens': 2,
                        'total_tokens': 3,
                    },
                }
            ).encode()
        )


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1', 8765), SyntheticHandler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        main()
