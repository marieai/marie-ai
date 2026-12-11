"""Run a loopback receiver for the Marie event delivery walkthrough."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import UUID


class DeliveryConflict(ValueError):
    """The supplied delivery ID already identifies another request."""


def _record_export(database: Path, delivery_id: str, raw: bytes) -> bytes:
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get('document_id'), str):
        raise ValueError('Expected a document ID')
    if not data['document_id'] or type(data.get('revision')) is not int:
        raise ValueError('Expected a document ID and integer revision')
    digest = hashlib.sha256(raw).digest()
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        previous = db.execute(
            'SELECT digest, receipt FROM receipts WHERE delivery_id = ?', (delivery_id,)
        ).fetchone()
        if previous:
            if previous[0] != digest:
                raise DeliveryConflict
            return previous[1]

        export = db.execute(
            'INSERT INTO exports(document_id, revision) VALUES (?, ?)',
            (data['document_id'], data['revision']),
        )
        receipt = json.dumps(
            {'delivery_id': delivery_id, 'export_id': export.lastrowid}
        ).encode()
        db.execute(
            'INSERT INTO receipts VALUES (?, ?, ?)', (delivery_id, digest, receipt)
        )
        return receipt


class ExportReceiver(BaseHTTPRequestHandler):
    database: Path
    signing_key: bytes
    withhold_ack: bool

    def do_POST(self) -> None:
        if self.path != '/exports':
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', ''))
            delivery_id = str(UUID(self.headers.get('X-Marie-Delivery-Id', '')))
        except ValueError:
            self.send_error(400)
            return
        if not 0 < length <= 256 * 1024:
            self.send_error(413)
            return
        raw = self.rfile.read(length)
        expected = (
            b'sha256=' + hmac.digest(self.signing_key, raw, 'sha256').hex().encode()
        )
        if not hmac.compare_digest(
            expected, self.headers.get('X-Marie-Signature', '').encode()
        ):
            self.send_error(401)
            return
        try:
            receipt = _record_export(self.database, delivery_id, raw)
        except DeliveryConflict:
            self.send_error(409)
            return
        except (ValueError, OverflowError, RecursionError):
            self.send_error(400)
            return
        if self.withhold_ack:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(receipt)))
        self.end_headers()
        self.wfile.write(receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--signing-key-file', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8099)
    parser.add_argument(
        '--withhold-ack', action='store_true', help='Return 503 after committing'
    )
    args = parser.parse_args()
    key = args.signing_key_file.read_bytes().removesuffix(b'\n').removesuffix(b'\r')
    if not 16 <= len(key) <= 4096:
        parser.error('Use a 16–4096 byte signing key')
    ExportReceiver.signing_key = key
    ExportReceiver.database = args.database
    ExportReceiver.withhold_ack = args.withhold_ack
    with closing(sqlite3.connect(args.database)) as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS exports(
                id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS receipts(
                delivery_id TEXT PRIMARY KEY, digest BLOB NOT NULL, receipt BLOB NOT NULL
            );
        ''')
    with HTTPServer(('127.0.0.1', args.port), ExportReceiver) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
