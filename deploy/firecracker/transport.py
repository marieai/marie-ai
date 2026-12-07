"""Length-prefixed JSON for one private, ordered attempt connection."""

from __future__ import annotations

import json
import re
import socket
import struct
from typing import Any

MAX_FRAME = 1024 * 1024
KINDS = frozenset(
    {
        'ready',
        'start',
        'resume',
        'model_request',
        'model_result',
        'tool_request',
        'tool_result',
        'terminal',
        'error',
        'cancel',
        'suspended',
    }
)


class ProtocolError(ValueError):
    """The peer violated the attempt wire contract."""


def _validate(frame: dict, expected: int) -> None:
    if (
        not isinstance(frame, dict)
        or set(frame) != {'v', 'seq', 'kind', 'id', 'payload'}
        or type(frame['v']) is not int
        or frame['v'] != 1
        or type(frame['seq']) is not int
        or frame['seq'] != expected
        or not isinstance(frame['kind'], str)
        or frame['kind'] not in KINDS
        or not isinstance(frame['id'], str)
        or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', frame['id'])
        or not isinstance(frame['payload'], dict)
    ):
        raise ProtocolError('invalid frame envelope')


def _strict_object(pairs: list[tuple[str, Any]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ProtocolError('duplicate JSON key')
    return value


def _reject_constant(value: str) -> None:
    raise ProtocolError('nonfinite JSON number')


class Channel:
    """Use a single reader and single writer for each direction."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._incoming = 1
        self._outgoing = 1

    def send(self, kind: str, request_id: str, payload: dict) -> None:
        frame = dict(v=1, seq=self._outgoing, kind=kind, id=request_id, payload=payload)
        _validate(frame, self._outgoing)
        data = json.dumps(frame, allow_nan=False, separators=(',', ':')).encode()
        if len(data) > MAX_FRAME:
            raise ProtocolError('frame exceeds limit')
        self.sock.sendall(struct.pack('!I', len(data)) + data)
        self._outgoing += 1

    def _read(self, size: int) -> bytes:
        result = bytearray()
        while len(result) < size:
            chunk = self.sock.recv(size - len(result))
            if not chunk:
                raise EOFError('attempt channel closed')
            result.extend(chunk)
        return bytes(result)

    def receive(self) -> tuple[str, str, dict]:
        (size,) = struct.unpack('!I', self._read(4))
        if not 0 < size <= MAX_FRAME:
            raise ProtocolError('invalid frame length')
        try:
            frame = json.loads(
                self._read(size).decode('utf-8'),
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except (ValueError, RecursionError) as error:
            raise ProtocolError('invalid JSON') from error
        _validate(frame, self._incoming)
        self._incoming += 1
        return frame['kind'], frame['id'], frame['payload']
