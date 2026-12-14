"""One authenticated request and reply over the supervisor's private vsock FD."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES

from .transport import ProtocolError

_VERSION = b'MSB1'
BOOT_SIZE = 65536


@dataclass(frozen=True)
class Boot:
    """Private boot input. Transfer only over the trusted control path and boot drive."""

    binding: dict
    attempt: str
    key: bytes = field(repr=False)

    @classmethod
    def create(cls, binding: dict, attempt: str) -> Boot:
        return cls(binding, attempt, os.urandom(32))

    def context(self) -> bytes:
        return json.dumps(
            [self.attempt, self.binding],
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode()

    def drive(self) -> bytes:
        data = _VERSION + self.key + self.context()
        if len(data) > BOOT_SIZE:
            raise ProtocolError('boot input too large')
        return data.ljust(BOOT_SIZE, b'\0')

    @classmethod
    def read(cls, data: bytes) -> Boot:
        if len(data) != BOOT_SIZE or not data.startswith(_VERSION):
            raise ProtocolError('invalid boot input')
        attempt, binding = json.loads(data[36:].rstrip(b'\0'))
        return cls(binding, attempt, data[4:36])

    def limit(self, direction: str) -> int:
        if self.binding['target']['contract'] == 'application':
            return MAX_WIRE_BYTES
        size = self.binding[f'max_{direction}_bytes']
        return min(4 * ((size + 2) // 3) + 65536, 64 << 20)


def _read(sock: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        part = sock.recv(min(65536, size - len(data)))
        if not part:
            raise EOFError('sandbox channel closed')
        data.extend(part)
    return bytes(data)


def _proof(key: bytes, role: bytes, body: bytes = b'') -> bytes:
    mac = hmac.new(key, role, hashlib.sha256)
    mac.update(body)
    return mac.digest()


def _verify(actual: bytes, expected: bytes) -> None:
    if not hmac.compare_digest(actual, expected):
        raise ProtocolError('guest authentication failed')


def _send(
    sock: socket.socket, key: bytes, role: bytes, data: bytes, limit: int
) -> None:
    if not 0 < len(data) <= limit:
        raise ProtocolError('invalid sandbox message length')
    sock.sendall(struct.pack('!I', len(data)) + _proof(key, role, data))
    sock.sendall(data)


def _receive(sock: socket.socket, key: bytes, role: bytes, limit: int) -> bytes:
    (size,) = struct.unpack('!I', _read(sock, 4))
    if not 0 < size <= limit:
        raise ProtocolError('invalid sandbox message length')
    signature = _read(sock, 32)
    data = _read(sock, size)
    _verify(signature, _proof(key, role, data))
    return data


def connect_guest(sock: socket.socket, boot: Boot) -> bytes:
    """Authenticate both endpoints and wait for the installed handler."""
    hello = _VERSION + os.urandom(32)
    sock.sendall(hello)
    key = _proof(boot.key, hello + _read(sock, 32), boot.context())
    _verify(_read(sock, 32), _proof(key, b'guest'))
    sock.sendall(_proof(key, b'host'))
    _verify(_read(sock, 32), _proof(key, b'ready'))
    return key


def exchange(sock: socket.socket, key: bytes, boot: Boot, payload: bytes) -> bytes:
    _send(sock, key, b'request', payload, boot.limit('input'))
    return _receive(sock, key, b'result', boot.limit('output'))


def serve_guest(
    sock: socket.socket, boot: Boot, handler: Callable[[dict, str, bytes], bytes]
) -> None:
    """Serve exactly one turn. Never authorize a CID or accept another connection."""
    hello = _read(sock, 36)
    if not hello.startswith(_VERSION):
        raise ProtocolError('unknown protocol version')
    nonce = os.urandom(32)
    key = _proof(boot.key, hello + nonce, boot.context())
    sock.sendall(nonce + _proof(key, b'guest'))
    _verify(_read(sock, 32), _proof(key, b'host'))
    sock.sendall(_proof(key, b'ready'))
    data = _receive(sock, key, b'request', boot.limit('input'))
    result = handler(boot.binding, boot.attempt, data)
    _send(sock, key, b'result', result, boot.limit('output'))
