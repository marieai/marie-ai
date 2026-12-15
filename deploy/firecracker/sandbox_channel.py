"""Authenticated invocation and optional tool calls on the supervisor's private vsock."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

from deploy.marie_sandbox.agent_package import MANIFEST_LIMIT, WHEEL_LIMIT
from deploy.marie_sandbox.protocol import MAX_TEXT_BYTES, decode_json, wire_limit
from deploy.marie_sandbox.tool_contract import (
    MAX_TOOL_CALLS,
    MAX_TOOL_FRAMES,
    InvalidToolArguments,
    ToolChannel,
    valid_tool_frame,
)


class ProtocolError(ValueError):
    """The peer violated the sandbox wire contract."""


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
        return wire_limit(self.binding, direction)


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


def _send_invocation(
    sock: socket.socket,
    key: bytes,
    boot: Boot,
    payload: bytes,
    package: tuple[bytes, bytes] | None = None,
) -> None:
    if boot.binding['target']['contract'] == 'repository_agent':
        if package is None:
            raise ProtocolError('Missing bound package')
        _send(sock, key, b'manifest', package[0], MANIFEST_LIMIT)
        _send(sock, key, b'wheel', package[1], WHEEL_LIMIT)
    elif package is not None:
        raise ProtocolError('Unexpected package for installed workload')
    _send(sock, key, b'request', payload, boot.limit('input'))


def exchange(
    sock: socket.socket,
    key: bytes,
    boot: Boot,
    payload: bytes,
    package: tuple[bytes, bytes] | None = None,
) -> bytes:
    _send_invocation(sock, key, boot, payload, package)
    return _receive(sock, key, b'result', boot.limit('output'))


async def exchange_tools(
    sock: socket.socket,
    key: bytes,
    boot: Boot,
    payload: bytes,
    package: tuple[bytes, bytes],
    dispatch: ToolChannel,
) -> bytes:
    """Handle repository tool calls on the worker loop until the signed guest result arrives."""
    if boot.binding['target']['contract'] != 'repository_agent':
        raise ProtocolError('Unexpected tool channel')
    await asyncio.to_thread(_send_invocation, sock, key, boot, payload, package)
    seen: set[str] = set()
    for sequence in range(MAX_TOOL_FRAMES + 1):
        index = bytes([sequence])
        event = await asyncio.to_thread(
            _receive, sock, key, b'event' + index, boot.limit('output') + 1
        )
        if event[:1] == b'R':
            return event[1:]
        if event[:1] != b'C' or sequence == MAX_TOOL_FRAMES:
            raise ProtocolError('Unexpected tool dispatch')
        request = decode_json(event[1:])
        if (
            not isinstance(request, dict)
            or not valid_tool_frame(request)
            or ('checkpoint' not in request and len(event) > MAX_TEXT_BYTES + 1)
        ):
            raise ProtocolError('Invalid tool dispatch')
        if 'callId' in request:
            call_id = request['callId']
            if call_id in seen or len(seen) >= MAX_TOOL_CALLS:
                raise ProtocolError('Repeated or excessive tool call')
            seen.add(call_id)
            try:
                response = {
                    'result': await dispatch.dispatch(
                        call_id, request['toolId'], request['arguments']
                    )
                }
            except InvalidToolArguments as exc:
                response = {'error': str(exc)}
        else:
            dispatch.observe(request)
            response = {'result': None}
        reply = json.dumps(
            response,
            allow_nan=False,
            ensure_ascii=False,
            separators=(',', ':'),
        ).encode()
        await asyncio.to_thread(
            _send, sock, key, b'tool-reply' + index, reply, MAX_TEXT_BYTES
        )
    raise ProtocolError('Too many tool calls')


def serve_guest(sock: socket.socket, boot: Boot, handler: Callable[..., bytes]) -> None:
    """Serve exactly one turn. Never authorize a CID or accept another connection."""
    hello = _read(sock, 36)
    if not hello.startswith(_VERSION):
        raise ProtocolError('unknown protocol version')
    nonce = os.urandom(32)
    key = _proof(boot.key, hello + nonce, boot.context())
    sock.sendall(nonce + _proof(key, b'guest'))
    _verify(_read(sock, 32), _proof(key, b'host'))
    sock.sendall(_proof(key, b'ready'))
    package = None
    if boot.binding['target']['contract'] == 'repository_agent':
        package = (
            _receive(sock, key, b'manifest', MANIFEST_LIMIT),
            _receive(sock, key, b'wheel', WHEEL_LIMIT),
        )
    data = _receive(sock, key, b'request', boot.limit('input'))
    request = decode_json(data) if package is not None else None
    if isinstance(request, dict) and request.get('tools'):
        sequence = 0

        def dispatch(request: bytes) -> bytes:
            nonlocal sequence
            if sequence >= MAX_TOOL_FRAMES:
                raise ProtocolError('Too many tool calls')
            index = bytes([sequence])
            sequence += 1
            _send(sock, key, b'event' + index, b'C' + request, boot.limit('output') + 1)
            return _receive(sock, key, b'tool-reply' + index, MAX_TEXT_BYTES)

        result = handler(
            boot.binding, boot.attempt, data, package=package, tool_dispatch=dispatch
        )
        _send(
            sock,
            key,
            b'event' + bytes([sequence]),
            b'R' + result,
            boot.limit('output') + 1,
        )
        return
    result = (
        handler(boot.binding, boot.attempt, data, package=package)
        if package is not None
        else handler(boot.binding, boot.attempt, data)
    )
    _send(sock, key, b'result', result, boot.limit('output'))
