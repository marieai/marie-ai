"""Authenticated invocation and optional tool calls on the supervisor's private vsock."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import socket
import struct
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from deploy.marie_sandbox.agent_package import MANIFEST_LIMIT, WHEEL_LIMIT
from deploy.marie_sandbox.protocol import (
    MAX_TEXT_BYTES,
    MAX_WIRE_BYTES,
    decode_json,
    wire_limit,
)
from deploy.marie_sandbox.tool_contract import (
    ARTIFACT_LIMIT,
    MAX_TOOL_CALLS,
    MAX_TOOL_FRAMES,
    RESOURCE_COUNT,
    RESOURCE_LIMIT,
    InvalidToolArguments,
    ToolChannel,
    valid_resource_path,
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


def _event_index(sequence: int) -> bytes:
    # Preserve the existing event tags for older single-agent guests.
    return bytes([sequence]) if sequence < 256 else struct.pack('!I', sequence)


async def exchange_tools(
    sock: socket.socket,
    key: bytes,
    boot: Boot,
    payload: bytes,
    package: tuple[bytes, bytes],
    dispatch: ToolChannel,
    *,
    complete: Callable[[str, bytes], Awaitable[bytes]] | None = None,
) -> bytes:
    """Handle repository tool calls on the worker loop until the signed guest result arrives."""
    if boot.binding['target']['contract'] != 'repository_agent':
        raise ProtocolError('Unexpected tool channel')
    if dispatch.initial_package:
        package = dispatch.initial_package

    selected_model = None
    resources_sent = False

    async def workspace_call(name: str, source: tuple[str, bytes] | None) -> bytes:
        nonlocal used_workspace, resources_sent
        resources = None
        if name == 'execute_python' and dispatch.resources and not resources_sent:
            resources = await dispatch.resources()
            resources_sent = True
        used_workspace = True
        # Only a host-authorized grant can open these separately authenticated frames.
        permit = json.dumps(
            {
                'workspaceTool': name,
                'input': source[0] if source else None,
                **({'resources': list(resources)} if resources is not None else {}),
            },
            ensure_ascii=False,
        ).encode()
        await asyncio.to_thread(
            _send, sock, key, b'tool-reply' + index, permit, MAX_TEXT_BYTES
        )
        if source:
            await asyncio.to_thread(
                _send, sock, key, b'input' + index, source[1], ARTIFACT_LIMIT
            )
        if resources:
            for i, content in enumerate(resources.values()):
                await asyncio.to_thread(
                    _send,
                    sock,
                    key,
                    b'resource' + index + bytes([i]),
                    content,
                    ARTIFACT_LIMIT,
                )
        maximum = ARTIFACT_LIMIT if name == 'publish_artifact' else MAX_TEXT_BYTES
        return await asyncio.to_thread(
            _receive, sock, key, b'workspace' + index, maximum + 1
        )

    async def send(data: bytes, files: tuple[bytes, bytes]) -> None:
        nonlocal selected_model
        # Only host-admitted files select the model. A handoff can change it.
        if complete is not None:
            manifest = decode_json(files[0], MANIFEST_LIMIT)
            if not isinstance(manifest, dict) or not isinstance(
                manifest.get('modelId'), str
            ):
                raise ProtocolError('Missing admitted model')
            selected_model = manifest['modelId']
        await asyncio.to_thread(_send_invocation, sock, key, boot, data, files)
        if dispatch.sibling and (peer := dispatch.sibling()):
            await asyncio.to_thread(
                _send_invocation, sock, _proof(key, b'sibling'), boot, *peer
            )

    def timeout() -> asyncio.Timeout:
        left = dispatch.remaining() if dispatch.remaining else None
        if left is not None and left <= 0:
            raise TimeoutError('Member budget exhausted')
        return asyncio.timeout(left)

    async with timeout():
        await send(payload, package)
    seen: set[str] = set()
    calls = 0
    completions = 0
    limit = MAX_TOOL_FRAMES + (2000 if dispatch.advance else 0)
    for sequence in range(limit + 1):
        index = _event_index(sequence)
        async with timeout():
            event = await asyncio.to_thread(
                _receive, sock, key, b'event' + index, boot.limit('output') + 1
            )
        if event[:1] == b'M':
            if (
                complete is None
                or selected_model is None
                or completions >= 16
                or sequence == limit
            ):
                raise ProtocolError('Model relay unavailable')
            completions += 1
            async with timeout():
                response = await complete(selected_model, event[1:])
                await asyncio.to_thread(
                    _send, sock, key, b'model-reply' + index, response, MAX_WIRE_BYTES
                )
            continue
        completed = event[:1] == b'R'
        if completed and dispatch.advance is None:
            return event[1:]
        request = decode_json(event[1:])
        if not isinstance(request, dict) or (
            not completed
            and (
                event[:1] != b'C'
                or sequence == limit
                or not valid_tool_frame(request)
                or ('checkpoint' not in request and len(event) > MAX_TEXT_BYTES + 1)
            )
        ):
            raise ProtocolError('Invalid tool dispatch')
        if dispatch.advance and (completed or 'checkpoint' in request):
            if sequence == limit and not completed:
                raise ProtocolError('Too many participant frames')
            async with timeout():
                following = await dispatch.advance(request)
            if following is None:
                if not completed:
                    raise ProtocolError('Missing continuation')
                return dispatch.complete() if dispatch.complete else event[1:]
            # Each newly selected package gets a distinct authenticated channel.
            key = _proof(key, b'next')
            async with timeout():
                await send(*following)
            seen.clear()
            completions = 0
            continue
        used_workspace = False
        if 'callId' in request:
            call_id = request['callId']
            calls += 1
            if call_id in seen or calls > MAX_TOOL_CALLS:
                raise ProtocolError('Repeated or excessive tool call')
            seen.add(call_id)
            try:
                async with timeout():
                    args = (call_id, request['toolId'], request['arguments'])
                    if dispatch.workspace_dispatch:
                        value = await dispatch.workspace_dispatch(*args, workspace_call)
                    else:
                        value = await dispatch.dispatch(*args)
                    response = {'result': value}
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
            _send,
            sock,
            key,
            (b'tool-final' if used_workspace else b'tool-reply') + index,
            reply,
            MAX_TEXT_BYTES,
        )
    raise ProtocolError('Too many tool calls')


class _Interrupted(Exception):
    pass


def _parallel_results(
    sock: socket.socket,
    key: bytes,
    boot: Boot,
    handler: Callable[..., bytes],
    data: bytes,
    package: tuple[bytes, bytes],
) -> bytes:
    peer = _proof(key, b'sibling')
    files = (
        _receive(sock, peer, b'manifest', MANIFEST_LIMIT),
        _receive(sock, peer, b'wheel', WHEEL_LIMIT),
    )
    payload = _receive(sock, peer, b'request', boot.limit('input'))

    def branch(request: bytes, sources: tuple[bytes, bytes]) -> dict:
        counters = {}

        def observe(raw: bytes) -> bytes:
            event = decode_json(raw)
            if event.keys() != {'usage'} or not valid_tool_frame(event):
                raise ProtocolError('Unexpected parallel tool request')
            counters.update(event)
            return b'{"result":null}'

        result = handler(
            boot.binding, boot.attempt, request, package=sources, tool_dispatch=observe
        )
        return {**decode_json(result), **counters}

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(branch, data, package)
        second = pool.submit(branch, payload, files)
        return json.dumps({'branches': [first.result(), second.result()]}).encode()


def serve_guest(
    sock: socket.socket,
    boot: Boot,
    handler: Callable[..., bytes],
    *,
    workspace: Path | None = None,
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
    package = None
    if boot.binding['target']['contract'] == 'repository_agent':
        package = (
            _receive(sock, key, b'manifest', MANIFEST_LIMIT),
            _receive(sock, key, b'wheel', WHEEL_LIMIT),
        )
    data = _receive(sock, key, b'request', boot.limit('input'))
    request = decode_json(data) if package is not None else None
    if isinstance(request, dict) and 'tools' in request:
        sequence = 0
        limit = MAX_TOOL_FRAMES + (2000 if 'participant' in request else 0)

        channel_lock = Lock()

        def dispatch(request: bytes, *, model: bool = False) -> bytes:
            with channel_lock:
                return exchange_frame(request, model)

        def exchange_frame(request: bytes, model: bool) -> bytes:
            nonlocal sequence
            if sequence >= limit:
                raise ProtocolError('Too many tool calls')
            index = _event_index(sequence)
            sequence += 1
            if model:
                _send(sock, key, b'event' + index, b'M' + request, MAX_WIRE_BYTES + 1)
                return _receive(sock, key, b'model-reply' + index, MAX_WIRE_BYTES)
            _send(sock, key, b'event' + index, b'C' + request, boot.limit('output') + 1)
            if participant is not None and 'checkpoint' in decode_json(request):
                # Unwind and dispose the Box before opening the next participant.
                raise _Interrupted
            reply = _receive(sock, key, b'tool-reply' + index, MAX_TEXT_BYTES)
            permit = decode_json(reply)
            if isinstance(permit, dict) and 'workspaceTool' in permit:
                from deploy.marie_sandbox.guest import workspace_tool

                if participant is not None or workspace is None:
                    raise ProtocolError('Missing private workspace')
                source = None
                if permit['input']:
                    source = (
                        permit['input'],
                        _receive(sock, key, b'input' + index, ARTIFACT_LIMIT),
                    )
                if 'resources' in permit:
                    names = permit['resources']
                    if (
                        permit['workspaceTool'] != 'execute_python'
                        or not isinstance(names, list)
                        or len(names) > RESOURCE_COUNT
                    ):
                        raise ProtocolError('Unexpected skill resources')
                    root = workspace.parent / 'resources'
                    root.mkdir(mode=0o700)
                    budget = RESOURCE_LIMIT
                    for i, name in enumerate(names):
                        if not valid_resource_path(name):
                            raise ProtocolError('Invalid resource path')
                        content = _receive(
                            sock,
                            key,
                            b'resource' + index + bytes([i]),
                            min(budget, ARTIFACT_LIMIT),
                        )
                        budget -= len(content)
                        target = root / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open('xb') as output:
                            output.write(content)
                        target.chmod(0o400)
                result = workspace_tool(
                    workspace,
                    permit['workspaceTool'],
                    decode_json(request)['arguments'],
                    source,
                )
                _send(sock, key, b'workspace' + index, result, ARTIFACT_LIMIT + 1)
                return _receive(sock, key, b'tool-final' + index, MAX_TEXT_BYTES)
            return reply

        while sequence <= limit:
            participant = request.get('participant')
            try:
                if participant and participant.get('parallel') == 'yes':
                    result = _parallel_results(sock, key, boot, handler, data, package)
                else:
                    relay = nullcontext()
                    if (
                        boot.binding.get('runtime', {}).get('profile')
                        == 'local-repository-agent'
                    ):
                        from deploy.firecracker.model_relay import model_relay

                        relay = model_relay(lambda body: dispatch(body, model=True))
                    with relay:
                        result = handler(
                            boot.binding,
                            boot.attempt,
                            data,
                            package=package,
                            tool_dispatch=dispatch,
                        )
            except _Interrupted:
                pass
            else:
                _send(
                    sock,
                    key,
                    b'event' + _event_index(sequence),
                    b'R' + result,
                    boot.limit('output') + 1,
                )
                if not participant or not participant['visit']:
                    return
                sequence += 1
            key = _proof(key, b'next')
            package = (
                _receive(sock, key, b'manifest', MANIFEST_LIMIT),
                _receive(sock, key, b'wheel', WHEEL_LIMIT),
            )
            data = _receive(sock, key, b'request', boot.limit('input'))
            request = decode_json(data)
            if not isinstance(request, dict) or 'participant' not in request:
                raise ProtocolError('Missing specialist participant')
        raise ProtocolError('Too many tool frames')
    result = (
        handler(boot.binding, boot.attempt, data, package=package)
        if package is not None
        else handler(boot.binding, boot.attempt, data)
    )
    _send(sock, key, b'result', result, boot.limit('output'))
