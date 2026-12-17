"""Worker adapter for a node-owned, authenticated Firecracker allocation."""

from __future__ import annotations

import asyncio
import json
import os
import socket
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import monotonic
from uuid import UUID

from deploy.firecracker.sandbox_channel import (
    Boot,
    connect_guest,
    exchange,
    exchange_tools,
)
from deploy.firecracker.supervisor import (
    REAP_TIMEOUT_SECONDS,
    SupervisorError,
    _peer_uid,
    _receive,
    _send,
)
from deploy.marie_sandbox.agent_package import package_root, read_package
from deploy.marie_sandbox.protocol import invocation
from marie.executor.agent.repository_progress import current_run, elapsed_ms
from marie.executor.agent.sandbox_contracts import Claim
from marie.executor.agent.sandbox_provider import Allocation, Observation, ToolDispatch


def _remaining(allocation: Allocation) -> float:
    remaining = (allocation.deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise TimeoutError('guest deadline expired')
    return remaining


def _request(
    control: socket.socket, endpoint: Path, uid: int, timeout: float, packet: dict
) -> tuple[dict, list[int]]:
    control.settimeout(timeout)
    control.connect(str(endpoint))
    if _peer_uid(control) != uid:
        raise SupervisorError('unexpected supervisor identity')
    _send(control, packet)
    return _receive(control)


@dataclass
class _Session:
    claim: Claim
    control: socket.socket = field(
        default_factory=lambda: socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    )
    guest: socket.socket | None = None
    boot: Boot | None = field(default=None, repr=False)
    key: bytes | None = field(default=None, repr=False)
    package: tuple[bytes, bytes] | None = field(default=None, repr=False)
    invoked: bool = False

    def open(self, allocation: Allocation, endpoint: Path, uid: int) -> None:
        binding = allocation.binding.model_dump(mode='json')
        if binding['target']['contract'] == 'repository_agent':
            self.package = read_package(
                package_root(),
                binding['organization_id'],
                binding['target']['agent_id'],
                binding['target']['manifest_digest'],
            )
        reply, fds = _request(
            self.control,
            endpoint,
            uid,
            _remaining(allocation),
            {
                'op': 'start',
                'claim': self.claim.model_dump(mode='json'),
                'binding': binding,
            },
        )
        if len(fds) != 1 or reply.get('op') != 'acquired':
            for fd in fds:
                os.close(fd)
            raise SupervisorError('guest acquisition refused')
        self.guest = socket.socket(fileno=fds[0])
        if self.control.fileno() == -1:
            self.guest.close()
            raise SupervisorError('guest acquisition cancelled')
        self.guest.settimeout(_remaining(allocation))
        self.boot = Boot(
            binding, str(self.claim.handle.attempt_id), bytes.fromhex(reply['key'])
        )
        self.key = connect_guest(self.guest, self.boot)

    def close(self) -> None:
        for sock in (self.control, self.guest):
            if sock:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()


class FirecrackerProvider:
    """Acquire only on the node owning the stored attempt handle."""

    def __init__(
        self,
        endpoint: Path = Path('/run/marie/sandbox.sock'),
        expected_uid: int = 0,
        *,
        complete: Callable[[str, bytes], Awaitable[bytes]] | None = None,
    ) -> None:
        self.complete = complete
        self.endpoint = endpoint
        self.expected_uid = expected_uid
        self.sessions: dict[UUID, _Session] = {}

    def _query(self, op: str, allocation: Allocation | None = None) -> dict:
        packet = {'op': op}
        if allocation:
            packet['claim'] = allocation.claim.model_dump(mode='json')
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as control:
            try:
                reply, fds = _request(
                    control,
                    self.endpoint,
                    self.expected_uid,
                    REAP_TIMEOUT_SECONDS + 2 if op == 'dispose' else 2,
                    packet,
                )
            except (SupervisorError, OSError):
                return {}
            for fd in fds:
                os.close(fd)
            return {} if fds else reply

    async def available(self) -> bool:
        return (await asyncio.to_thread(self._query, 'available')).get(
            'available'
        ) is True

    async def start(self, allocation: Allocation) -> None:
        claim = allocation.claim
        ident = claim.handle.attempt_id
        if (
            claim.handle.provider != 'self_hosted'
            or Claim.bind(claim.claim_input, allocation.binding) != claim
            or ident in self.sessions
        ):
            raise SupervisorError('invalid or spent allocation')
        self.sessions[ident] = session = _Session(claim)
        ready = False
        try:
            run = current_run.get()
            if run:
                run.stage = 'sandbox'
                run.logger.info('[agent] Starting Firecracker sandbox')
                started = monotonic()
            async with asyncio.timeout(_remaining(allocation)):
                await asyncio.to_thread(
                    session.open, allocation, self.endpoint, self.expected_uid
                )
                await allocation.remember({'settled': True})
                ready = True
                if run:
                    run.logger.info(
                        '[agent] Firecracker ready duration_ms=%d', elapsed_ms(started)
                    )
                    run.stage = 'execution'
        finally:
            if not ready:
                session.close()
                if self.sessions.get(ident) is session:
                    self.sessions.pop(ident)

    async def invoke(
        self,
        allocation: Allocation,
        payload: bytes,
        *,
        tool_dispatch: ToolDispatch | None = None,
    ) -> bytes:
        session = self.sessions.get(allocation.claim.handle.attempt_id)
        if (
            not session
            or session.claim != allocation.claim
            or session.claim.binding_digest != allocation.binding.digest
            or session.invoked
            or not session.guest
            or not session.boot
            or not session.key
        ):
            raise SupervisorError('guest not ready or already invoked')
        session.invoked = True
        binding = allocation.binding
        if binding.target.contract in ('application', 'repository_agent'):
            request = invocation(
                payload,
                max_input_bytes=binding.max_input_bytes,
                workload=binding.target.workload,
                configured_output=binding.target.output_format,
            )
        try:
            async with asyncio.timeout(_remaining(allocation)):
                if binding.target.contract == 'repository_agent':
                    if 'tools' in request:
                        if tool_dispatch is None or session.package is None:
                            raise ValueError('Missing repository tool dispatcher')
                        complete = None
                        if self.complete:
                            selected = json.loads(session.package[0])['modelId']
                            complete = partial(self.complete, selected)
                            if run := current_run.get():
                                complete = partial(run.relay, complete)
                        raw = await exchange_tools(
                            session.guest,
                            session.key,
                            session.boot,
                            payload,
                            session.package,
                            tool_dispatch,
                            complete=complete,
                        )
                    else:
                        raw = await asyncio.to_thread(
                            exchange,
                            session.guest,
                            session.key,
                            session.boot,
                            payload,
                            session.package,
                        )
                    result = json.loads(raw)
                    if (
                        not isinstance(result, dict)
                        or set(result) != {'text', 'manifest_digest'}
                        or result['manifest_digest'] != binding.target.manifest_digest
                    ):
                        raise ValueError('Guest did not confirm the admitted package')
                    return json.dumps(
                        {'text': result['text']}, ensure_ascii=False
                    ).encode()
                return await asyncio.to_thread(
                    exchange, session.guest, session.key, session.boot, payload
                )
        finally:
            # Closing the control socket also fences a blocked sender after cancellation.
            session.close()

    async def inspect(self, allocation: Allocation) -> Observation:
        reply = await asyncio.to_thread(self._query, 'inspect', allocation)
        return Observation(reply.get('status', 'unknown'))

    async def dispose(self, allocation: Allocation) -> Observation:
        ident = allocation.claim.handle.attempt_id
        session = self.sessions.get(ident)
        if session and session.claim == allocation.claim:
            self.sessions.pop(ident)
            session.close()
        reply = await asyncio.to_thread(self._query, 'dispose', allocation)
        if reply.get('status') == 'disposed':
            if not allocation.provider_data.get('settled'):
                await allocation.remember({'settled': True})
            return Observation.DISPOSED
        return Observation.UNKNOWN
