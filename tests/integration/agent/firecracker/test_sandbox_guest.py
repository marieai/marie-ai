from __future__ import annotations

import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from deploy.firecracker.sandbox_channel import Boot, connect_guest, serve_guest
from deploy.marie_sandbox.tool_contract import ToolChannel


@pytest.mark.parametrize(
    'fault', ['replayed-call', 'unexpected-field', 'withdrawn-tool', 'model-disabled']
)
async def test_tool_channel_stops_on_invalid_call(fault: str) -> None:
    from deploy.firecracker import sandbox_channel as channel

    boot = Boot.create(
        {
            'target': {'contract': 'repository_agent'},
            'max_input_bytes': 512,
            'max_output_bytes': 512,
        },
        str(uuid4()),
    )
    key = b'synthetic test key'
    calls = []
    event = b'C{"callId":"call-1","toolId":"test","arguments":{}}'

    async def dispatch(call_id: str, identity: str, arguments: dict) -> str:
        assert call_id == 'call-1'
        if fault == 'withdrawn-tool':
            raise PermissionError('tool withdrawn')
        calls.append((identity, arguments))
        return 'ok'

    def guest(sock: socket.socket) -> None:
        with sock:
            for role in (b'manifest', b'wheel', b'request'):
                channel._receive(sock, key, role, 512)
            if fault == 'model-disabled':
                channel._send(sock, key, b'event\0', b'M{}', 512)
            elif fault == 'unexpected-field':
                channel._send(sock, key, b'event\0', event[:-1] + b',"extra":0}', 512)
            else:
                channel._send(sock, key, b'event\0', event, 512)
                if fault == 'replayed-call':
                    assert (
                        channel._receive(sock, key, b'tool-reply\0', 512)
                        == b'{"result":"ok"}'
                    )
                    channel._send(sock, key, b'event\0', event, 512)

    with ThreadPoolExecutor() as pool:
        left, right = socket.socketpair()
        with left:
            left.settimeout(2)
            right.settimeout(2)
            peer = pool.submit(guest, right)
            with pytest.raises(
                PermissionError if fault == 'withdrawn-tool' else channel.ProtocolError
            ):
                await channel.exchange_tools(
                    left, key, boot, b'{}', (b'{}', b'wheel'), ToolChannel(dispatch, lambda _: None)
                )
            peer.result(timeout=2)
    assert calls == ([('test', {})] if fault == 'replayed-call' else [])


def test_crossed_guest_channel() -> None:
    binding = {'target': {'contract': 'application'}, 'organization_id': str(uuid4())}
    first, second = (Boot.create(binding, str(uuid4())) for _ in range(2))
    received: list[bytes] = []

    def handler(binding: dict, attempt: str, data: bytes) -> bytes:
        received.append(data)
        return b''

    def wrong_peer(sock: socket.socket) -> None:
        with sock, suppress(OSError, ValueError, EOFError):
            serve_guest(sock, first, handler)

    with ThreadPoolExecutor() as pool:
        left, right = socket.socketpair()
        thread = pool.submit(wrong_peer, right)
        with left, pytest.raises((OSError, ValueError, EOFError)):
            left.settimeout(2)
            connect_guest(left, second)
        thread.result(timeout=2)
    assert received == []


async def test_restarted_unknown_guest_charges_capacity(
    local_node, monkeypatch
) -> None:
    import hashlib

    from deploy.firecracker.jailer import JailedRunner
    from deploy.firecracker.supervisor import CleanupUnconfirmed, SupervisorError
    from marie.executor.agent.sandbox_provider import Observation

    provider, service, boots, allocation = local_node
    lost, fresh = allocation(), allocation()
    key = hashlib.sha256(lost.claim.handle.attempt_id.bytes).hexdigest()
    record = service.runner.state / 'inventory' / key
    record.mkdir()

    def uncertain(*args: object) -> None:
        raise CleanupUnconfirmed('fixture')

    with monkeypatch.context() as broken:
        broken.setattr(JailedRunner, 'reap_orphan', uncertain)
        service.reconcile()
        assert not await provider.available()
        assert await provider.inspect(lost) == Observation.UNKNOWN
        assert await provider.dispose(lost) == Observation.UNKNOWN
        with pytest.raises(SupervisorError):
            await provider.start(fresh)
        assert not boots
        broken.setattr(JailedRunner, 'reap_orphan', lambda *_: None)
        assert await provider.dispose(lost) == Observation.UNKNOWN
        assert not await provider.available()
    assert await provider.dispose(lost) == Observation.DISPOSED
    assert await provider.available()
    assert await provider.inspect(fresh) == Observation.ABSENT
    await provider.start(fresh)
    assert not await provider.available()
    assert await provider.inspect(fresh) == Observation.LIVE
    assert await provider.dispose(fresh) == Observation.DISPOSED
    with pytest.raises(SupervisorError):
        await provider.start(fresh)
    assert len(boots) == 1
    assert await provider.dispose(fresh) == Observation.DISPOSED


async def test_lost_worker_and_delayed_launch(local_node) -> None:
    import asyncio

    from deploy.firecracker.supervisor import SupervisorError
    from marie.executor.agent.sandbox_firecracker import FirecrackerProvider
    from marie.executor.agent.sandbox_provider import Observation

    provider, service, boots, allocation = local_node
    recovery = FirecrackerProvider(provider.endpoint, provider.expected_uid)
    item = allocation()
    await provider.start(item)
    provider.sessions.pop(item.claim.handle.attempt_id).close()
    async with asyncio.timeout(3):
        while await recovery.inspect(item) != Observation.DISPOSED:
            await asyncio.sleep(0.01)
    assert not any((service.runner.state / 'jails/firecracker').iterdir())
    late = allocation()
    assert await recovery.dispose(late) == Observation.DISPOSED
    with pytest.raises(SupervisorError):
        await provider.start(late)
    assert len(boots) == 1


def test_image_substitution_rejected(tmp_path) -> None:
    import hashlib
    import json

    from deploy.firecracker.profile import load_profile

    profile = {'capability': 'sandbox', 'profile': 'test'}
    for asset in ('firecracker', 'jailer', 'kernel', 'rootfs'):
        (tmp_path / asset).write_bytes(asset.encode())
        profile[asset + '_sha256'] = hashlib.sha256(asset.encode()).hexdigest()
    raw = json.dumps(profile).encode()
    (tmp_path / 'profile.json').write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    assert load_profile(tmp_path, digest) == profile
    (tmp_path / 'rootfs').write_bytes(b'substitute')
    with pytest.raises(ValueError, match='rootfs'):
        load_profile(tmp_path, digest)


def test_reflected_proof_unknown_version_and_replay() -> None:
    boot = Boot.create({'target': {'contract': 'application'}}, str(uuid4()))

    def reject(sock: socket.socket) -> None:
        with sock, pytest.raises(ValueError):
            serve_guest(sock, boot, lambda *_: pytest.fail('unauthorized'))

    with ThreadPoolExecutor() as pool:
        last = None
        for hello in [b'MSB0', b'MSB1', b'MSB1']:
            left, right = socket.socketpair()
            with left:
                left.settimeout(2)
                thread = pool.submit(reject, right)
                left.sendall(hello + b'x' * 32)
                if hello == b'MSB1':
                    proof = left.recv(64, socket.MSG_WAITALL)
                    assert len(proof) == 64 and proof != last
                    left.sendall((last or proof)[32:])
                    last = proof
                thread.result(2)


async def test_busy_leaf_keeps_pool_ticket(local_node, monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from marie.executor.agent.sandbox_contracts import AttemptDeployment
    from marie.executor.agent.sandbox_worker import AttemptWorker

    provider, service, boots, allocation = local_node
    item = allocation()
    c = item.claim.claim_input
    config = AttemptDeployment(
        database_dsn_env='TEST_DSN',
        runtime=item.binding.runtime,
        image_digest=item.binding.image_digest,
        max_input_bytes=512,
        max_output_bytes=512,
        bindings=(item.binding.target,),
    )
    monkeypatch.setenv('TEST_DSN', 'unused')
    worker = AttemptWorker(config, 'application')
    worker.provider = provider
    worker.pool.initialize_dsn = AsyncMock()
    worker.lifecycle.recover = AsyncMock()
    worker.lifecycle.store.claim_and_record = AsyncMock()
    context = MagicMock()
    context.send_initial_metadata = AsyncMock()
    context.invocation_metadata.return_value = (
        ('marie-proof', 'test'),
        ('marie-worker', str(worker.incarnation)),
    )
    handler = MagicMock()
    handler._deployment = 'agent_executor'
    handler._semaphore.validate_holder.return_value = True
    request = SimpleNamespace(
        header=SimpleNamespace(exec_endpoint='/agent/execute'),
        parameters={
            'job_id': str(c.job_id),
            'run_attempt_id': str(c.run_attempt_id),
            'payload': {
                'on': c.route,
                'op_params': {'workload': 'python', 'task': 'print(42)'},
            },
        },
    )
    try:
        await provider.start(item)
        assert await worker.handle(handler, [request], context) is request
        context.send_initial_metadata.assert_awaited_once_with(
            (('marie-admission', 'BUSY_UNCLAIMED'),)
        )
        worker.lifecycle.store.claim_and_record.assert_not_awaited()
        handler._semaphore.release.assert_not_called()
        assert len(boots) == 1
    finally:
        await provider.dispose(item)
        await worker.aclose()


async def test_cancelled_read_closes_guest(local_node, monkeypatch) -> None:
    import asyncio
    import threading

    from deploy.marie_sandbox import guest
    from marie.executor.agent.sandbox_provider import Observation

    provider, service, boots, allocation = local_node
    item = allocation()
    waiting, stop = threading.Event(), threading.Event()

    def block(*args: object) -> bytes:
        waiting.set()
        stop.wait(2)
        return b'{"text":"late"}'

    monkeypatch.setattr(guest, 'invoke_handler', block)
    await provider.start(item)
    task = asyncio.create_task(
        provider.invoke(
            item, b'{"workload":"python","task":"wait","system_message":"Run"}'
        )
    )
    assert await asyncio.to_thread(waiting.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    stop.set()
    assert await provider.dispose(item) == Observation.DISPOSED
    assert await provider.available()


async def test_uncertain_supervisor_identity(local_node) -> None:
    from deploy.firecracker.supervisor import SupervisorError
    from marie.executor.agent.sandbox_firecracker import FirecrackerProvider
    from marie.executor.agent.sandbox_provider import Observation

    provider, service, boots, allocation = local_node
    other = FirecrackerProvider(provider.endpoint, provider.expected_uid + 1)
    item = allocation()
    assert not await other.available()
    with pytest.raises(SupervisorError):
        await other.start(item)
    assert await other.inspect(item) == Observation.UNKNOWN
    assert await other.dispose(item) == Observation.UNKNOWN
    assert not boots


async def test_lease_revoked_midturn(local_node) -> None:
    import asyncio

    from marie.executor.agent.sandbox_provider import Observation

    provider, service, boots, allocation = local_node
    item = allocation()
    await provider.start(item)
    service.verify = lambda claim, recovery: 1.0 if recovery else None
    async with asyncio.timeout(3):
        while await provider.inspect(item) != Observation.DISPOSED:
            await asyncio.sleep(0.05)
    assert await provider.dispose(item) == Observation.DISPOSED


def test_transient_seal_failure_recovers_without_restart(tmp_path: Any) -> None:
    from deploy.firecracker.jailer import JailedRunner
    from deploy.firecracker.sandbox_supervisor import SandboxSupervisor
    from deploy.firecracker.supervisor import CleanupUnconfirmed

    key = uuid4().hex * 2
    runner = JailedRunner(tmp_path, tmp_path, 'test', 2000, 2000)
    supervisor = SandboxSupervisor(2000, 'test', 1, lambda *_: None, runner, 'test', {})
    calls = 0

    def reap(self: JailedRunner, name: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise CleanupUnconfirmed('synthetic transient I/O failure')
        (self.state / 'inventory' / name / 'reaped').touch()

    with patch.object(JailedRunner, '_reap', reap):
        try:
            supervisor._status(key, True)
        except CleanupUnconfirmed:
            pass
        assert runner.recorded(key)
        assert supervisor._status(key, True) == 'disposed'
        assert runner.cleaned(key)


async def test_relay_uses_the_admitted_model_after_a_member_change() -> None:
    from deploy.firecracker import sandbox_channel as channel

    boot = Boot.create(
        {
            'target': {'contract': 'repository_agent'},
            'max_input_bytes': 512,
            'max_output_bytes': 512,
        },
        str(uuid4()),
    )
    key = boot.key
    selected = []

    async def complete(model: str, body: bytes) -> bytes:
        selected.append(model)
        return b'{}'

    async def advance(event: dict) -> tuple[bytes, tuple[bytes, bytes]] | None:
        if len(selected) == 1:
            return b'{}', (b'{"modelId":"second"}', b'wheel')
        return None

    async def dispatch(*args: object) -> str:
        raise AssertionError('Unexpected tool call')

    def guest(sock: socket.socket) -> None:
        with sock:
            for index, secret in enumerate((key, channel._proof(key, b'next'))):
                for role in (b'manifest', b'wheel', b'request'):
                    channel._receive(sock, secret, role, 512)
                tag = bytes([index * 2])
                channel._send(sock, secret, b'event' + tag, b'M{"model":"other"}', 512)
                channel._receive(sock, secret, b'model-reply' + tag, 512)
                channel._send(
                    sock, secret, b'event' + bytes([index * 2 + 1]), b'R{}', 512
                )

    with ThreadPoolExecutor() as pool:
        left, right = socket.socketpair()
        with left:
            left.settimeout(2)
            right.settimeout(2)
            peer = pool.submit(guest, right)
            result = await channel.exchange_tools(
                left,
                key,
                boot,
                b'{}',
                (b'{"modelId":"parent"}', b'wheel'),
                ToolChannel(
                    dispatch,
                    lambda _: None,
                    advance,
                    (b'{"modelId":"first"}', b'wheel'),
                ),
                complete=complete,
            )
            peer.result(timeout=2)
    assert result == b'{}'
    assert selected == ['first', 'second']


async def test_worker_waits_only_for_terminal_cleanup_before_admission() -> None:
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from marie.executor.agent.sandbox_worker import AttemptWorker

    worker = object.__new__(AttemptWorker)
    worker.permit = asyncio.Lock()
    worker._finishing = False
    worker._claim = AsyncMock(side_effect=PermissionError)
    context = MagicMock()
    context.invocation_metadata.return_value = [('marie-proof', 'test')]
    context.send_initial_metadata = AsyncMock()
    request = SimpleNamespace(
        header=SimpleNamespace(exec_endpoint='/agent/execute'), parameters={}
    )
    async with worker.permit:
        await worker.handle(None, [request], context)
        context.send_initial_metadata.assert_awaited_once_with(
            (('marie-admission', 'BUSY_UNCLAIMED'),)
        )
        worker._finishing = True
        next_job = asyncio.create_task(worker.handle(None, [request], context))
        await asyncio.sleep(0)
        assert not next_job.done()
        worker._claim.assert_not_awaited()
    await next_job
    worker._claim.assert_awaited_once()
    context.send_initial_metadata.assert_awaited_with((('marie-admission', 'REFUSED'),))
    assert not worker.permit.locked()
