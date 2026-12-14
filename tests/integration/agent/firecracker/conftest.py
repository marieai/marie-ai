"""Exercise real control sockets, FD passing, inventory and framing without KVM."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from deploy.firecracker.jailer import JailedRunner
from deploy.firecracker.sandbox_channel import Boot, serve_guest
from deploy.firecracker.sandbox_supervisor import SandboxSupervisor
from deploy.marie_sandbox import guest
from marie.executor.agent.sandbox_contracts import Binding, Claim, ClaimInput
from marie.executor.agent.sandbox_firecracker import FirecrackerProvider
from marie.executor.agent.sandbox_provider import Allocation
from tests.integration.scheduler.test_sandbox_allocations import db as db


def allocation(name: str = 'python') -> Allocation:
    profile = guest.PROFILES / name / 'box.toml'
    b = Binding(
        organization_id=uuid4(),
        route='agent_executor://agent/execute',
        runtime={
            'provider': 'self_hosted',
            'profile': 'fixture',
            'profile_digest': 'a' * 64,
        },
        image_digest='b' * 64,
        timeout_seconds=10,
        max_input_bytes=512,
        max_output_bytes=512,
        target={
            'contract': 'application',
            'workload': name,
            'profile_digest': hashlib.sha256(profile.read_bytes()).hexdigest(),
            'policy': 'box',
        },
    )
    c = ClaimInput(
        job_id=uuid4(),
        run_attempt_id=uuid4(),
        run_owner='owner',
        organization_id=b.organization_id,
        route=b.route,
        dispatch_epoch=1,
        worker_incarnation=uuid4(),
        host_id='node',
        input_digest='f' * 64,
    )
    metadata = {}

    async def remember(data: dict) -> None:
        metadata.update(data)

    return Allocation(
        Claim.bind(c, b),
        b,
        datetime.now(timezone.utc) + timedelta(seconds=10),
        metadata,
        remember,
    )


@pytest.fixture
def local_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator:
    runner = JailedRunner(tmp_path, tmp_path, 'fixture-' + uuid4().hex, 2000, 2000)
    for asset in ('rootfs', 'kernel'):
        (tmp_path / asset).write_bytes(b'fixture')
    service = SandboxSupervisor(
        os.getuid(),
        'a' * 64,
        1,
        lambda *_: time.monotonic() + 10,
        runner,
        'node',
        {'profile': 'fixture', 'rootfs_sha256': 'b' * 64},
    )
    boots = []
    profiles = Path(__file__).resolve().parents[4] / 'deploy/marie_sandbox/profiles'
    monkeypatch.setattr(guest, 'PROFILES', profiles)
    monkeypatch.setattr(guest, 'BINARY', Path('/usr/bin/cat'))
    with ThreadPoolExecutor() as threads:

        @contextmanager
        def boot_vm(
            command: list, root: Path, timeout: float, **kwargs: object
        ) -> Iterator[socket.socket]:
            config = json.loads((root / 'config.json').read_bytes())
            assert all(d['is_read_only'] for d in config['drives'])
            assert 'network-interfaces' not in config
            boot = Boot.read((root / 'input').read_bytes())
            boots.append(boot)
            guest.check_handler(boot.binding)
            left, right = socket.socketpair()

            def run() -> None:
                with right, suppress(EOFError, OSError, ValueError, RuntimeError):
                    serve_guest(right, boot, guest.invoke_handler)

            task = threads.submit(run)
            with left:
                try:
                    yield left
                finally:
                    with suppress(OSError):
                        left.shutdown(socket.SHUT_RDWR)
                    task.result(2)

        monkeypatch.setattr('deploy.firecracker.jailer.running_vm', boot_vm)
        endpoint = tmp_path / 'ctrl'
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(endpoint))
            listener.listen()
            listener.settimeout(0.05)
            stop = threading.Event()

            def dispatch(conn: socket.socket) -> None:
                with conn:
                    service.handle(conn)

            def accept() -> None:
                while not stop.is_set():
                    with suppress(TimeoutError):
                        conn, _ = listener.accept()
                        threads.submit(dispatch, conn)

            acceptor = threads.submit(accept)
            provider = FirecrackerProvider(endpoint, os.getuid())
            try:
                yield provider, service, boots, allocation
            finally:
                for session in provider.sessions.values():
                    session.close()
                stop.set()
                acceptor.result(2)
