from __future__ import annotations

import asyncio
import socket
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from marie.executor.agent.firecracker import FirecrackerExecution


@pytest.mark.parametrize('phase', ['acquiring', 'reaping'])
async def test_repeated_cancellation_waits_for_positive_lease_cleanup(
    monkeypatch, phase
):
    acquiring = threading.Event()
    acquired = threading.Event()
    reaping = threading.Event()
    reaped = threading.Event()
    allow_acquire = threading.Event()
    allow_reap = threading.Event()
    host, guest = socket.socketpair()

    class Lease:
        def __enter__(self):
            acquiring.set()
            assert allow_acquire.wait(5)
            acquired.set()
            return host

        def __exit__(self, *args):
            reaping.set()
            assert allow_reap.wait(5)
            host.close()
            reaped.set()

    monkeypatch.setattr(
        'deploy.firecracker.supervisor.SupervisorClient',
        lambda *args, **kwargs: SimpleNamespace(open=lambda seconds: Lease()),
    )
    execution = object.__new__(FirecrackerExecution)
    execution.config = SimpleNamespace(
        supervisor_socket='/unused',
        profile_digest='a' * 64,
        timeout_seconds=4,
    )
    execution.turn = AsyncMock(return_value='done')
    task = asyncio.create_task(
        execution.execute(
            'task',
            'system',
            {
                'job_id': str(uuid4()),
                'run_attempt_id': str(uuid4()),
                'run_owner': 'owner',
            },
            submitted_task='task',
        )
    )
    try:
        assert await asyncio.to_thread(acquiring.wait, 2)
        if phase == 'reaping':
            allow_acquire.set()
            assert await asyncio.to_thread(reaping.wait, 2)
        for _ in range(4):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done(), 'Execution returned before its lease was reaped'
        allow_acquire.set()
        assert await asyncio.to_thread(reaping.wait, 2)
        assert acquired.is_set() and not reaped.is_set()
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done(), 'Further cancellation interrupted cleanup'
        allow_reap.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert reaped.is_set() and host.fileno() == -1
    finally:
        allow_acquire.set()
        allow_reap.set()
        await asyncio.gather(task, return_exceptions=True)
        host.close()
        guest.close()
