"""Offline checks for durable AWS launch and disposal."""

from __future__ import annotations

import asyncio
import io
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError

from marie.executor.agent.sandbox_contracts import (
    Claim,
    ClaimInput,
    load_deployment,
    resolve_binding,
)

PAYLOAD = b'{"workload":"python","task":"print(42)","system_message":"run"}'
BODY = b'{"text":"42"}'


def setup_attempt():
    from marie.executor.agent.sandbox_agentcore import AgentCoreProvider
    from marie.executor.agent.sandbox_provider import Allocation

    deployment = load_deployment(
        Path('tests/fixtures/sandbox/application.yml').read_text()
    )
    route = 'agent_executor://agent/execute'
    org = uuid4()
    binding = resolve_binding(deployment, route, 'python', organization_id=org)
    claim = Claim.bind(
        ClaimInput(
            job_id=uuid4(),
            run_attempt_id=uuid4(),
            run_owner='owner',
            organization_id=org,
            route=route,
            dispatch_epoch=1,
            host_id='worker',
            worker_incarnation=uuid4(),
            input_digest='0' * 64,
        ),
        binding,
    )
    data = {}

    async def remember(fields: dict) -> None:
        data.update(fields)

    allocation = Allocation(
        claim=claim,
        binding=binding,
        deadline=datetime.now(UTC) + timedelta(seconds=60),
        provider_data=data,
        remember=remember,
    )
    client = Mock()
    client.stop_runtime_session.side_effect = lambda **kw: {
        'runtimeSessionId': kw['runtimeSessionId'],
        'statusCode': 200,
    }
    return AgentCoreProvider(deployment, client=client), allocation, client


async def test_stop_before_late_invoke() -> None:
    provider, item, client = setup_attempt()
    entered, release, settled = threading.Event(), threading.Event(), threading.Event()
    stops = []
    stream = io.BytesIO(BODY)

    def invoke(**kw):
        assert item.provider_data['invoke_started']
        entered.set()
        assert release.wait(3)
        settled.set()
        return {'statusCode': 200, 'response': stream}

    def stop(**kw):
        stops.append(settled.is_set())
        release.set()
        if not stops[-1]:
            raise ClientError(
                {'Error': {'Code': 'ResourceNotFoundException'}}, 'StopRuntimeSession'
            )
        return {'statusCode': 200, 'runtimeSessionId': kw['runtimeSessionId']}

    client.invoke_agent_runtime.side_effect = invoke
    client.stop_runtime_session.side_effect = stop
    await provider.start(item)
    task = asyncio.create_task(provider.invoke(item, PAYLOAD))
    assert await asyncio.to_thread(entered.wait, 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with asyncio.timeout(3):
        while len(stops) < 2:
            await asyncio.sleep(0.01)
    assert stops == [False, True]
    assert client.invoke_agent_runtime.call_count == 1
    assert stream.closed and item.provider_data['settled']


async def test_four_sessions_and_retry() -> None:
    provider, item, client = setup_attempt()
    items = [item] + [setup_attempt()[1] for _ in range(4)]
    client.invoke_agent_runtime.side_effect = lambda **kw: {
        'statusCode': 200,
        'response': io.BytesIO(BODY),
    }

    async def run(item):
        await provider.start(item)
        result = await provider.invoke(item, PAYLOAD)
        with pytest.raises(ValueError):
            await provider.invoke(item, PAYLOAD)
        assert (await provider.dispose(item)).value == 'disposed'
        return result

    assert await asyncio.gather(*(run(i) for i in items[:4])) == [BODY] * 4
    assert await run(items[4]) == BODY
    calls = client.invoke_agent_runtime.call_args_list
    assert len({call.kwargs['runtimeSessionId'] for call in calls}) == 5
    assert len({call.kwargs['agentRuntimeArn'] for call in calls}) == 1
    assert all(call.kwargs['payload'] == PAYLOAD for call in calls)


async def test_missing_session_does_not_settle_launch() -> None:
    provider, item, client = setup_attempt()
    client.stop_runtime_session.side_effect = ClientError(
        {'Error': {'Code': 'ResourceNotFoundException'}}, 'StopRuntimeSession'
    )
    await provider.start(item)
    await item.remember({'invoke_started': True})
    assert (await provider.dispose(item)).value == 'unknown'
    from dataclasses import replace

    expired = replace(item, deadline=datetime.now(UTC) - timedelta(hours=9))
    expired.provider_data['invoke_deadline'] = expired.deadline.isoformat()
    assert (await provider.dispose(expired)).value == 'disposed'
    client.invoke_agent_runtime.assert_not_called()


async def test_throttling_does_not_replay_result() -> None:
    provider, item, client = setup_attempt()
    client.invoke_agent_runtime.return_value = {
        'statusCode': 200,
        'response': io.BytesIO(BODY),
    }
    client.stop_runtime_session.side_effect = ClientError(
        {'Error': {'Code': 'ThrottlingException'}}, 'StopRuntimeSession'
    )
    await provider.start(item)
    result = await provider.invoke(item, PAYLOAD)
    assert (await provider.dispose(item)).value == 'unknown'
    assert result == BODY and client.stop_runtime_session.call_count == 3
    client.invoke_agent_runtime.assert_called_once()


async def test_stale_or_unapproved_target() -> None:
    from dataclasses import replace

    provider, item, client = setup_attempt()
    with pytest.raises(ValueError):
        await provider.start(
            replace(item, deadline=datetime.now(UTC) - timedelta(seconds=1))
        )
    await provider.start(item)
    item.provider_data['aws_qualifier'] = 'OTHER'
    with pytest.raises(ValueError):
        await provider.invoke(item, PAYLOAD)
    client.invoke_agent_runtime.assert_not_called()


async def test_stop_capacity_independent_of_saturated_invoke_pool(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from marie.executor.agent import sandbox_agentcore

    provider, first, client = setup_attempt()
    items = [first, setup_attempt()[1]]
    starts = {str(item.claim.handle.attempt_id): threading.Event() for item in items}
    stops = {session: threading.Event() for session in starts}

    def invoke(**kw):
        session = kw['runtimeSessionId']
        starts[session].set()
        assert stops[session].wait(4)
        return {'statusCode': 200, 'response': io.BytesIO(BODY)}

    def stop(**kw):
        session = kw['runtimeSessionId']
        stops[session].set()
        return {'runtimeSessionId': session, 'statusCode': 200}

    client.invoke_agent_runtime.side_effect = invoke
    client.stop_runtime_session.side_effect = stop
    with ThreadPoolExecutor(max_workers=2) as pool:
        monkeypatch.setattr(sandbox_agentcore, '_INVOKES', pool)
        for item in items:
            await provider.start(item)
        tasks = [asyncio.create_task(provider.invoke(item, PAYLOAD)) for item in items]
        assert all(
            await asyncio.gather(
                *(asyncio.to_thread(start.wait, 2) for start in starts.values())
            )
        )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        async with asyncio.timeout(3):
            while provider._pending:
                await asyncio.sleep(0.01)
    assert all(stop.is_set() for stop in stops.values())
    assert (
        client.invoke_agent_runtime.call_count == 2
        and client.stop_runtime_session.call_count == 4
    )
