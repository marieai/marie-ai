"""Check scheduled HTTP entry points without starting cloud sessions."""

from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest

from deploy.marie_sandbox import service


async def test_mixed_handler_rejects_confused_request(
    monkeypatch, tmp_path: Path
) -> None:
    daemon, app = Mock(), AsyncMock()
    monkeypatch.setattr(service, 'run_workload', app)
    server = service.create_app(
        Path('/bin/true'), tmp_path, scheduled=True, plugin=daemon
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server), base_url='http://test'
    ) as client:
        response = await client.post(
            '/invocations',
            json={
                'workload': 'python',
                'system_message': 'run',
                'task': 'x',
                'grant': {},
                'signature': 'x',
            },
        )
    assert response.status_code == 400
    assert (daemon.call_count, app.call_count) == (0, 0)


async def test_scheduled_endpoint_never_reuses_session(
    monkeypatch, tmp_path: Path
) -> None:
    (tmp_path / 'python').mkdir()
    (tmp_path / 'python/box.toml').touch()
    release = asyncio.Event()
    started = asyncio.Event()

    async def workload(*_):
        started.set()
        await release.wait()
        return '42'

    monkeypatch.setattr(service, 'run_workload', workload)
    server = service.create_app(Path('/bin/true'), tmp_path, scheduled=True)
    body = {'workload': 'python', 'system_message': 'run', 'task': 'print(42)'}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server), base_url='http://test'
    ) as client:
        first = asyncio.create_task(client.post('/invocations', json=body))
        await asyncio.wait_for(started.wait(), 2)
        assert (await client.get('/ping')).json() == {'status': 'HealthyBusy'}
        assert (await client.post('/invocations', json=body)).status_code == 429
        release.set()
        assert (await first).json() == {'text': '42'}
        assert (await client.post('/invocations', json=body)).status_code == 429
        assert (await client.get('/ping')).status_code == 200


@pytest.mark.parametrize('stop', [None, 'timeout', 'disconnect'])
async def test_scoped_storage_and_signed_invocation(
    monkeypatch, tmp_path: Path, stop: str | None
) -> None:
    import base64
    import hashlib
    import io
    import json
    import time
    from datetime import UTC, datetime, timedelta

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from deploy.marie_sandbox import aws_action
    from marie.executor.agent.sandbox_agentcore import _fetch, _stage
    from marie.executor.agent.sandbox_artifacts import build_plugin_request
    from marie.executor.agent.sandbox_contracts import (
        Claim,
        ClaimInput,
        load_deployment,
        resolve_binding,
    )
    from marie.executor.agent.sandbox_provider import Allocation

    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv(
        'MARIE_SANDBOX_PLUGIN_VERIFY_KEY',
        base64.b64encode(key.public_key().public_bytes_raw()).decode(),
    )
    monkeypatch.setenv(
        'MARIE_SANDBOX_PLUGIN_SIGNING_KEY',
        base64.b64encode(key.private_bytes_raw()).decode(),
    )
    example = Path('tests/fixtures/sandbox')
    deployment = load_deployment((example / 'plugins.yml').read_text())
    runtime = load_deployment((example / 'application.yml').read_text()).runtime
    deployment = deployment.model_copy(update={'runtime': runtime})
    route = 'extract_t://document/extract'
    binding = resolve_binding(
        deployment, route, 'marie/document-extraction:extract', organization_id=uuid4()
    )
    monkeypatch.setenv('MARIE_SANDBOX_RELEASE_DIGEST', binding.image_digest)
    claim = Claim.bind(
        ClaimInput(
            job_id=uuid4(),
            run_attempt_id=uuid4(),
            run_owner='worker',
            organization_id=binding.organization_id,
            route=route,
            dispatch_epoch=1,
            worker_incarnation=uuid4(),
            host_id='leaf',
            input_digest='a' * 64,
        ),
        binding,
    )
    item = Allocation(
        claim, binding, datetime.now(UTC) + timedelta(seconds=50), {}, AsyncMock()
    )
    request = build_plugin_request(
        claim, binding, b'synthetic', file_type='md', expires_at=time.time() + 45
    )
    grant = json.loads(request)['grant']
    s3 = Mock()
    s3.put_object.return_value = {'VersionId': 'vin'}
    s3.generate_presigned_url.side_effect = [
        'https://fixture.invalid/in',
        'https://fixture.invalid/out',
    ]
    envelope, version = _stage(item, request, s3, 'bucket')
    assert version == 'vin'
    source, dest = s3.generate_presigned_url.call_args_list
    assert source.kwargs['Params']['VersionId'] == 'vin'
    assert dest.kwargs['Params'] == {
        'Bucket': 'bucket',
        'Key': 'output/' + grant['outputId'],
        'IfNoneMatch': '*',
    }
    transfer = Mock(side_effect=[(b'synthetic', 'vin'), (b'', 'vout')])
    monkeypatch.setattr(aws_action, '_transfer', transfer)
    forged = json.loads(envelope)
    forged['action_v1']['download'] = 'https://fixture.invalid/other'
    with pytest.raises(ValueError):
        aws_action.invoke_action(grant['attemptId'], json.dumps(forged).encode())
    with pytest.raises(ValueError):
        aws_action.invoke_action(str(uuid4()), envelope)
    transfer.assert_not_called()
    data = b'example'
    digest = hashlib.sha256(data).hexdigest()
    receipt = {
        k: grant[k]
        for k in (
            'organizationId',
            'requestId',
            'attemptId',
            'inputGeneration',
            'outputId',
            'bindingDigest',
            'action',
        )
    }
    receipt.update(
        version='plugin_receipt_v1',
        outputGeneration=digest,
        digest=digest,
        length=len(data),
        status='success',
        result=dict(
            schema_version='1.0',
            outcome='success',
            result_kind='semantic_document',
            provenance=dict(
                provider='test', provider_version='1', canonical_format='md'
            ),
            artifact=dict(
                path='document',
                media_type='text/markdown',
                sha256=digest,
                size_bytes=len(data),
            ),
        ),
        capabilities=dict(
            schema_version='1.0',
            plugin_version='1',
            ready=True,
            formats=[
                dict(
                    canonical_format='md',
                    aliases=[],
                    extensions=[],
                    mime_types=[],
                    intents=['semantic'],
                    result_kinds=['semantic_document'],
                    providers=['test'],
                )
            ],
        ),
    )
    daemon = Mock(
        return_value=json.dumps(
            dict(receipt=receipt, data=base64.b64encode(data).decode())
        ).encode()
    )
    monkeypatch.setattr(aws_action, 'invoke_plugin', daemon)
    started, release = Event(), Event()

    def slow_plugin(*args: object) -> bytes:
        started.set()
        release.wait(4)
        return daemon.return_value

    if stop:
        daemon.side_effect = slow_plugin
    if stop == 'disconnect':

        async def disconnected(_: object) -> bool:
            return started.is_set()

        monkeypatch.setattr(service.Request, 'is_disconnected', disconnected)
    server = service.create_app(
        Path('/bin/true'),
        tmp_path,
        scheduled=True,
        plugin=aws_action.invoke_action,
        timeout=0.3 if stop == 'timeout' else 3,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server), base_url='http://test'
    ) as client:
        try:
            response = await client.post(
                '/invocations',
                content=envelope,
                headers={
                    'X-Amzn-Bedrock-AgentCore-Runtime-Session-Id': grant['attemptId']
                },
            )
            if stop:
                assert started.is_set()
                assert response.status_code == (504 if stop == 'timeout' else 499)
                assert (await client.get('/ping')).json()['status'] == 'HealthyBusy'
                assert (
                    await client.post('/invocations', content=envelope)
                ).status_code == 429
        finally:
            release.set()
        if stop:
            async with asyncio.timeout(2):
                while (await client.get('/ping')).json()['status'] != 'Healthy':
                    await asyncio.sleep(0.01)
            transfer.assert_called_once()
            return
    assert response.json() == dict(receipt=receipt, outputVersion='vout')
    assert transfer.call_count == 2 and daemon.call_count == 1
    s3.get_object.return_value = {'Body': io.BytesIO(data), 'VersionId': 'vout'}
    _, version = _fetch(item, request, response.content, s3, 'bucket')
    assert version == 'vout'
    s3.get_object.assert_called_once_with(
        Bucket='bucket', Key='output/' + grant['outputId'], VersionId='vout'
    )
    s3.get_object.return_value = {'Body': io.BytesIO(b'forged'), 'VersionId': 'vout'}
    with pytest.raises(ValueError):
        _fetch(item, request, response.content, s3, 'bucket')
