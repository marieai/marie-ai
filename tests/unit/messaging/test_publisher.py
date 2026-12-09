from dataclasses import fields
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from marie.messaging.publisher import JobEventScope, publish_job_event


@pytest.mark.asyncio
async def test_job_event_uses_explicit_owner_stable_identity_and_bounded_data(
    monkeypatch,
):
    conn, job = object(), str(uuid4())
    owner = JobEventScope(uuid4())
    notify = AsyncMock()
    monkeypatch.setattr('marie.messaging.publisher.publish_organization', notify)
    await publish_job_event(conn, owner, job, 'extract', 'started', 4)
    await publish_job_event(conn, owner, job, 'extract', 'started', 4)
    assert notify.await_args_list[0] == notify.await_args_list[1]
    notify.assert_awaited_with(
        conn,
        organization_id=owner.organization_id,
        source=f'urn:marie:job:{owner.organization_id}',
        id=f'{job}/started',
        type='extract.started',
        subject=job,
        correlationid=job,
        data={'job_id': job, 'status': 'started'},
        extensions={'mariedepth': 4},
    )


def test_job_event_scope_is_an_organization_and_refuses_narrower_bindings():
    org = uuid4()
    assert JobEventScope.from_binding(
        {'organization_id': str(org), 'tenant_id': None, 'workspace_id': None}
    ) == JobEventScope(org)
    assert [field.name for field in fields(JobEventScope)] == ['organization_id']
    for binding in (
        {'organization_id': org, 'tenant_id': uuid4()},
        {'organization_id': org, 'workspace_id': uuid4()},
        {'organization_id': UUID(int=0)},
    ):
        with pytest.raises(ValueError):
            JobEventScope.from_binding(binding)
    with pytest.raises(KeyError):
        JobEventScope.from_binding({'tenant_id': None})


@pytest.mark.asyncio
@pytest.mark.parametrize('failed', [False, True])
async def test_direct_document_request_reports_execution_in_credential_scope(
    monkeypatch, failed
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from marie.api.docs import AssetKeyDoc
    from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
    from marie_server import rest_extension as rest

    token = KeyGenerator.generate_key('mau_')
    org = uuid4()
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(dict(name='direct', api_key=token, organization_id=org))
    handler = AsyncMock(return_value={'success': True})
    if failed:
        handler.side_effect = ValueError('processing failed')
    payload = {'sync': True, 'tenant_id': str(uuid4()), 'extra': 'private input'}
    pool = MagicMock()
    conn = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = conn
    request = SimpleNamespace(
        json=AsyncMock(return_value=payload),
        app=SimpleNamespace(state=SimpleNamespace(job_event_pool=pool)),
    )
    monkeypatch.setattr(
        rest,
        'parse_payload_to_docs',
        AsyncMock(return_value=({}, AssetKeyDoc(asset_key='test'))),
    )
    publish = AsyncMock()
    monkeypatch.setattr('marie.messaging.publisher.publish_organization', publish)
    result = await rest.handle_request(
        token, 'extract', request, object(), handler, '/extract'
    )
    phases = ['scheduled', 'started', 'failed' if failed else 'completed']
    assert [call.kwargs['type'] for call in publish.await_args_list] == [
        f'extract.{phase}' for phase in phases
    ]
    assert handler.await_count == 1
    assert result.get('status') == 'error' if failed else result == {'success': True}
    for call in publish.await_args_list:
        assert call.kwargs['organization_id'] == org
        assert not {'tenant_id', 'workspace_id'} & set(call.kwargs)
        assert call.kwargs['source'] == f'urn:marie:job:{org}'
        assert set(call.kwargs['data']) == {'job_id', 'status'}
        assert token not in str(call.kwargs) and 'private input' not in str(call.kwargs)


@pytest.mark.asyncio
async def test_direct_rest_extension_uses_scheduler_database_for_its_lifetime(
    monkeypatch,
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from fastapi import FastAPI

    from marie_server import rest_extension as rest

    order = []

    @asynccontextmanager
    async def existing(app):
        order.append('open')
        yield {'existing': True}
        order.append('close')

    app = FastAPI(lifespan=existing)
    pool = MagicMock(initialize=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(rest, 'AsyncPostgresConnectionPool', lambda: pool)
    monkeypatch.setattr(rest, 'Client', MagicMock())
    monkeypatch.setattr(
        rest, 'run_background_task', lambda coroutine: coroutine.close()
    )
    config = {'database': 'scheduler'}
    flow = SimpleNamespace(_gateway_kwargs={'job_scheduler_kwargs': config})
    rest.extend_rest_interface(flow, 2, app)
    async with app.router.lifespan_context(app) as state:
        assert state == {'existing': True}
        assert app.state.job_event_pool is pool
        pool.initialize.assert_awaited_once_with(config, autocommit=True)
    pool.close.assert_awaited_once()
    assert order == ['open', 'close']
