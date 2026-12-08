import base64
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row

from marie.events.target_registry import TargetRejected
from marie.events.targets import SchedulerTargetDispatcher
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.conftest import SCHEMA


@pytest.fixture
async def registry(event_database):
    dsn, org, tenant = event_database
    conn = conninfo_to_dict(dsn)
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        {
            'hostname': conn['host'],
            'port': conn['port'],
            'username': conn['user'],
            'password': '',
            'database': conn['dbname'],
        },
        row_factory=tuple_row,
        autocommit=True,
    )
    try:
        await pool.execute((SCHEMA / '110_event_target_registry.sql').read_text())
        yield (
            SchedulerTargetDispatcher(None, pool),
            SchedulerTargetDispatcher(None, pool),
            dict(organization_id=org, tenant_id=tenant),
        )
    finally:
        await pool.close()


async def test_alias_namespaces_workspace_override_and_live_replacement(registry):
    control, worker, scope = registry
    alias = 'audit-' + uuid4().hex
    target = {'id': 'journal', 'type': 'log', 'binding': alias}
    ws = uuid4()
    other = uuid4()
    await control.pool.execute(
        "INSERT INTO marie_runtime.tenant(id,name,slug,organization_id) VALUES ($1,'Other',$2,$3)",
        other,
        str(other),
        scope['organization_id'],
    )
    with pytest.raises(PermissionError):
        await control.provision(
            alias, {'type': 'log'}, workspace_id=ws, self_service=True, **scope
        )
    sibling = {**scope, 'tenant_id': other}
    tenant_target = await control.provision(alias, {'type': 'log'}, **scope)
    sibling_target = await control.provision(alias, {'type': 'log'}, **sibling)
    workspace_target = await control.provision(
        alias, {'type': 'log'}, workspace_id=ws, **scope
    )
    assert (
        len({reg['id'] for reg in (tenant_target, sibling_target, workspace_target)})
        == 3
    )
    assert (await control.provision(alias, {'type': 'log'}, **scope))['revision'] == 1
    saved = await worker.validate_target(target, **scope)
    saved_ws = await worker.validate_target(target, workspace_id=ws, **scope)
    assert (
        saved['binding_id'] == tenant_target['id']
        and saved_ws['binding_id'] == workspace_target['id']
    )
    with pytest.raises(TargetRejected):
        await worker.validate_target(saved, **sibling)
    visible = await worker.list_targets(workspace_id=ws, **scope)
    assert [r['id'] for r in visible if r['alias'] == alias] == [workspace_target['id']]
    await control.set_enabled(alias, False, workspace_id=ws, **scope)
    assert not any(
        r['alias'] == alias for r in await worker.list_targets(workspace_id=ws, **scope)
    )
    with pytest.raises(TargetRejected):
        await worker.validate_target(target, workspace_id=ws, **scope)
    await worker(
        uuid4(), saved, {'source': '/demo', 'id': '1'}, {}, workspace_id=ws, **scope
    )
    await control.provision(
        alias, {'type': 'log', 'input_schema': {'type': 'object'}}, **scope
    )
    with pytest.raises(TargetRejected, match='changed'):
        await worker(uuid4(), saved, {'source': '/demo', 'id': '1'}, {}, **scope)
    with pytest.raises(PermissionError):
        await control.provision(alias, {'type': 'log'}, self_service=True, **scope)
    with pytest.raises(LookupError):
        await control.set_enabled(alias, False, self_service=True, **scope)
    assert (await worker.validate_target(target, **sibling))[
        'binding_id'
    ] == sibling_target['id']


async def test_tenant_managed_https_key_rotation_is_private_and_live(
    registry, monkeypatch
):
    control, worker, scope = registry
    monkeypatch.setenv(
        'MARIE_EVENT_WEBHOOK_MASTER_KEY',
        base64.urlsafe_b64encode(bytes(range(32))).decode(),
    )
    alias = 'receiver-' + uuid4().hex
    spec = {
        'type': 'http',
        'url': 'https://receiver.example/events',
        'timeout_seconds': 1e-6,
    }
    secret = 'tenant-owned-signing-secret'
    descriptor = await control.provision(
        alias, spec, signing_secret=secret, self_service=True, **scope
    )
    assert (
        await control.provision(
            alias, spec, signing_secret=secret, self_service=True, **scope
        )
    )['revision'] == descriptor['revision']
    target = {'binding': alias, 'type': 'http', 'id': 'push'}
    pinned = await worker.validate_target(target, **scope)
    cfg, cipher = await control.pool.fetchrow(
        'SELECT spec::text,signing_ciphertext FROM marie_runtime.event_target_registration WHERE id=$1',
        descriptor['id'],
    )
    assert secret not in cfg and secret.encode() not in cipher
    assert (
        secret not in str(descriptor)
        and secret not in str(pinned)
        and 'cipher' not in str(pinned)
    )
    send = AsyncMock(return_value={'accepted': True})
    monkeypatch.setattr('marie.events.transports.send_webhook', send)
    event = {'specversion': '1.0', 'type': 'demo', 'source': '/demo', 'id': 'one'}
    await worker(uuid4(), pinned, event, event, **scope)
    assert send.await_args.kwargs == {'signing_secret': secret}
    assert '_signing_ciphertext' not in send.await_args.args[0]
    newer = 'rotated-https-signing-secret'
    await control.provision(
        alias, spec, signing_secret=newer, self_service=True, **scope
    )
    await worker(uuid4(), pinned, event, event, **scope)
    assert send.await_args.kwargs == {'signing_secret': newer}
    await control.set_enabled(alias, False, self_service=True, **scope)
    with pytest.raises(TargetRejected):
        await worker(uuid4(), pinned, event, event, **scope)
    with pytest.raises(ValueError):
        await control.provision(
            alias,
            {'type': 'http', 'url': 'https://127.0.0.1'},
            self_service=True,
            **scope,
        )
    assert send.await_count == 2
