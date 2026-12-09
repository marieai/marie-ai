import base64
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.events.target_registry import TargetRejected, _binding, _digest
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
    with pytest.raises(ValueError, match='existing workspace'):
        await control.provision(alias, {'type': 'log'}, workspace_id=ws, **scope)
    historical_id = uuid4()
    await control.pool.execute(
        '''INSERT INTO marie_runtime.event_target_registration
           (id,organization_id,legacy_use_scope,alias,spec,binding_digest,managed_by)
           VALUES ($1,$2,$3,$4,$5,$6,'operator')''',
        historical_id,
        scope['organization_id'],
        Jsonb({'tenant_id': str(scope['tenant_id']), 'workspace_id': str(ws)}),
        alias,
        Jsonb({'type': 'log'}),
        _digest(
            _binding({'type': 'log'}, scope['organization_id'], scope['tenant_id'], ws)
        ),
    )
    workspace_target = await control.provision(
        alias, {'type': 'log'}, workspace_id=ws, **scope
    )
    assert workspace_target['id'] == str(historical_id)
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


async def test_messaging_worker_requires_pinned_operator_binding(registry, tmp_path):
    from marie.messaging.native_handler import NativeToastHandler
    from marie.messaging.worker_targets import WorkerMessagingTargets

    control, worker, scope = registry
    path = tmp_path / 'events.jsonl'
    transport = WorkerMessagingTargets(
        worker.pool, {'native': NativeToastHandler(str(path))}
    )
    worker.fabric = control.fabric = 'east'
    worker.messaging_targets = control.messaging_targets = transport
    alias = 'journal-' + uuid4().hex
    descriptor = await control.provision(
        alias, {'type': 'messaging', 'transport': 'native'}, **scope
    )
    assert descriptor['managed_by'] == 'operator'
    target = {'id': 'journal', 'type': 'messaging', 'binding': alias}
    pinned = await control.validate_target(target, **scope)
    assert pinned['delivery_fabric'] == 'east'
    delivery = uuid4()
    event = {'source': '/demo', 'type': 'updated', 'id': 'occurrence'}
    assert await worker(delivery, pinned, event, [1], **scope) == {
        'delivery_id': str(delivery),
        'transport': 'native',
    }
    worker.fabric = 'west'
    with pytest.raises(TargetRejected):
        await worker(delivery, pinned, event, [1], **scope)
    worker.fabric = 'east'
    await control.set_enabled(alias, False, **scope)
    with pytest.raises(TargetRejected):
        await worker(delivery, pinned, event, [1], **scope)
    assert len(path.read_text().splitlines()) == 1


async def test_messaging_delivery_claim_respects_target_fabric(registry, tmp_path):
    from marie.events.publish import emit
    from marie.events.routing import EventRouter, PlatformSubscriptions
    from marie.messaging.native_handler import NativeToastHandler
    from marie.messaging.worker_targets import WorkerMessagingTargets

    east, west, scope = registry
    path = tmp_path / 'events'
    east.fabric, west.fabric = 'east', 'west'
    east.messaging_targets = west.messaging_targets = WorkerMessagingTargets(
        east.pool, {'native': NativeToastHandler(str(path))}
    )
    target = {'id': 'journal', 'type': 'messaging', 'binding': 'native'}
    rule = {
        'name': 'platform-audit',
        'pattern': {'type': ['audit']},
        'targets': [target],
    }
    east_router, west_router = EventRouter(east.pool, east), EventRouter(
        west.pool, west
    )
    await PlatformSubscriptions(east.pool, 'east').put(
        {'pattern': rule['pattern'], 'targets': [target]}, expected_revision=0
    )
    alias = uuid4().hex
    await east.provision(
        alias,
        {'type': 'messaging', 'transport': 'native', 'fabric_group_id': 'east'},
        **scope,
    )
    tenant_target = {**target, 'binding': alias}
    with pytest.raises(TargetRejected):
        await west.validate_target(tenant_target, **scope)
    await east_router.save_rule(
        scope['organization_id'],
        scope['tenant_id'],
        {**rule, 'targets': [tenant_target]},
    )
    occurrence = dict(
        source='/example', type='audit', id='example', data={'status': 'ok'}
    )
    async with east.pool.acquire() as conn:
        await emit(
            conn, scope='PLATFORM', extensions={'fabricgroupid': 'east'}, **occurrence
        )
        await emit(conn, **scope, **occurrence)
    while await east_router.match_pending():
        pass
    assert await west_router.claim() is None
    received = set()
    for _ in range(2):
        row = await east_router.claim()
        assert row['target']['delivery_fabric'] == 'east'
        received.add(row['scope'])
        await east_router.deliver(row)
        assert (
            await east.pool.fetchval(
                'SELECT status FROM marie_scheduler.event_delivery WHERE id=$1',
                row['id'],
            )
            == 'succeeded'
        )
    assert (
        received == {'PLATFORM', 'TENANT'} and len(path.read_text().splitlines()) == 2
    )


async def test_org_destination_pins_alias_and_credentials_once(registry, monkeypatch):
    from marie.events.signing_keys import unseal
    from marie.events.target_registry import resolve_registration

    control, _, scope = registry
    org, first = scope['organization_id'], scope['tenant_id']
    second, other_org = uuid4(), uuid4()
    await control.pool.execute(
        "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES ($1,$2,'Second',$3)",
        second,
        org,
        str(second),
    )
    monkeypatch.setenv(
        'MARIE_EVENT_WEBHOOK_MASTER_KEY',
        base64.urlsafe_b64encode(bytes(range(32))).decode(),
    )
    alias = uuid4().hex
    secret = 'organization-test-signing-key'
    descriptor = await control.provision(
        alias,
        {'type': 'http', 'url': 'https://example.org/events'},
        organization_id=org,
        signing_secret=secret,
    )
    target = dict(type='http', id='send', binding=alias)
    saved, _ = await resolve_registration(control.pool, target, org, None, None)
    assert saved['binding_id'] == descriptor['id']
    for tenant in (first, second, None):
        pinned, binding = await resolve_registration(
            control.pool, saved, org, tenant, uuid4(), pinned=True
        )
        assert pinned == saved
        assert (
            unseal(
                binding['_signing_ciphertext'],
                organization_id=org,
                tenant_id=None,
                registration_id=descriptor['id'],
                purpose='target',
            )
            == secret
        )
    await control.pool.execute(
        "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=$1", second
    )
    with pytest.raises(TargetRejected):
        await resolve_registration(control.pool, target, org, second, None)
    assert (
        await resolve_registration(control.pool, saved, org, second, None, pinned=True)
    )[0] == saved
    for tenant in (first, None):
        with pytest.raises(TargetRejected):
            await resolve_registration(
                control.pool, saved, other_org, tenant, None, pinned=True
            )
    with pytest.raises((ValueError, PermissionError)):
        await control.provision(alias, {'type': 'log'}, self_service=True, **scope)
    private = uuid4().hex
    await control.provision(private, {'type': 'log'}, **scope)
    with pytest.raises((ValueError, PermissionError)):
        await control.provision(private, {'type': 'log'}, organization_id=org)
    for tenant in (None, second):
        with pytest.raises(TargetRejected):
            await resolve_registration(
                control.pool, dict(type='log', binding=private), org, tenant, None
            )


async def test_deleted_tenant_cannot_reactivate_private_destination(registry):
    control, _, scope = registry
    tenant = uuid4()
    org = scope['organization_id']
    create = "INSERT INTO marie_runtime.tenant(id, organization_id, name,slug) VALUES ($1,$2,'Private',$3)"
    await control.pool.execute(create, tenant, org, str(tenant))
    private = await control.provision(
        uuid4().hex, {'type': 'log'}, organization_id=org, tenant_id=tenant
    )
    shared = await control.provision(uuid4().hex, {'type': 'log'}, organization_id=org)
    await control.pool.execute('DELETE FROM marie_runtime.tenant WHERE id=$1', tenant)
    await control.pool.execute(create, tenant, org, str(tenant))
    visible = await control.list_targets(organization_id=org, tenant_id=tenant)
    assert shared['id'] in {row['id'] for row in visible}
    assert private['id'] not in {row['id'] for row in visible}
