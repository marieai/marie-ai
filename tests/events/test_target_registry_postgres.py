from unittest.mock import AsyncMock
from uuid import uuid4

import psycopg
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
    dsn, org = event_database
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
            dict(organization_id=org),
        )
    finally:
        await pool.close()


@pytest.mark.parametrize(
    ('spec', 'manager', 'constraint'),
    [
        ({'type': 'messaging', 'transport': transport}, 'operator', None)
        for transport in ('native', 'rabbitmq', 'otel', 'grpc_stream')
    ]
    + [
        ({'type': 'messaging'}, 'operator', 'event_target_messaging_spec'),
        (
            {'type': 'messaging', 'transport': 'unknown'},
            'operator',
            'event_target_messaging_spec',
        ),
        (
            {'type': 'messaging', 'transport': 'native'},
            'organization',
            'event_target_messaging_spec',
        ),
        (
            {'type': 'resume', 'queue': 'review', 'fabric_group_id': 'east'},
            'operator',
            None,
        ),
        (
            {'type': 'resume', 'queue': 'review', 'fabric_group_id': 'east'},
            'organization',
            'event_target_resume_spec',
        ),
        ({'type': 'resume', 'queue': 'review'}, 'operator', 'event_target_resume_spec'),
        (
            {'type': 'resume', 'queue': '', 'fabric_group_id': 'east'},
            'operator',
            'event_target_resume_spec',
        ),
    ],
)
def test_bootstrap_enforces_operator_target_specs(
    event_database, spec, manager, constraint
):
    dsn, org = event_database
    with psycopg.connect(dsn) as conn:
        sql = """INSERT INTO marie_runtime.event_target_registration
                 (organization_id,alias,spec,managed_by,binding_digest)
                 VALUES (%s,%s,%s,%s,repeat('0',64))"""
        args = (org, uuid4().hex, Jsonb(spec), manager)
        if constraint is None:
            conn.execute(sql, args)
        else:
            with pytest.raises(psycopg.errors.CheckViolation) as error:
                conn.execute(sql, args)
            assert error.value.diag.constraint_name == constraint


async def test_retired_agent_registration_is_readable_but_cannot_dispatch(registry):
    control, worker, scope = registry
    alias = 'retired-' + uuid4().hex
    spec = {
        'type': 'agent',
        'queue': 'checks',
        'fabric_group_id': 'test',
        'agent_ref': 'invoice-note@v1',
        'revision': 'v1',
    }
    with pytest.raises(ValueError, match='retired'):
        await control.provision(alias, spec, **scope)

    org = scope['organization_id']
    digest = _digest(_binding(spec, org))
    (reg_id,) = await control.pool.fetchrow(
        "INSERT INTO marie_runtime.event_target_registration "
        "(organization_id,alias,spec,managed_by,binding_digest) "
        "VALUES (%s,%s,%s,'operator',%s) RETURNING id",
        org,
        alias,
        Jsonb(spec),
        digest,
    )
    assert any(row['alias'] == alias for row in await control.list_targets(**scope))
    target = {'id': alias, 'type': 'agent', 'binding': alias}
    with pytest.raises(TargetRejected, match='retired'):
        await control.validate_target(target, **scope)
    with pytest.raises(TargetRejected, match='retired'):
        await worker(
            uuid4(),
            {**target, 'binding_id': str(reg_id), 'binding_digest': digest},
            {'id': 'approval', 'source': '/test'},
            {},
            **scope,
        )


async def test_organization_alias_isolation_and_live_replacement(registry):
    control, worker, scope = registry
    alias = 'audit-' + uuid4().hex
    target = {'id': 'journal', 'type': 'log', 'binding': alias}
    other = uuid4()
    await control.pool.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES ($1,'Other',$2,$3)",
        other,
        str(other),
        uuid4(),
    )
    sibling = {'organization_id': other}
    first = await control.provision(alias, {'type': 'log'}, **scope)
    sibling_target = await control.provision(alias, {'type': 'log'}, **sibling)
    assert first['id'] != sibling_target['id']
    assert (await control.provision(alias, {'type': 'log'}, **scope))['revision'] == 1
    saved = await worker.validate_target(target, **scope)
    assert saved['binding_id'] == first['id']
    with pytest.raises(TargetRejected):
        await worker.validate_target(saved, **sibling)
    assert [
        r['id'] for r in await worker.list_targets(**scope) if r['alias'] == alias
    ] == [first['id']]
    await worker(uuid4(), saved, {'source': '/demo', 'id': '1'}, {}, **scope)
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


async def test_organization_managed_https_key_rotation_is_private_and_live(
    registry, monkeypatch, webhook_key
):
    control, worker, scope = registry
    alias = 'receiver-' + uuid4().hex
    spec = {
        'type': 'http',
        'url': 'https://receiver.example/events',
        'timeout_seconds': 1e-6,
    }
    secret = 'organization-signing-secret'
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
        'SELECT spec::text,signing_ciphertext FROM marie_runtime.event_target_registration t JOIN marie_runtime.event_webhook_secret k USING(organization_id,id) WHERE id=$1',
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
    # Studio rotates without changing the target digest, including on queued deliveries.
    async with control.pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT set_config('marie.webhook_grace_seconds','1',true)")
        await conn.execute(
            '''UPDATE marie_runtime.event_webhook_secret
               SET signing_ciphertext=$1,signing_expires_at=clock_timestamp()+interval '1.5 seconds' WHERE id=$2''',
            cipher,
            descriptor['id'],
        )
    await worker(uuid4(), pinned, event, event, **scope)
    assert send.await_args.kwargs == {'signing_secret': newer, 'next_secret': secret}
    assert '_previous_ciphertext' not in send.await_args.args[0]
    await control.pool.execute('SELECT pg_sleep(1.05)')
    await worker(uuid4(), pinned, event, event, **scope)
    assert send.await_args.kwargs == {'signing_secret': secret}
    await control.pool.execute('SELECT pg_sleep(0.5)')
    with pytest.raises(RuntimeError, match='expired'):
        await worker(uuid4(), pinned, event, event, **scope)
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
    assert send.await_count == 4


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
    org_target = {**target, 'binding': alias}
    with pytest.raises(TargetRejected):
        await west.validate_target(org_target, **scope)
    await east_router.save_rule(
        scope['organization_id'],
        {**rule, 'targets': [org_target]},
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
        received == {'PLATFORM', 'ORGANIZATION'}
        and len(path.read_text().splitlines()) == 2
    )


async def test_org_destination_pins_alias_and_credentials_once(registry, webhook_key):
    from marie.events.signing_keys import unseal
    from marie.events.target_registry import resolve_registration

    control, _, scope = registry
    org, other_org = scope['organization_id'], uuid4()
    alias = uuid4().hex
    secret = 'organization-test-signing-key'
    descriptor = await control.provision(
        alias,
        {'type': 'http', 'url': 'https://example.org/events'},
        organization_id=org,
        signing_secret=secret,
    )
    target = dict(type='http', id='send', binding=alias)
    saved, _ = await resolve_registration(control.pool, target, org)
    assert saved['binding_id'] == descriptor['id']
    with pytest.raises(TargetRejected, match='pinned'):
        await resolve_registration(control.pool, target, org, pinned=True)
    pinned, binding = await resolve_registration(control.pool, saved, org, pinned=True)
    assert pinned == saved
    assert (
        unseal(
            binding['_signing_ciphertext'],
            organization_id=org,
            registration_id=descriptor['id'],
            purpose='target',
        )
        == secret
    )
    with pytest.raises(RuntimeError):
        unseal(
            binding['_signing_ciphertext'],
            organization_id=other_org,
            registration_id=descriptor['id'],
            purpose='target',
        )
    with pytest.raises(TargetRejected):
        await resolve_registration(control.pool, saved, other_org, pinned=True)
    with pytest.raises(PermissionError):
        await control.provision(alias, {'type': 'log'}, self_service=True, **scope)
