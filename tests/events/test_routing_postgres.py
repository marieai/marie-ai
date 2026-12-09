"""Use MARIE_EVENT_BUS_TEST_PORT for a disposable local PostgreSQL cluster."""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.events.routing import (
    EventRouter,
    PermanentDeliveryError,
    PlatformSubscriptions,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


class Probe:
    def __init__(self):
        self.seen = {}

    async def validate_target(self, target, **scope):
        return target

    async def workspace_registered(self, *args, **kwargs):
        return True

    async def __call__(self, delivery_id, target, event, payload, **scope):
        assert payload == event['data']['revision']
        return self.seen.setdefault(delivery_id, {'admission_id': str(uuid4())})


@pytest.fixture
async def bus(request):
    port = os.getenv('MARIE_EVENT_BUS_TEST_PORT')
    if not port:
        pytest.skip(
            'Set MARIE_EVENT_BUS_TEST_PORT to a disposable local PostgreSQL instance'
        )
    database = 'event_routing_' + uuid4().hex
    config = dict(
        hostname='127.0.0.1',
        username='postgres',
        password='',
        database=database,
        port=int(port),
    )
    admin = await psycopg.AsyncConnection.connect(
        host='127.0.0.1', port=port, user='postgres', dbname='postgres', autocommit=True
    )
    await admin.execute(f'CREATE DATABASE {database}')
    pool = AsyncPostgresConnectionPool()
    try:
        await pool.initialize(config, autocommit=True, row_factory=tuple_row)
        schema = Path(__file__).resolve().parents[2] / 'config/psql/schema'
        await pool.execute(
            "CREATE SCHEMA marie_scheduler; CREATE SCHEMA marie_runtime; CREATE TYPE marie_runtime.connection_visibility AS ENUM ('system','organization')"
        )
        for migration in [
            '051_sensor_enums.sql',
            '052_sensor_tables.sql',
            '053_event_log.sql',
            '054_notify_sensor_event.sql',
            '102_shared_platform_registry.sql',
            '106_event_bus.sql',
            '107_event_routing.sql',
            '109_event_access.sql',
            '110_event_target_registry.sql',
            '111_event_source_registry.sql',
            '113_event_scope.sql',
            '122_organization_event_routing.sql',
        ]:
            if hasattr(request, 'param') and int(migration[:3]) > request.param:
                continue
            await pool.execute(
                (schema / migration).read_text().replace('{schema}', 'marie_scheduler')
            )
        org, tenant = str(uuid4()), str(uuid4())
        await pool.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES ($1,'Org','org',$1)",
            org,
        )
        await pool.execute(
            "INSERT INTO marie_runtime.tenant(id,name,slug,organization_id) VALUES ($1,'Tenant','tenant',$2)",
            tenant,
            org,
        )
        dispatch = Probe()
        router = EventRouter(pool, dispatch, poll_seconds=0.01)

        async def publish(revision, *, subject='one', workspace=None):
            event = {
                'specversion': '1.0',
                'source': 'https://example.test/events',
                'id': str(uuid4()),
                'type': 'test.updated',
                'subject': subject,
                'data': {'revision': revision},
            }
            return await pool.fetchval(
                'SELECT event_log_id FROM marie_scheduler.event_bus_publish($1,$2,$3,$4)',
                org,
                tenant,
                Jsonb(event),
                workspace,
            )

        body = {
            'name': 'check',
            'pattern': {'type': ['test.updated']},
            'targets': [
                {
                    'id': 'review',
                    'binding': 'one',
                    'type': 'log',
                    'input_path': '$.data.revision',
                }
            ],
        }
        yield SimpleNamespace(**locals())
    finally:
        await pool.close()
        await admin.execute(f'DROP DATABASE {database} WITH (FORCE)')
        await admin.close()


async def test_toast_publishes_in_transaction_and_only_worker_delivers(bus):
    from marie.messaging import Toast

    await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    occurrence = dict(
        organization_id=bus.org,
        tenant_id=bus.tenant,
        source='urn:marie:test',
        type='test.updated',
        id='one',
        data={'revision': 1},
    )
    async with bus.pool.acquire() as conn:
        with pytest.raises(RuntimeError, match='rollback'):
            async with conn.transaction():
                await Toast.notify(conn, **occurrence)
                assert await bus.router.match_pending() == 0
                raise RuntimeError('rollback')
        assert await bus.router.match_pending() == 0
        first = await Toast.notify(conn, **occurrence)
        retry = await Toast.notify(conn, **occurrence)
        assert first['status'] == 'accepted'
        assert retry['status'] == 'duplicate'
        assert retry['event_id'] == first['event_id']

    assert bus.dispatch.seen == {}
    assert await bus.router.match_pending() == 1
    delivery = await bus.router.claim()
    await bus.router.deliver(delivery)
    assert len(bus.dispatch.seen) == 1
    assert await bus.router.claim() is None


async def test_rule_revision_fences_retry_receipts_and_replay(bus):
    await bus.publish(0)
    rule = await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    first = await bus.publish(1)
    await bus.router.set_rule_enabled(bus.org, bus.tenant, rule['id'], False)
    await bus.publish(2)
    await bus.router.set_rule_enabled(bus.org, bus.tenant, rule['id'], True)
    last = await bus.publish(3)
    assert (
        sum(
            await asyncio.gather(bus.router.match_pending(), bus.router.match_pending())
        )
        == 4
    )
    rows = await bus.router.deliveries(bus.org, bus.tenant)
    assert {r['input'] for r in rows} == {1, 3}
    claims = await asyncio.gather(bus.router.claim(), bus.router.claim())
    [a] = [item for item in claims if item]
    assert a['event_log_id'] == first
    # Receiver accepted, then the worker died while acknowledging.
    dest = await bus.dispatch(a['id'], a['target'], a['event'], a['input'])
    await bus.pool.execute(
        "UPDATE marie_scheduler.event_delivery SET lease_until=now()-interval '1 minute' WHERE id=$1",
        a['id'],
    )
    b = await bus.router.claim()
    assert a['id'] == b['id'] and a['lease_token'] != b['lease_token']
    assert not await bus.router._finish(a, dest)
    await bus.router.deliver(b)
    c = await bus.router.claim()
    assert c['event_log_id'] == last
    await bus.router._finish(c, error=PermanentDeliveryError())
    assert len(await bus.router.deliveries(bus.org, bus.tenant, dead_only=True)) == 1
    await bus.router.redrive(bus.org, bus.tenant, c['id'])
    redrive = await bus.router.claim()
    assert redrive['id'] == c['id'] and redrive['attempts'] == 1
    await bus.router.deliver(redrive)
    succeeded = await bus.router.deliveries(bus.org, bus.tenant)
    assert len(succeeded) == 2 and {
        r['receipt']['admission_id'] for r in succeeded
    } == {r['admission_id'] for r in bus.dispatch.seen.values()}
    assert all(len(r['attempt_history']) == 2 for r in succeeded)
    req = {'from': first, 'to': last, 'request_id': 'replay-1'}
    replay = await bus.router.replay(bus.org, bus.tenant, rule['id'], req)
    assert (replay['matched'], replay['created_deliveries']) == (3, 3)
    assert (await bus.router.replay(bus.org, bus.tenant, rule['id'], req))[
        'id'
    ] == replay['id']
    assert (await bus.router.get_replay(bus.org, bus.tenant, replay['id']))[
        'id'
    ] == replay['id']
    assert (
        await bus.router.replay(
            bus.org,
            bus.tenant,
            rule['id'],
            {**req, 'request_id': 'gaps', 'dedupe_against_original': True},
        )
    )['created_deliveries'] == 1
    with pytest.raises(ValueError):
        await bus.router.replay(
            bus.org, bus.tenant, rule['id'], {**req, 'to': last + 1}
        )


async def legacy_workspace_rule(bus, body, workspace):
    rule_id = await bus.pool.fetchval(
        """INSERT INTO marie_scheduler.event_rule(organization_id,tenant_id,workspace_id,name)
           VALUES ($1,$2,$3,$4) RETURNING id""",
        bus.org,
        bus.tenant,
        workspace,
        body['name'],
    )
    await bus.pool.execute(
        """INSERT INTO marie_scheduler.event_rule_revision(rule_id,revision,after_position,enabled,pattern,targets)
           VALUES ($1,1,0,true,$2,$3)""",
        rule_id,
        Jsonb(body['pattern']),
        Jsonb(body['targets']),
    )
    return await bus.router.get_rule(bus.org, bus.tenant, rule_id)


async def test_independent_fanout_and_workspace_boundary(bus):
    ws = str(uuid4())
    body = {
        **bus.body,
        'targets': [bus.body['targets'][0], {**bus.body['targets'][0], 'id': 'other'}],
    }
    rule = await legacy_workspace_rule(bus, body, ws)
    await bus.publish(1, workspace=ws)
    await bus.publish(2, workspace=ws)
    await bus.publish(3, workspace=str(uuid4()))
    await bus.router.match_pending()
    rows = await bus.router.deliveries(bus.org, bus.tenant)
    assert len(rows) == 4 and {r['workspace_id'] for r in rows} == {ws}
    a, b = await bus.router.claim(), await bus.router.claim()
    assert a['target_id'] != b['target_id'] and a['input'] == b['input'] == 1
    await bus.router._finish(a, error=PermanentDeliveryError())
    await bus.router.deliver(b)
    c = await bus.router.claim()
    assert c['target_id'] == b['target_id'] and c['input'] == 2
    assert await bus.router.claim() is None
    await bus.router.skip(bus.org, bus.tenant, a['id'])
    assert (await bus.router.claim())['target_id'] == a['target_id']
    with pytest.raises(LookupError):
        await bus.router.get_rule(bus.org, str(uuid4()), rule['id'])
    dry = await bus.router.replay(
        bus.org, bus.tenant, rule['id'], {'from': 0, 'to': 100, 'dry_run': True}
    )
    assert dry['matched'] == 2 and len(dry['sample']) == 2


async def test_archived_precision_and_resumable_pinned_replay(bus, monkeypatch):
    from decimal import Decimal

    from marie.events import routing
    from marie.events.json_codec import dumps

    ids = []
    precise = Decimal('1234567890.123456789123456789')
    for n in range(5):
        event = {
            'specversion': '1.0',
            'type': 'test.updated',
            'source': '/trusted',
            'id': str(n),
            'data': {'revision': precise},
        }
        ids.append(
            await bus.pool.fetchval(
                'SELECT event_log_id FROM marie_scheduler.event_bus_publish($1,$2,$3)',
                bus.org,
                bus.tenant,
                Jsonb(event, dumps=dumps),
            )
        )
    while await bus.router.match_pending():
        pass
    assert (
        await bus.pool.fetchval(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 hour',100)"
        )
        == 5
    )
    rule = await bus.router.save_rule(
        bus.org,
        bus.tenant,
        {**bus.body, 'pattern': {'data': {'revision': [{'numeric': ['=', precise]}]}}},
    )
    monkeypatch.setattr(routing, '_BATCH', 2)
    replay = await bus.router.replay(
        bus.org,
        bus.tenant,
        rule['id'],
        {'from': ids[0], 'to': ids[-1], 'request_id': 'first'},
    )
    assert replay['status'] == 'running' and replay['matched'] == 2
    await bus.router.save_rule(
        bus.org,
        bus.tenant,
        {**bus.body, 'pattern': {'type': ['different']}},
        rule['id'],
    )
    # A replacement gateway resumes the same replay even after the rule was edited.
    replacement = EventRouter(bus.pool, bus.dispatch)
    while await replacement._advance_replay():
        pass
    end = await replacement.get_replay(bus.org, bus.tenant, replay['id'])
    assert (
        end['status'] == 'completed'
        and end['matched'] == end['created_deliveries'] == 5
    )
    rows = await replacement.deliveries(bus.org, bus.tenant)
    assert {r['input'] for r in rows} == {precise}
    claimed = await replacement.claim()
    assert claimed['event']['data']['revision'] == precise


async def test_retry_limits_redrive_audit_and_age(bus):
    target = {
        **bus.body['targets'][0],
        'retry': {'max_retries': 0, 'max_age_seconds': 5},
    }
    await bus.router.save_rule(bus.org, bus.tenant, {**bus.body, 'targets': [target]})
    await bus.publish(1)
    await bus.router.match_pending()
    row = await bus.router.claim()
    await bus.router._finish(row, error=TimeoutError())
    [dead] = await bus.router.deliveries(bus.org, bus.tenant, dead_only=True)
    assert dead['exhausted_limit'] == 'attempts' and dead['max_attempts'] == 1

    async def redrive():
        return await bus.router.redrive(
            bus.org,
            bus.tenant,
            row['id'],
            operator='operator-a',
            request_id='approval-9',
        )

    result = await redrive()
    await bus.pool.execute(
        "UPDATE marie_scheduler.event_delivery SET retry_started_at=now()-interval '1 minute' WHERE id=$1",
        row['id'],
    )
    assert await bus.router.claim() is None
    assert await redrive() == result
    [dead] = await bus.router.deliveries(bus.org, bus.tenant, dead_only=True)
    assert dead['exhausted_limit'] == 'age' and dead['total_attempts'] == 1
    assert len(dead['dispositions']) == 1
    assert dead['dispositions'][0]['actor'] == 'operator-a'
    with pytest.raises(ValueError, match='Conflicting'):
        await bus.router.skip(
            bus.org,
            bus.tenant,
            dead['id'],
            operator='operator-a',
            request_id='approval-9',
        )


@pytest.mark.parametrize("fail_matching", [False, True])
async def test_worker_recovers_with_notifications_disabled(
    bus, monkeypatch, fail_matching
):
    rule = await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    await bus.publish(7)
    if fail_matching:
        await bus.router.match_pending()

        async def unavailable():
            raise RuntimeError('temporarily unavailable')

        monkeypatch.setattr(bus.router, 'match_pending', unavailable)
        monkeypatch.setattr(bus.router, '_advance_replay', unavailable)
    task = asyncio.create_task(bus.router.run())
    try:
        async with asyncio.timeout(5):
            while True:
                rows = await bus.router.deliveries(bus.org, bus.tenant, rule['id'])
                if rows and rows[0]['status'] == 'succeeded':
                    break
                await asyncio.sleep(0.01)
    finally:
        bus.router.stop()
        await task


async def test_fabric_bound_claim_and_scoped_detail(bus):
    fabric = str(uuid4())
    bus.dispatch.fabric = fabric
    target = {**bus.body['targets'][0], 'delivery_fabric': fabric}
    await bus.router.save_rule(bus.org, bus.tenant, {**bus.body, 'targets': [target]})
    await bus.publish(1)
    await bus.router.match_pending()
    other = Probe()
    other.fabric = str(uuid4())
    assert await EventRouter(bus.pool, other).claim() is None
    accepted = await bus.router.claim()
    detail = await bus.router.delivery_detail(bus.org, bus.tenant, accepted['id'])
    assert detail['attempts'] == 1 and 'lease_token' not in detail
    with pytest.raises(LookupError):
        await bus.router.delivery_detail(bus.org, str(uuid4()), accepted['id'])


async def test_reapplying_migrations_preserves_pending_and_blocked_receipts(bus):
    await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    await bus.publish(1)
    schema = Path(__file__).resolve().parents[2] / 'config/psql/schema'
    for name in ['106_event_bus.sql', '107_event_routing.sql']:
        await bus.pool.execute(
            (schema / name).read_text().replace('{schema}', 'marie_scheduler')
        )
    assert await bus.router.match_pending() == 1
    row = await bus.router.claim()
    assert not await bus.pool.fetchval(
        'SELECT marie_scheduler.event_bus_delivery_complete($1)', row['event_id']
    )
    await bus.router.deliver(row)
    assert await bus.pool.fetchval(
        'SELECT marie_scheduler.event_bus_delivery_complete($1)', row['event_id']
    )


async def test_committed_publish_waits_for_suspended_tenant_then_delivers(bus):
    await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    await bus.publish(1)
    await bus.pool.execute(
        "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=$1", bus.tenant
    )
    assert await bus.router.match_pending() == 1
    assert await bus.router.claim() is None
    [queued] = await bus.router.deliveries(bus.org, bus.tenant)
    assert queued['status'] == 'pending'
    assert queued['retry_deadline'] is None
    await bus.pool.execute(
        "UPDATE marie_runtime.tenant SET status='active' WHERE id=$1", bus.tenant
    )
    claimed = await bus.router.claim()
    assert claimed['id'] == queued['id']
    await bus.router.deliver(claimed)
    assert len(bus.dispatch.seen) == 1


async def test_ordered_successor_gets_its_retry_window_at_first_claim(bus):
    target = {**bus.body['targets'][0], 'retry': {'max_age_seconds': 1}}
    await bus.router.save_rule(bus.org, bus.tenant, {**bus.body, 'targets': [target]})
    await bus.publish(1)
    await bus.publish(2)
    await bus.router.match_pending()
    first = await bus.router.claim()
    await bus.router._finish(first, error=TimeoutError())
    await bus.pool.execute(
        "UPDATE marie_scheduler.event_delivery SET retry_started_at=now()-interval '1 day' WHERE id=$1",
        first['id'],
    )
    assert await bus.router.claim() is None
    head, successor = sorted(
        await bus.router.deliveries(bus.org, bus.tenant),
        key=lambda d: d['event_log_id'],
    )
    assert (head['status'], head['exhausted_limit']) == ('dead', 'age')
    assert (successor['status'], successor['retry_deadline']) == ('pending', None)
    await bus.router.skip(bus.org, bus.tenant, head['id'])
    claimed = await bus.router.claim()
    assert claimed['id'] == successor['id'] and claimed['retry_deadline'] is not None
    await bus.router.deliver(claimed)


async def test_platform_scope_isolated_across_routing_retry_and_archive(bus):
    from marie.events.publish import EventConflict, emit

    bus.dispatch.fabric = 'east'
    subs = PlatformSubscriptions(bus.pool, 'east')
    target = {**bus.body['targets'][0], 'type': 'messaging', 'binding': 'native'}
    platform = {'pattern': bus.body['pattern'], 'targets': [target]}
    rule = await subs.put(platform, expected_revision=0)
    assert await subs.put(platform, expected_revision=1) == rule
    tenant_rule = await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    occurrence = dict(
        source='urn:marie:cluster:test',
        type='test.updated',
        id='one',
        subject='node',
        extensions={'fabricgroupid': 'east'},
        data={'revision': 1},
    )
    async with bus.pool.acquire() as conn:
        accepted, tenant = (
            await emit(conn, scope='PLATFORM', **occurrence),
            await emit(
                conn, organization_id=bus.org, tenant_id=bus.tenant, **occurrence
            ),
        )
        assert accepted['event_id'] != tenant['event_id']
        await emit(
            conn, scope='PLATFORM', **{**occurrence, 'id': 'two', 'type': 'unmatched'}
        )

    assert [r['id'] for r in await bus.router.list_rules(bus.org, bus.tenant)] == [
        tenant_rule['id']
    ]
    with pytest.raises(LookupError):
        await bus.router.get_rule(bus.org, bus.tenant, rule['id'])
    while await bus.router.match_pending():
        pass
    claimed = [await bus.router.claim(), await bus.router.claim()]
    platform_delivery = next(row for row in claimed if row['scope'] == 'PLATFORM')
    assert platform_delivery['rule_id'] == rule['id']
    assert (
        platform_delivery['organization_id'] is platform_delivery['tenant_id'] is None
    )
    [visible] = await bus.router.deliveries(bus.org, bus.tenant)
    assert visible['scope'] == 'TENANT' and visible['rule_id'] == tenant_rule['id']
    await bus.router._finish(platform_delivery, error=TimeoutError())
    await bus.pool.execute(
        "UPDATE marie_scheduler.event_delivery SET next_attempt_at=now() WHERE id=$1",
        platform_delivery['id'],
    )
    retry = await bus.router.claim()
    assert retry['id'] == platform_delivery['id'] and retry['attempts'] == 2
    await bus.router.deliver(retry)
    assert await bus.router.claim() is None
    assert (
        await bus.pool.fetchval(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 hour',100)"
        )
        == 2
    )
    assert (
        await bus.pool.fetchval(
            "SELECT scope FROM marie_scheduler.event_log_archive WHERE event_id=$1",
            accepted['event_id'],
        )
        == 'PLATFORM'
    )
    async with bus.pool.acquire() as conn:
        assert (await emit(conn, scope='PLATFORM', **occurrence))[
            'status'
        ] == 'duplicate'
        with pytest.raises(EventConflict):
            await emit(
                conn, scope='PLATFORM', **{**occurrence, 'data': {'revision': 7}}
            )
        assert not await conn.fetchval(
            "SELECT count(*) FROM marie_scheduler.event_bus_lookup($1,$2,$3)",
            bus.org,
            bus.tenant,
            accepted['event_id'],
        )


async def test_explicit_platform_scope_and_deployment_targets_only(bus):
    from marie.events.publish import emit

    async with bus.pool.acquire() as conn:
        for owner in (
            {},
            {'scope': 'PLATFORM', 'tenant_id': bus.tenant},
            {'scope': 'PLATFORM', 'workspace_id': str(uuid4())},
            {'scope': 'OTHER'},
        ):
            with pytest.raises(ValueError):
                await emit(conn, **owner, source='/s', type='updated', id='one')
    with pytest.raises(ValueError):
        await PlatformSubscriptions(bus.pool, 'east').put(
            {'pattern': {}, 'targets': bus.body['targets']}, expected_revision=0
        )
    with pytest.raises(ValueError):
        await bus.router.save_rule(
            bus.org, bus.tenant, {**bus.body, 'scope': 'PLATFORM'}
        )


async def test_typed_publish_and_disabled_platform_subscription(bus):
    from marie.events.publish import publish_platform, publish_tenant

    event = dict(
        source='/runtime',
        id='start',
        type='test.updated',
        data={'revision': 1},
        extensions={'fabricgroupid': 'east'},
    )

    bus.dispatch.fabric = 'east'
    subs = PlatformSubscriptions(bus.pool, 'east')
    body = {
        'pattern': bus.body['pattern'],
        'targets': [
            {**bus.body['targets'][0], 'type': 'messaging', 'binding': 'native'}
        ],
    }
    rule = await subs.put(body, expected_revision=0)
    async with bus.pool.acquire() as conn:
        platform = await publish_platform(conn, **event)
        await publish_tenant(
            conn, organization_id=bus.org, tenant_id=bus.tenant, **event
        )
        disabled = {**body, 'enabled': False, 'targets': []}
        revision = await subs.put(disabled, expected_revision=1)
        assert (
            revision['id'] == rule['id']
            and revision['revision'] == rule['revision'] + 1
        )
        assert await subs.put(disabled, expected_revision=2) == revision
        await publish_platform(conn, **{**event, 'id': 'next'})
        with pytest.raises(ValueError):
            await subs.put({**disabled, 'enabled': True}, expected_revision=2)
        assert (
            await conn.fetchval(
                """
            SELECT count(*) FROM marie_scheduler.event_bus_pending p
            JOIN marie_scheduler.event_log e USING(event_log_id)
            WHERE e.scope='PLATFORM' AND p.match_shard <> marie_scheduler.event_match_shard(e)
        """
            )
            == 0
        )
    while await bus.router.match_pending():
        pass
    claimed = await bus.router.claim()
    assert claimed['event_id'] == platform['event_id']
    assert await bus.router.claim() is None


@pytest.mark.parametrize('bus', [107], indirect=True)
async def test_scope_upgrade_preserves_old_sensor_and_tenant_events(bus):
    archived = await bus.publish(1)
    await bus.pool.execute(
        'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=$1', archived
    )
    assert (
        await bus.pool.fetchval(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 hour',10)"
        )
        == 1
    )
    pending = await bus.publish(2)
    legacy = await bus.pool.fetchval(
        "INSERT INTO marie_scheduler.event_log(source,payload) VALUES ('sensor','{}') RETURNING event_log_id"
    )
    await bus.pool.execute((bus.schema / '110_event_target_registry.sql').read_text())
    upgrade = (
        (bus.schema / '113_event_scope.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    for _ in range(2):
        await bus.pool.execute(upgrade)
    for table, position in [('event_log_archive', archived), ('event_log', pending)]:
        assert (
            await bus.pool.fetchval(
                f"SELECT scope FROM marie_scheduler.{table} WHERE event_log_id=$1 AND organization_id=$2 AND tenant_id=$3",
                position,
                bus.org,
                bus.tenant,
            )
            == 'TENANT'
        )
    assert await bus.pool.fetchval(
        'SELECT scope IS NULL FROM marie_scheduler.event_log WHERE event_log_id=$1',
        legacy,
    )
    assert await bus.router.match_pending() == 1
    assert await bus.router.claim() is None


async def test_database_ownership_checks_and_platform_append_privilege(bus):
    bad_owners = [
        ('TENANT', bus.org, None, None),
        ('TENANT', None, bus.tenant, None),
        ('PLATFORM', bus.org, bus.tenant, None),
        ('PLATFORM', None, None, str(uuid4())),
        ('unknown', None, None, None),
    ]
    async with bus.pool.acquire() as conn:
        for scope, org, tenant, workspace in bad_owners:
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(
                    """
                    INSERT INTO marie_scheduler.event_log(scope,bus,source,payload,organization_id,tenant_id,workspace_id)
                    VALUES ($1,'default','/test','{}',$2,$3,$4)
                """,
                    scope,
                    org,
                    tenant,
                    workspace,
                )
        role = 'event_reader_' + uuid4().hex
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            async with conn.transaction():
                await conn.execute(f'CREATE ROLE {role}')
                await conn.execute(f'GRANT USAGE ON SCHEMA marie_scheduler TO {role}')
                await conn.execute(f'SET LOCAL ROLE {role}')
                await conn.execute(
                    "SELECT * FROM marie_scheduler.event_bus_publish_platform('{}')"
                )


async def test_platform_rule_revision_preserves_json_value_types(bus):
    subs = PlatformSubscriptions(bus.pool, 'east')
    body = {'targets': [{'type': 'messaging', 'binding': 'native', 'id': 'journal'}]}
    original = await subs.put(
        {**body, 'pattern': {'data': {'revision': [True]}}}, expected_revision=0
    )
    updated = await subs.put(
        {**body, 'pattern': {'data': {'revision': [1]}}}, expected_revision=1
    )
    assert updated['revision'] == original['revision'] + 1


async def test_gateway_seeds_once_and_preserves_operator_policy(bus):
    east = PlatformSubscriptions(bus.pool, 'east')
    west = PlatformSubscriptions(bus.pool, 'west')
    created, concurrent = await asyncio.gather(
        east.seed(['grpc_stream']), east.seed(['grpc_stream'])
    )
    assert created == concurrent
    assert created['revision'] == 1
    assert created['name'] == 'gateway.east.platform-notifications'
    assert created['pattern'] == {'fabricgroupid': ['east']}
    assert created['targets'] == [
        {
            'id': 'grpc_stream',
            'type': 'messaging',
            'binding': 'grpc_stream',
            'delivery_fabric': 'east',
        }
    ]
    spec = {
        'enabled': False,
        'pattern': {'type': ['alert']},
        'targets': [
            {
                'id': 'amqp',
                'binding': 'rabbitmq',
                'type': 'messaging',
                'retry': {'max_retries': 2},
            }
        ],
    }
    edited = await east.put(spec, expected_revision=1)
    assert edited['revision'] == 2
    assert edited['pattern'] == {'type': ['alert'], 'fabricgroupid': ['east']}
    assert edited['targets'][0]['delivery_fabric'] == 'east'
    assert await east.seed([]) == await east.seed(['otel']) == edited
    assert await east.get() == edited
    assert (await west.seed([]))['enabled'] is False
    assert (await west.seed(['native', 'otel']))['targets'] == []
    assert [
        target['binding']
        for target in (
            await PlatformSubscriptions(bus.pool, 'south').seed(['otel', 'native'])
        )['targets']
    ] == ['native', 'otel']
    with pytest.raises(ValueError, match='revision'):
        await east.put({**spec, 'enabled': True}, expected_revision=1)
    with pytest.raises(ValueError, match='fabric'):
        await east.put(
            {**spec, 'pattern': {'fabricgroupid': ['west']}}, expected_revision=2
        )
    with pytest.raises(ValueError, match='fabric'):
        await east.put(
            {**spec, 'targets': [{**spec['targets'][0], 'delivery_fabric': 'west'}]},
            expected_revision=2,
        )
    assert (await west.get())['revision'] == 1
    assert await east.get() == edited


@pytest.mark.parametrize('another_binding', [False, True])
async def test_gateway_retires_legacy_psql_without_reseeding(bus, another_binding):
    subs = PlatformSubscriptions(bus.pool, 'east')
    legacy = {
        'type': 'messaging',
        'id': 'psql',
        'binding': 'psql',
        'delivery_fabric': 'east',
    }
    grpc = {
        'type': 'messaging',
        'id': 'live',
        'binding': 'grpc_stream',
        'delivery_fabric': 'east',
        'retry': {'max_retries': 3},
    }
    targets = [legacy, grpc] if another_binding else [legacy]
    pattern = {'fabricgroupid': ['east'], 'type': ['alert']}
    async with bus.pool.acquire() as conn, conn.transaction():
        row_id = await conn.fetchval(
            "INSERT INTO marie_scheduler.event_rule(scope,name) VALUES ('PLATFORM','gateway.east.platform-notifications') RETURNING id"
        )
        await conn.execute(
            'INSERT INTO marie_scheduler.event_rule_revision(rule_id,revision,after_position,enabled,pattern,targets) '
            'VALUES ($1,1,0,true,$2,$3)',
            row_id,
            Jsonb(pattern),
            Jsonb(targets),
        )
    saved, again = await asyncio.gather(subs.seed(['otel']), subs.seed([]))
    assert saved == again
    assert saved['revision'] == 2
    assert saved['enabled'] == another_binding
    assert saved['pattern'] == pattern
    assert saved['targets'] == ([grpc] if another_binding else [])
    assert (
        await bus.pool.fetchval(
            'SELECT targets FROM marie_scheduler.event_rule_revision WHERE rule_id=$1 AND revision=1',
            row_id,
        )
        == targets
    )


async def test_platform_operator_recovers_ordered_deliveries_only_on_its_fabric(
    bus, monkeypatch, capsys
):
    import json
    import sys

    from marie.events.platform_subscription import main
    from marie.events.publish import publish_platform

    for setting, value in (
        ('PGHOST', '127.0.0.1'),
        ('PGPORT', bus.port),
        ('PGDATABASE', bus.database),
        ('PGUSER', 'postgres'),
    ):
        monkeypatch.setenv(setting, value)

    async def cli(fabric, *args):
        monkeypatch.setattr(
            sys, 'argv', ['platform_subscription', '--fabric', fabric, *args]
        )
        await asyncio.to_thread(main)
        return json.loads(capsys.readouterr().out)

    bus.dispatch.fabric = 'east'
    await PlatformSubscriptions(bus.pool, 'east').seed(['native'])
    async with bus.pool.acquire() as conn:
        for position in (1, 2):
            await publish_platform(
                conn,
                source='/gateway',
                type='gateway.status',
                id=str(position),
                subject='node',
                extensions={'fabricgroupid': 'east'},
                data={'revision': position},
            )
    await bus.router.match_pending()
    head = await bus.router.claim()
    await bus.router._finish(head, error=PermanentDeliveryError())
    assert await bus.router.claim() is None
    [dead] = await cli('east', 'deliveries', '--dead-only')
    assert dead['id'] == head['id'] and dead['total_attempts'] == 1
    assert await cli('west', 'deliveries') == []
    with pytest.raises(SystemExit):
        await cli('west', 'redrive', head['id'], '--request-id', 'repair')
    with pytest.raises(LookupError):
        await bus.router.skip(bus.org, bus.tenant, head['id'])

    retry = await cli('east', 'redrive', head['id'], '--request-id', 'repair')
    assert await cli('east', 'redrive', head['id'], '--request-id', 'repair') == retry
    claimed = await bus.router.claim()
    assert claimed['id'] == head['id'] and claimed['total_attempts'] == 2
    with pytest.raises(SystemExit):
        await cli('east', 'skip', head['id'], '--request-id', 'during-lease')
    await bus.router._finish(claimed, error=PermanentDeliveryError())
    with pytest.raises(SystemExit):
        await cli('east', 'skip', head['id'], '--request-id', 'repair')
    assert (await cli('east', 'skip', head['id'], '--request-id', 'release'))[
        'status'
    ] == 'skipped'
    successor = await bus.router.claim()
    assert successor['event_log_id'] > head['event_log_id']
    assert await bus.pool.fetch(
        'SELECT request_id,action,actor FROM marie_scheduler.event_delivery_disposition WHERE delivery_id=$1 ORDER BY created_at',
        head['id'],
    ) == [('repair', 'pending', 'postgres'), ('release', 'skipped', 'postgres')]


async def test_platform_delivery_limit_is_per_fabric(bus):
    from marie.events.publish import publish_platform

    for fabric, count in [('east', 21), ('west', 1)]:
        await PlatformSubscriptions(bus.pool, fabric).seed(['native'])
        async with bus.pool.acquire() as conn:
            for n in range(count):
                await publish_platform(
                    conn,
                    source='/gateway',
                    type='gateway.status',
                    id=f'{fabric}-{n}',
                    subject=f'node-{n}',
                    extensions={'fabricgroupid': fabric},
                    data={'revision': n},
                )
    while await bus.router.match_pending():
        pass

    bus.dispatch.fabric = 'east'
    for _ in range(20):
        row = await bus.router.claim()
        assert row['target']['delivery_fabric'] == 'east'
    assert await bus.router.claim() is None
    bus.dispatch.fabric = 'west'
    west = await bus.router.claim()
    assert west and west['target']['delivery_fabric'] == 'west'


async def test_one_organization_rule_routes_all_1000_tenants(bus):
    from marie.events.publish import emit
    from marie.events.targets import SchedulerTargetDispatcher

    tenants = [str(uuid4()) for _ in range(999)] + [bus.tenant]
    await bus.pool.execute(
        """INSERT INTO marie_runtime.tenant(id,name,slug,organization_id)
           SELECT id,'Customer',id::text,$1 FROM unnest($2::uuid[]) ids(id)""",
        bus.org,
        tenants[:-1],
    )
    other_org, other_tenant = str(uuid4()), str(uuid4())
    await bus.pool.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES ($1,'Other','other',$1)",
        other_org,
    )
    await bus.pool.execute(
        "INSERT INTO marie_runtime.tenant(id,name,slug,organization_id) VALUES ($1,'Other','other',$2)",
        other_tenant,
        other_org,
    )
    # Size the publish bucket for this burst so the test measures subscription fanout.
    await bus.pool.execute(
        'INSERT INTO marie_scheduler.event_bus_quota(organization_id,burst_size,tokens) VALUES ($1,1000,1000)',
        bus.org,
    )
    dispatcher = SchedulerTargetDispatcher(None, bus.pool)
    router = EventRouter(bus.pool, dispatcher)
    target = await dispatcher.provision(
        'one', {'type': 'log'}, organization_id=bus.org, tenant_id=None
    )
    rule = await router.save_rule(bus.org, None, bus.body)
    assert rule['scope'] == 'organization'
    occurrence = dict(type='test.updated', subject='same', data={'revision': 1})
    async with bus.pool.acquire() as conn, conn.transaction():
        for tenant in tenants:
            await emit(
                conn,
                organization_id=bus.org,
                tenant_id=tenant,
                source='/native/reviews',
                id=tenant,
                **occurrence,
            )
        await emit(
            conn,
            organization_id=other_org,
            tenant_id=other_tenant,
            source='/native/other',
            id='foreign',
            **occurrence,
        )
    while await router.match_pending():
        pass
    rows = await bus.pool.fetch(
        """SELECT organization_id::text,tenant_id::text,target->>'binding_id'
           FROM marie_scheduler.event_delivery"""
    )
    assert len(rows) == 1000
    assert set(rows) == {(bus.org, tenant, target['id']) for tenant in tenants}
    assert await router.list_rules(other_org, None) == []
    assert await router.deliveries(other_org, None) == []
    with pytest.raises(LookupError):
        await router.replay(
            other_org, None, rule['id'], {'dry_run': True, 'from': 0, 'to': 2000}
        )
    # Identical subjects from two tenants have independent delivery lanes.
    first, second = await router.claim(), await router.claim()
    assert first['tenant_id'] != second['tenant_id']
    await router._finish(first, error=PermanentDeliveryError())
    with pytest.raises(LookupError):
        await router.redrive(other_org, None, first['id'])
    with pytest.raises(LookupError):
        await router.skip(bus.org, first['tenant_id'], first['id'])
    await router.redrive(bus.org, None, first['id'])
    await router.deliver(second)


async def test_organization_replay_and_live_routing_pin_the_revision_tenant_filter(
    bus, monkeypatch
):
    from marie.events import routing
    from marie.events.publish import emit

    monkeypatch.setattr(routing, '_BATCH', 1)
    other = str(uuid4())
    await bus.pool.execute(
        "INSERT INTO marie_runtime.tenant(id,name,slug,organization_id) VALUES ($1,'Other','other',$2)",
        other,
        bus.org,
    )
    body = {**bus.body, 'tenant_filter': bus.tenant}
    rule = await bus.router.save_rule(bus.org, None, body)
    renamed = await bus.router.save_rule(
        bus.org, None, {**bus.body, 'name': 'renamed'}, rule['id']
    )
    assert renamed['tenant_filter'] == bus.tenant
    await bus.publish(1)
    await bus.publish(2)
    replay = await bus.router.replay(
        bus.org, None, rule['id'], {'from': 0, 'to': 100, 'request_id': 'r'}
    )
    assert replay['status'] == 'running'
    await bus.router.save_rule(
        bus.org, None, {**body, 'tenant_filter': other}, rule['id']
    )
    await bus.publish(3)
    async with bus.pool.acquire() as conn:
        await emit(
            conn,
            organization_id=bus.org,
            tenant_id=other,
            source='/native/other',
            type='test.updated',
            id='four',
            data={'revision': 4},
        )
    while await bus.router._advance_replay():
        pass
    while await bus.router.match_pending():
        pass
    rows = await bus.router.deliveries(bus.org, None)
    assert sorted((r['input'], r['run_scope'] == 'live') for r in rows) == [
        (1, False),
        (1, True),
        (2, False),
        (2, True),
        (4, True),
    ]
    with pytest.raises(LookupError):
        await bus.router.get_rule(bus.org, bus.tenant, rule['id'])
    with pytest.raises(LookupError):
        await bus.router.save_rule(
            bus.org, None, {**body, 'tenant_filter': str(uuid4())}
        )


async def test_old_matcher_and_worker_cannot_consume_organization_rule_work(bus):
    rule = await bus.router.save_rule(bus.org, None, bus.body)
    position = await bus.publish(1)
    async with bus.pool.acquire() as conn:
        with pytest.raises(psycopg.errors.FeatureNotSupported, match='organization'):
            async with conn.transaction():
                await conn.execute("SET LOCAL marie.scoped_event_worker = 'on'")
                await conn.execute(
                    'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=$1',
                    position,
                )
    assert await bus.router.match_pending() == 1
    [delivery] = await bus.router.deliveries(bus.org, None, rule['id'])
    with pytest.raises(psycopg.errors.FeatureNotSupported, match='organization'):
        await bus.pool.execute(
            "UPDATE marie_scheduler.event_delivery SET status='in_flight' WHERE id=$1",
            delivery['id'],
        )
    await bus.router.deliver(await bus.router.claim())
    assert (await bus.router.delivery_detail(bus.org, None, delivery['id']))[
        'status'
    ] == 'succeeded'


async def test_organization_only_delivery_survives_archive_and_replay(bus):
    from marie.events.publish import emit

    owner = dict(scope='ORGANIZATION', organization_id=bus.org)
    occurrence = dict(
        source='/native/organization',
        type='test.updated',
        id='one',
        data={'revision': 1},
    )
    rule = await bus.router.save_rule(bus.org, None, bus.body)
    await bus.router.save_rule(bus.org, None, {**bus.body, 'tenant_filter': bus.tenant})
    async with bus.pool.acquire() as conn:
        published = await emit(conn, **owner, **occurrence)
    await bus.router.match_pending()
    delivery = await bus.router.claim()
    assert delivery['scope'] == 'ORGANIZATION'
    assert delivery['organization_id'] == bus.org and delivery['tenant_id'] is None
    assert delivery['rule_id'] == rule['id']
    await bus.router._finish(delivery, error=TimeoutError())
    await bus.pool.execute(
        "UPDATE marie_scheduler.event_delivery SET next_attempt_at=now() WHERE id=$1",
        delivery['id'],
    )
    retry = await bus.router.claim()
    assert retry['id'] == delivery['id'] and retry['attempts'] == 2
    await bus.router.deliver(retry)
    assert await bus.router.claim() is None
    assert (
        await bus.pool.fetchval(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 hour',10)"
        )
        == 1
    )
    async with bus.pool.acquire() as conn:
        duplicate = await emit(conn, **owner, **occurrence)
    assert duplicate['event_id'] == published['event_id']
    replay = await bus.router.replay(
        bus.org, None, rule['id'], {'from': 0, 'to': 100, 'request_id': 'archive'}
    )
    assert replay['created_deliveries'] == 1
    replayed = await bus.router.claim()
    assert (replayed['scope'], replayed['organization_id'], replayed['tenant_id']) == (
        'ORGANIZATION',
        bus.org,
        None,
    )


async def test_organization_edit_keeps_legacy_workspace_and_tenant_restrictions(bus):
    workspace = str(uuid4())
    legacy = await legacy_workspace_rule(bus, bus.body, workspace)
    edited = await bus.router.save_rule(
        bus.org,
        None,
        {**bus.body, 'name': 'edited', 'scope': 'organization'},
        legacy['id'],
    )
    assert edited['tenant_filter'] == bus.tenant and edited['workspace_id'] == workspace
    with pytest.raises(ValueError):
        await bus.router.save_rule(
            bus.org, None, {**bus.body, 'tenant_filter': None}, legacy['id']
        )
    await bus.publish(1, workspace=workspace)
    await bus.publish(2)
    while await bus.router.match_pending():
        pass
    [delivery] = await bus.router.deliveries(bus.org, None, legacy['id'])
    assert delivery['workspace_id'] == workspace


async def test_pre_upgrade_dispatcher_cannot_exhaust_pinned_legacy_delivery(bus):
    from marie.events.targets import SchedulerTargetDispatcher

    dispatcher = SchedulerTargetDispatcher(None, bus.pool)
    router = EventRouter(bus.pool, dispatcher)
    await dispatcher.provision(
        'one', {'type': 'log'}, organization_id=bus.org, tenant_id=bus.tenant
    )
    await router.save_rule(bus.org, bus.tenant, bus.body)
    await bus.publish(1)
    await router.match_pending()
    [row] = await router.deliveries(bus.org, bus.tenant)
    with pytest.raises(psycopg.errors.FeatureNotSupported):
        await bus.pool.execute(
            "UPDATE marie_scheduler.event_delivery SET status='dead' WHERE id=$1",
            row['id'],
        )
    await router.deliver(await router.claim())
    assert (await router.delivery_detail(bus.org, bus.tenant, row['id']))[
        'status'
    ] == 'succeeded'


async def test_tenant_grant_creates_organization_rule_with_fixed_delegation(bus):
    saved = await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    assert (saved['scope'], saved['tenant_id'], saved['tenant_filter']) == (
        'organization',
        None,
        bus.tenant,
    )
    assert await bus.router.get_rule(bus.org, bus.tenant, saved['id']) == saved
    with pytest.raises(ValueError):
        await bus.router.save_rule(
            bus.org, bus.tenant, {**bus.body, 'tenant_filter': None}, saved['id']
        )
    with pytest.raises(ValueError):
        await bus.router.save_rule(bus.org, bus.tenant, bus.body, workspace_id=uuid4())
    with pytest.raises(ValueError):
        await bus.router.save_rule(bus.org, None, bus.body, workspace_id=uuid4())


async def test_admitted_occurrence_can_reach_organization_target_after_tenant_suspension(
    bus,
):
    from marie.events.targets import SchedulerTargetDispatcher

    dispatcher = SchedulerTargetDispatcher(None, bus.pool)
    router = EventRouter(bus.pool, dispatcher)
    await dispatcher.provision(
        'one', {'type': 'log'}, organization_id=bus.org, tenant_id=None
    )
    shared = await router.save_rule(bus.org, None, bus.body)
    await dispatcher.provision(
        'private', {'type': 'log'}, organization_id=bus.org, tenant_id=bus.tenant
    )
    private = await router.save_rule(
        bus.org,
        None,
        {
            **bus.body,
            'tenant_filter': bus.tenant,
            'targets': [{**bus.body['targets'][0], 'binding': 'private'}],
        },
    )
    await bus.publish(1)
    await bus.pool.execute(
        "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=$1", bus.tenant
    )
    await router.match_pending()
    delivery = await router.claim()
    assert delivery and delivery['rule_id'] == shared['id']
    assert delivery['tenant_id'] == bus.tenant
    await router.deliver(delivery)
    assert (await router.delivery_detail(bus.org, None, delivery['id']))[
        'status'
    ] == 'succeeded'
    assert await router.claim() is None
    [blocked] = await router.deliveries(bus.org, None, private['id'])
    assert blocked['status'] == 'pending' and blocked['retry_deadline'] is None


async def test_replay_stops_if_its_organization_is_removed(bus, monkeypatch):
    from marie.events import routing

    monkeypatch.setattr(routing, '_BATCH', 1)
    rule = await bus.router.save_rule(bus.org, None, bus.body)
    await bus.publish(1)
    await bus.publish(2)
    replay = await bus.router.replay(
        bus.org, None, rule['id'], {'from': 0, 'to': 100, 'request_id': 'r'}
    )
    await bus.pool.execute(
        'DELETE FROM marie_runtime.organization WHERE id=$1', bus.org
    )
    assert not await bus.router._advance_replay(replay['id'])
    with pytest.raises(LookupError):
        await bus.router.replay(
            bus.org, None, rule['id'], {'from': 0, 'to': 100, 'dry_run': True}
        )
