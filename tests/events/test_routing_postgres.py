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

from marie.events.routing import EventRouter, PermanentDeliveryError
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
async def bus():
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
        ]:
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


async def test_independent_fanout_and_workspace_boundary(bus):
    ws = str(uuid4())
    body = {
        **bus.body,
        'targets': [bus.body['targets'][0], {**bus.body['targets'][0], 'id': 'other'}],
    }
    rule = await bus.router.save_rule(bus.org, bus.tenant, body, workspace_id=ws)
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


async def test_worker_recovers_with_notifications_disabled(bus):
    rule = await bus.router.save_rule(bus.org, bus.tenant, bus.body)
    task = asyncio.create_task(bus.router.run())
    try:
        await bus.publish(7)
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
