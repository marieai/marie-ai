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
    DELIVERY_LOOKUP,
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
        await pool.execute("CREATE SCHEMA marie_scheduler; CREATE SCHEMA marie_runtime")
        for migration in [
            '046_hitl_tables.sql',
            '051_sensor_enums.sql',
            '052_sensor_tables.sql',
            '053_event_log.sql',
            '054_notify_sensor_event.sql',
            '093_runtime_registry.sql',
            '102_shared_platform_registry.sql',
            '102_shared_runtime_identity.sql',
            '106_event_bus.sql',
            '107_event_routing.sql',
            '109_event_access.sql',
            '110_event_target_registry.sql',
            '111_event_source_registry.sql',
            '113_event_scope.sql',
            '148_event_operations.sql',
            '151_blackboard_target.sql',
        ]:
            if hasattr(request, 'param') and int(migration[:3]) > request.param:
                continue
            await pool.execute(
                (schema / migration).read_text().replace('{schema}', 'marie_scheduler')
            )
        org = str(uuid4())
        await pool.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES ($1,'Org','org',$1)",
            org,
        )
        dispatch = Probe()
        router = EventRouter(pool, dispatch, poll_seconds=0.01)

        async def publish(revision, *, subject='one'):
            event = {
                'specversion': '1.0',
                'source': 'https://example.test/events',
                'id': str(uuid4()),
                'type': 'test.updated',
                'subject': subject,
                'data': {'revision': revision},
            }
            return await pool.fetchval(
                'SELECT event_log_id FROM marie_scheduler.event_bus_publish($1,$2)',
                org,
                Jsonb(event),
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


async def test_delivery_lookup_uses_event_position_in_live_and_archived_history(bus):
    await bus.router.save_rule(bus.org, bus.body)
    await bus.publish(7)
    await bus.router.match_pending()
    delivery = await bus.router.claim()
    await bus.router._finish(delivery, receipt={'accepted': True})
    # Give both history tables enough unrelated rows to exercise the production plan.
    await bus.pool.execute(
        """
        INSERT INTO marie_scheduler.event_log(bus,source,payload)
        SELECT 'default','/history','{}'::jsonb FROM generate_series(1,512);
        WITH receipts AS (
            INSERT INTO marie_scheduler.event_bus_receipt(source,ce_id,event_id,event_log_id)
            SELECT '/archive',n::text,gen_random_uuid(),-n FROM generate_series(1,512) n
            RETURNING event_log_id,event_id,source
        ) INSERT INTO marie_scheduler.event_log_archive(event_log_id,event_id,source,received_at,payload)
          SELECT event_log_id,event_id,source,now(),'{}'::jsonb FROM receipts;
        ANALYZE marie_scheduler.event_log;
        ANALYZE marie_scheduler.event_log_archive;
    """
    )

    query = f"""SELECT hydrated.event,hydrated.target FROM marie_scheduler.event_delivery d
                CROSS JOIN {DELIVERY_LOOKUP} WHERE d.id=$1"""
    for archived in (False, True):
        if archived:
            assert (
                await bus.pool.fetchval(
                    "SELECT marie_scheduler.event_bus_archive(now()+interval '1 hour',10)"
                )
                == 1
            )
        assert await bus.pool.fetchrow(query, delivery['id']) == (
            delivery['event'],
            delivery['target'],
        )
        explain = await bus.pool.fetchval(
            'EXPLAIN (ANALYZE,FORMAT JSON) ' + query, delivery['id']
        )
        nodes = [explain[0]['Plan']]
        history = {}
        while nodes:
            node = nodes.pop()
            nodes.extend(node.get('Plans', ()))
            if node.get('Relation Name') in ('event_log', 'event_log_archive'):
                assert 'event_log_id' in node.get('Index Cond', ''), node
                history[node['Relation Name']] = (
                    node['Actual Rows'] * node['Actual Loops']
                )
        assert history == {
            'event_log': int(not archived),
            'event_log_archive': int(archived),
        }


async def test_delivery_hydrates_canonical_event_and_pinned_target(bus):
    rule = await bus.router.save_rule(bus.org, bus.body)
    position = await bus.publish(7)
    await bus.router.match_pending()
    columns = await bus.pool.fetch(
        """SELECT column_name FROM information_schema.columns
           WHERE table_schema='marie_scheduler' AND table_name='event_delivery'
             AND column_name IN ('event','target')"""
    )
    assert columns == []
    await bus.router.save_rule(
        bus.org,
        {**bus.body, 'targets': [{**bus.body['targets'][0], 'binding': 'changed'}]},
        rule_id=rule['id'],
    )
    first = await bus.router.claim()
    assert first['event_log_id'] == position
    assert first['event']['data']['revision'] == first['input'] == 7
    assert first['target']['binding'] == 'one'
    assert first['revision'] == 1
    await bus.pool.execute(
        "UPDATE marie_scheduler.event_delivery SET lease_until=now()-interval '1 minute' WHERE id=$1",
        first['id'],
    )
    recovered = await bus.router.claim()
    assert recovered['event'] == first['event']
    assert recovered['target'] == first['target']
    await bus.router._finish(recovered, receipt={'accepted': True})
    assert (
        await bus.pool.fetchval(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 hour',100)"
        )
        == 1
    )
    assert not await bus.pool.fetchval(
        'SELECT EXISTS (SELECT FROM marie_scheduler.event_log WHERE event_log_id=$1)',
        position,
    )
    assert (
        await bus.pool.fetchval(
            'SELECT payload FROM marie_scheduler.event_log_archive WHERE event_log_id=$1',
            position,
        )
        == first['event']
    )
    detail = await bus.router.delivery_detail(bus.org, first['id'])
    assert detail['event'] == first['event']
    assert detail['target'] == first['target']
    replay = await bus.router.replay(
        bus.org,
        rule['id'],
        {'from': position, 'to': position, 'request_id': 'archived-delivery'},
    )
    assert replay['created_deliveries'] == 1
    replayed = await bus.router.claim()
    assert replayed['event'] == first['event']
    assert replayed['revision'] == 2
    assert replayed['target']['binding'] == 'changed'
    assert (await bus.router.delivery_detail(bus.org, first['id']))['target'] == first[
        'target'
    ]


@pytest.mark.parametrize(
    'column,value',
    [
        ('event_id', str(uuid4())),
        ('event_log_id', -1),
        ('organization_id', str(uuid4())),
        ('revision', 99),
        ('target_id', 'missing'),
    ],
)
async def test_delivery_rejects_invalid_canonical_references(bus, column, value):
    await bus.router.save_rule(bus.org, bus.body)
    await bus.publish(7)
    await bus.router.match_pending()
    row = await bus.router.claim()
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await bus.pool.execute(
            f'UPDATE marie_scheduler.event_delivery SET {column}=$1 WHERE id=$2',
            value,
            row['id'],
        )
    assert (await bus.router.delivery_detail(bus.org, row['id']))['target'] == row[
        'target'
    ]


async def test_concurrent_dag_phase_retries_keep_publication_rule_revision(bus):
    for name in ('007_dag.sql', '115_job_event_scope.sql'):
        await bus.pool.execute(
            (bus.schema / name).read_text().replace('{schema}', 'marie_scheduler')
        )
    dag = uuid4()
    await bus.pool.execute(
        "INSERT INTO marie_scheduler.dag(id,name,event_organization_id) VALUES ($1,'check',$2)",
        dag,
        bus.org,
    )
    definition = {
        'name': 'phase',
        'pattern': {'type': ['check.started']},
        'targets': [{'type': 'log', 'binding': 'one', 'id': 'review'}],
    }
    rule = await bus.router.save_rule(bus.org, definition)
    phase = "SELECT marie_scheduler.event_bus_publish_dag_phase($1,'started')"
    async with bus.pool.acquire() as first, first.transaction():
        await first.execute(phase, dag)
        edit = asyncio.create_task(
            bus.router.save_rule(bus.org, {**definition, 'enabled': False}, rule['id'])
        )
        retries = [asyncio.create_task(bus.pool.execute(phase, dag)) for _ in range(3)]
        async with asyncio.timeout(5):
            while (
                await first.fetchval(
                    """SELECT count(*) FROM pg_locks WHERE NOT granted AND locktype='advisory'
                   AND database=(SELECT oid FROM pg_database WHERE datname=current_database())"""
                )
                < len(retries) + 1
            ):
                await asyncio.sleep(0.01)
    await asyncio.gather(edit, *retries)
    await bus.router.match_pending()
    revisions = await bus.pool.fetch(
        """SELECT d.revision FROM marie_scheduler.event_bus_receipt r
           LEFT JOIN marie_scheduler.event_delivery d USING(event_log_id)
           WHERE r.organization_id=$1 AND r.ce_id=$2""",
        bus.org,
        f'{dag}/started',
    )
    assert revisions == [(1,)]


async def test_toast_publishes_in_transaction_and_only_worker_delivers(bus):
    from marie.messaging import Toast

    await bus.router.save_rule(bus.org, bus.body)
    occurrence = dict(
        organization_id=bus.org,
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
    rule = await bus.router.save_rule(bus.org, bus.body)
    first = await bus.publish(1)
    await bus.router.set_rule_enabled(bus.org, rule['id'], False)
    await bus.publish(2)
    await bus.router.set_rule_enabled(bus.org, rule['id'], True)
    last = await bus.publish(3)
    assert (
        sum(
            await asyncio.gather(bus.router.match_pending(), bus.router.match_pending())
        )
        == 4
    )
    rows = await bus.router.deliveries(bus.org)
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
    assert len(await bus.router.deliveries(bus.org, dead_only=True)) == 1
    await bus.router.redrive(bus.org, c['id'])
    redrive = await bus.router.claim()
    assert redrive['id'] == c['id'] and redrive['attempts'] == 1
    await bus.router.deliver(redrive)
    succeeded = await bus.router.deliveries(bus.org)
    assert len(succeeded) == 2 and {
        r['receipt']['admission_id'] for r in succeeded
    } == {r['admission_id'] for r in bus.dispatch.seen.values()}
    assert all(len(r['attempt_history']) == 2 for r in succeeded)
    req = {'from': first, 'to': last, 'request_id': 'replay-1'}
    replay = await bus.router.replay(bus.org, rule['id'], req)
    assert (replay['matched'], replay['created_deliveries']) == (3, 3)
    assert (await bus.router.replay(bus.org, rule['id'], req))['id'] == replay['id']
    assert (await bus.router.get_replay(bus.org, replay['id']))['id'] == replay['id']
    assert (
        await bus.router.replay(
            bus.org,
            rule['id'],
            {**req, 'request_id': 'gaps', 'dedupe_against_original': True},
        )
    )['created_deliveries'] == 1
    with pytest.raises(ValueError):
        await bus.router.replay(bus.org, rule['id'], {**req, 'to': last + 1})


async def test_independent_fanout_and_organization_boundary(bus):
    body = {
        **bus.body,
        'targets': [bus.body['targets'][0], {**bus.body['targets'][0], 'id': 'other'}],
    }
    rule = await bus.router.save_rule(bus.org, body)
    await bus.publish(1)
    await bus.publish(2)
    await bus.router.match_pending()
    rows = await bus.router.deliveries(bus.org)
    assert len(rows) == 4
    a, b = await bus.router.claim(), await bus.router.claim()
    assert a['target_id'] != b['target_id'] and a['input'] == b['input'] == 1
    await bus.router._finish(a, error=PermanentDeliveryError())
    await bus.router.deliver(b)
    c = await bus.router.claim()
    assert c['target_id'] == b['target_id'] and c['input'] == 2
    assert await bus.router.claim() is None
    await bus.router.skip(bus.org, a['id'])
    assert (await bus.router.claim())['target_id'] == a['target_id']
    with pytest.raises(LookupError):
        await bus.router.get_rule(str(uuid4()), rule['id'])
    dry = await bus.router.replay(
        bus.org, rule['id'], {'from': 0, 'to': 100, 'dry_run': True}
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
                'SELECT event_log_id FROM marie_scheduler.event_bus_publish($1,$2)',
                bus.org,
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
        {**bus.body, 'pattern': {'data': {'revision': [{'numeric': ['=', precise]}]}}},
    )
    monkeypatch.setattr(routing, '_BATCH', 2)
    replay = await bus.router.replay(
        bus.org,
        rule['id'],
        {'from': ids[0], 'to': ids[-1], 'request_id': 'first'},
    )
    assert replay['status'] == 'running' and replay['matched'] == 2
    await bus.router.save_rule(
        bus.org,
        {**bus.body, 'pattern': {'type': ['different']}},
        rule['id'],
    )
    # A replacement gateway resumes the same replay even after the rule was edited.
    replacement = EventRouter(bus.pool, bus.dispatch)
    while await replacement._advance_replay():
        pass
    end = await replacement.get_replay(bus.org, replay['id'])
    assert (
        end['status'] == 'completed'
        and end['matched'] == end['created_deliveries'] == 5
    )
    rows = await replacement.deliveries(bus.org)
    assert {r['input'] for r in rows} == {precise}
    claimed = await replacement.claim()
    assert claimed['event']['data']['revision'] == precise


async def test_retry_limits_redrive_audit_and_age(bus):
    target = {
        **bus.body['targets'][0],
        'retry': {'max_retries': 0, 'max_age_seconds': 5},
    }
    await bus.router.save_rule(bus.org, {**bus.body, 'targets': [target]})
    await bus.publish(1)
    await bus.router.match_pending()
    row = await bus.router.claim()
    await bus.router._finish(row, error=TimeoutError())
    [dead] = await bus.router.deliveries(bus.org, dead_only=True)
    assert dead['exhausted_limit'] == 'attempts' and dead['max_attempts'] == 1

    async def redrive():
        return await bus.router.redrive(
            bus.org,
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
    [dead] = await bus.router.deliveries(bus.org, dead_only=True)
    assert dead['exhausted_limit'] == 'age' and dead['total_attempts'] == 1
    assert len(dead['dispositions']) == 1
    assert dead['dispositions'][0]['actor'] == 'operator-a'
    with pytest.raises(ValueError, match='Conflicting'):
        await bus.router.skip(
            bus.org,
            dead['id'],
            operator='operator-a',
            request_id='approval-9',
        )


@pytest.mark.parametrize("fail_matching", [False, True])
async def test_worker_recovers_with_notifications_disabled(
    bus, monkeypatch, fail_matching
):
    rule = await bus.router.save_rule(bus.org, bus.body)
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
                rows = await bus.router.deliveries(bus.org, rule['id'])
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
    await bus.router.save_rule(bus.org, {**bus.body, 'targets': [target]})
    await bus.publish(1)
    await bus.router.match_pending()
    other = Probe()
    other.fabric = str(uuid4())
    assert await EventRouter(bus.pool, other).claim() is None
    accepted = await bus.router.claim()
    detail = await bus.router.delivery_detail(bus.org, accepted['id'])
    assert detail['attempts'] == 1 and 'lease_token' not in detail
    with pytest.raises(LookupError):
        await bus.router.delivery_detail(str(uuid4()), accepted['id'])


async def test_reapplying_migrations_preserves_pending_and_blocked_receipts(bus):
    await bus.router.save_rule(bus.org, bus.body)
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


async def test_ordered_successor_gets_its_retry_window_at_first_claim(bus):
    target = {**bus.body['targets'][0], 'retry': {'max_age_seconds': 1}}
    await bus.router.save_rule(bus.org, {**bus.body, 'targets': [target]})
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
        await bus.router.deliveries(bus.org),
        key=lambda d: d['event_log_id'],
    )
    assert (head['status'], head['exhausted_limit']) == ('dead', 'age')
    assert (successor['status'], successor['retry_deadline']) == ('pending', None)
    await bus.router.skip(bus.org, head['id'])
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
    org_rule = await bus.router.save_rule(bus.org, bus.body)
    other_org = str(uuid4())
    await bus.pool.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES ($1,'Other','other',$1)",
        other_org,
    )
    other_rule = await bus.router.save_rule(other_org, bus.body)
    occurrence = dict(
        source='urn:marie:cluster:test',
        type='test.updated',
        id='one',
        subject='node',
        extensions={'fabricgroupid': 'east'},
        data={'revision': 1},
    )
    async with bus.pool.acquire() as conn:
        accepted, organization = (
            await emit(conn, scope='PLATFORM', **occurrence),
            await emit(conn, organization_id=bus.org, **occurrence),
        )
        other = await emit(conn, organization_id=other_org, **occurrence)
        assert len({row['event_id'] for row in (accepted, organization, other)}) == 3
        await emit(
            conn, scope='PLATFORM', **{**occurrence, 'id': 'two', 'type': 'unmatched'}
        )

    assert [r['id'] for r in await bus.router.list_rules(bus.org)] == [org_rule['id']]
    with pytest.raises(LookupError):
        await bus.router.get_rule(bus.org, rule['id'])
    while await bus.router.match_pending():
        pass
    # Identical subjects and target IDs in different owners' rules use independent lanes.
    claimed = [await bus.router.claim() for _ in range(3)]
    assert {row['bus'] for row in claimed} == {'default'}
    other_delivery = next(row for row in claimed if row['organization_id'] == other_org)
    assert other_delivery['rule_id'] == other_rule['id']
    await bus.router.deliver(other_delivery)
    platform_delivery = next(row for row in claimed if row['scope'] == 'PLATFORM')
    assert platform_delivery['rule_id'] == rule['id']
    assert platform_delivery['organization_id'] is None
    [visible] = await bus.router.deliveries(bus.org)
    assert visible['scope'] == 'ORGANIZATION' and visible['rule_id'] == org_rule['id']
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
        == 3
    )
    assert await bus.pool.fetchrow(
        'SELECT scope,bus FROM marie_scheduler.event_bus_readable WHERE event_id=$1 AND archived',
        accepted['event_id'],
    ) == ('PLATFORM', 'default')
    replay = await bus.router.replay(
        other_org, other_rule['id'], {'from': 0, 'to': 100, 'request_id': 'only-other'}
    )
    assert replay['created_deliveries'] == 1
    replayed = await bus.router.claim()
    assert (replayed['organization_id'], replayed['event_id']) == (
        other_org,
        other['event_id'],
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
            "SELECT count(*) FROM marie_scheduler.event_bus_lookup($1,$2)",
            bus.org,
            accepted['event_id'],
        )


async def test_explicit_platform_scope_and_deployment_targets_only(bus):
    from marie.events.publish import emit

    async with bus.pool.acquire() as conn:
        for owner in (
            {},
            {'scope': 'PLATFORM', 'organization_id': bus.org},
            {'scope': 'OTHER'},
        ):
            with pytest.raises(ValueError):
                await emit(conn, **owner, source='/s', type='updated', id='one')
    with pytest.raises(ValueError):
        await PlatformSubscriptions(bus.pool, 'east').put(
            {'pattern': {}, 'targets': bus.body['targets']}, expected_revision=0
        )
    with pytest.raises(ValueError):
        await bus.router.save_rule(bus.org, {**bus.body, 'scope': 'PLATFORM'})


async def test_typed_publish_and_disabled_platform_subscription(bus):
    from marie.events.publish import publish_organization, publish_platform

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
        await publish_organization(conn, organization_id=bus.org, **event)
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
            WHERE e.bus='default' AND e.organization_id IS NULL AND p.match_shard <> marie_scheduler.event_match_shard(e)
        """
            )
            == 0
        )
    while await bus.router.match_pending():
        pass
    claimed = await bus.router.claim()
    assert claimed['event_id'] == platform['event_id']
    assert await bus.router.claim() is None


async def test_addressed_sensor_event_stays_off_the_bus(bus):
    position = await bus.pool.fetchval(
        "INSERT INTO marie_scheduler.event_log(source,payload,sensor_external_id) "
        "VALUES ('sensor','{}',gen_random_uuid()) RETURNING event_log_id"
    )
    assert await bus.pool.fetchrow(
        'SELECT bus,organization_id FROM marie_scheduler.event_log WHERE event_log_id=$1',
        position,
    ) == (None, None)
    assert not await bus.pool.fetchval(
        'SELECT EXISTS (SELECT FROM marie_scheduler.event_bus_readable WHERE event_log_id=$1)',
        position,
    )
    with pytest.raises(psycopg.errors.NoDataFound):
        await bus.pool.execute(
            'INSERT INTO marie_scheduler.event_bus_pending(event_log_id) VALUES ($1)',
            position,
        )
    assert await bus.router.match_pending() == 0


async def test_database_ownership_checks_and_platform_append_privilege(bus):
    bad_owners = [
        (None, bus.org, None),
        ('default', '00000000-0000-0000-0000-000000000000', None),
        ('default', None, uuid4()),
        ('other', None, None),
    ]
    async with bus.pool.acquire() as conn:
        for bus_name, org, sensor in bad_owners:
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(
                    """
                    INSERT INTO marie_scheduler.event_log(bus,source,payload,organization_id,sensor_external_id)
                    VALUES ($1,'/test','{}',$2,$3)
                """,
                    bus_name,
                    org,
                    sensor,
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
            "INSERT INTO marie_scheduler.event_rule(name) VALUES ('gateway.east.platform-notifications') RETURNING id"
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
        await bus.router.skip(bus.org, head['id'])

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


async def test_one_organization_rule_routes_1000_events_without_tenants(bus):
    from marie.events.publish import emit
    from marie.events.targets import SchedulerTargetDispatcher

    other_org = str(uuid4())
    await bus.pool.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES ($1,'Other','other',$1)",
        other_org,
    )
    # Size the publish bucket for this burst so the test measures subscription fanout.
    await bus.pool.execute(
        'INSERT INTO marie_scheduler.event_bus_quota(organization_id,burst_size,tokens) VALUES ($1,1000,1000)',
        bus.org,
    )
    dispatcher = SchedulerTargetDispatcher(None, bus.pool)
    router = EventRouter(bus.pool, dispatcher)
    target = await dispatcher.provision('one', {'type': 'log'}, organization_id=bus.org)
    rule = await router.save_rule(bus.org, bus.body)
    assert rule['scope'] == 'organization'
    occurrence = dict(type='test.updated', subject='same', data={'revision': 1})
    async with bus.pool.acquire() as conn, conn.transaction():
        for index in range(1000):
            await emit(
                conn,
                organization_id=bus.org,
                source='/native/reviews',
                id=str(index),
                **occurrence,
            )
        await emit(
            conn,
            organization_id=other_org,
            source='/native/other',
            id='foreign',
            **occurrence,
        )
    while await router.match_pending():
        pass
    rows = await bus.pool.fetch(
        """SELECT organization_id::text,target->>'binding_id'
           FROM marie_scheduler.event_delivery_readable"""
    )
    assert len(rows) == 1000
    assert set(rows) == {(bus.org, target['id'])}
    assert await router.list_rules(other_org) == []
    assert await router.deliveries(other_org) == []
    with pytest.raises(LookupError):
        await router.replay(
            other_org, rule['id'], {'dry_run': True, 'from': 0, 'to': 2000}
        )
    # Equal subjects on the same target share an ordering lane within the organization.
    first = await router.claim()
    assert await router.claim() is None
    await router._finish(first, error=PermanentDeliveryError())
    with pytest.raises(LookupError):
        await router.redrive(other_org, first['id'])
    await router.redrive(bus.org, first['id'])
    claimed = await router.claim()
    assert claimed['id'] == first['id']
    await router.deliver(claimed)


async def test_organization_only_delivery_survives_archive_and_replay(bus):
    from marie.events.publish import emit

    owner = dict(scope='ORGANIZATION', organization_id=bus.org)
    occurrence = dict(
        source='/native/organization',
        type='test.updated',
        id='one',
        data={'revision': 1},
    )
    rule = await bus.router.save_rule(bus.org, bus.body)
    async with bus.pool.acquire() as conn:
        published = await emit(conn, **owner, **occurrence)
    await bus.router.match_pending()
    delivery = await bus.router.claim()
    assert delivery['scope'] == 'ORGANIZATION'
    assert delivery['organization_id'] == bus.org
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
        bus.org, rule['id'], {'from': 0, 'to': 100, 'request_id': 'archive'}
    )
    assert replay['created_deliveries'] == 1
    replayed = await bus.router.claim()
    assert (replayed['scope'], replayed['organization_id']) == ('ORGANIZATION', bus.org)


@pytest.mark.parametrize('property', ['tenant_filter', 'tenant_id', 'workspace_id'])
async def test_rules_reject_unsupported_owner_properties(bus, property):
    with pytest.raises(ValueError, match='Unsupported rule property'):
        await bus.router.save_rule(bus.org, {**bus.body, property: str(uuid4())})


async def test_replay_stops_if_its_organization_is_removed(bus, monkeypatch):
    from marie.events import routing

    monkeypatch.setattr(routing, '_BATCH', 1)
    rule = await bus.router.save_rule(bus.org, bus.body)
    await bus.publish(1)
    await bus.publish(2)
    replay = await bus.router.replay(
        bus.org, rule['id'], {'from': 0, 'to': 100, 'request_id': 'r'}
    )
    await bus.pool.execute(
        'DELETE FROM marie_runtime.organization WHERE id=$1', bus.org
    )
    assert not await bus.router._advance_replay(replay['id'])
    with pytest.raises(LookupError):
        await bus.router.replay(
            bus.org, rule['id'], {'from': 0, 'to': 100, 'dry_run': True}
        )


async def test_router_records_idle_progress_and_http_success_code(bus):
    await bus.router.save_rule(bus.org, bus.body)
    await bus.publish(1)
    await bus.router.match_pending()
    row = await bus.router.claim()
    row['target']['type'] = 'http'
    await bus.router._finish(row, receipt={'status': 204})
    assert await bus.pool.fetchval(
        'SELECT target_code FROM marie_scheduler.event_delivery_attempt WHERE delivery_id=$1',
        row['id'],
    ) == '204'
    assert bus.router.last_success_at is None
    task = asyncio.create_task(bus.router.run())
    try:
        async with asyncio.timeout(5):
            while bus.router.last_success_at is None:
                await asyncio.sleep(0.01)
    finally:
        bus.router.stop()
        await task
    assert bus.router.last_success_at > 0


@pytest.mark.parametrize('scan', ['match_pending', 'match_private_boards'])
async def test_failed_scan_does_not_refresh_router_progress(bus, monkeypatch, scan):
    async def fail() -> int:
        bus.router.stop()
        raise RuntimeError('scan failed')

    bus.router.last_success_at = 123.0
    monkeypatch.setattr(bus.router, scan, fail)
    await bus.router.run()
    assert bus.router.last_success_at == 123.0


async def test_private_board_matching_is_atomic_and_never_enters_public_history(bus):
    router, pool = bus.router, bus.pool
    bus.dispatch.fabric = 'east'
    assert await router.match_private_boards() == 0
    await pool.execute("""
        CREATE SCHEMA marie_studio;
        CREATE TABLE marie_studio.agent_boards(
            id uuid PRIMARY KEY, state text, board jsonb, next_check timestamptz, updated_at timestamptz
        )""")
    board_id = str(uuid4())
    a, b, c = ['participant:' + name for name in 'abc']

    def post(sequence, author, key=None):
        ident = str(uuid4())
        kind = 'fact' if key else 'note'
        return dict(
            id=ident,
            sequence=sequence,
            author=author,
            kind=kind,
            key=key,
            body='private',
            event=dict(
                specversion='1.0',
                source='urn:marie:blackboard:' + board_id,
                id=ident,
                type='marie.blackboard.' + kind,
                data={'key': key} if key else {},
            ),
        )

    entries = [
        post(1, a, 'slot'),
        post(2, b, 'ready'),
        post(3, c, 'unused'),
        post(4, a),
        dict(sequence=5, author='operator', kind='note', body='private'),
    ]
    board = dict(
        deadline=4102444800000,
        routing=dict(through=0, recipients={}),
        config=dict(
            protocol='events',
            groupId='east',
            participants=[
                dict(id='a', start=True, facts=['ready', 'slot'], notes=False),
                dict(id='b', start=True, facts=['slot', 'slot'], notes=True),
                dict(id='c', start=False, facts='*', notes=False),
            ],
        ),
        entries=entries,
    )
    await pool.execute(
        """INSERT INTO marie_studio.agent_boards VALUES ($1,'open',$2,now()+interval '30 minutes',now())""",
        board_id,
        Jsonb(board),
    )
    other = EventRouter(pool, SimpleNamespace(fabric='west'))
    assert await other.match_private_boards() == 0
    for state in ('paused', 'cancelled', 'completed', 'expired', 'failed'):
        await pool.execute('UPDATE marie_studio.agent_boards SET state=$1', state)
        assert await router.match_private_boards() == 0
    await pool.execute("UPDATE marie_studio.agent_boards SET state='open'")
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute('SELECT id FROM marie_studio.agent_boards FOR UPDATE')
        assert await router.match_private_boards() == 0
    # A transaction interrupted while persisting the receipt remains retryable.
    await pool.execute(
        "ALTER TABLE marie_studio.agent_boards ADD CONSTRAINT interrupt "
        "CHECK (board#>>'{routing,through}' = '0')"
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        await router.match_private_boards()
    assert (
        await pool.fetchval("SELECT board->'routing' FROM marie_studio.agent_boards")
        == board['routing']
    )
    await pool.execute(
        "ALTER TABLE marie_studio.agent_boards DROP CONSTRAINT interrupt"
    )
    other.dispatch.fabric = 'east'
    assert (
        sum(
            await asyncio.gather(
                router.match_private_boards(), other.match_private_boards()
            )
        )
        == 1
    )
    assert await router.match_private_boards() == 0

    async def receipt():
        return await pool.fetchval(
            "SELECT board->'routing' FROM marie_studio.agent_boards"
        )

    expected = {
        entries[0]['id']: [b, c],
        entries[1]['id']: [a, c],
        entries[2]['id']: [],
        entries[3]['id']: [b],
    }
    assert await receipt() == dict(through=5, recipients=expected)
    assert await pool.fetchval(
        'SELECT next_check <= now() FROM marie_studio.agent_boards'
    )
    # A later post is matched by the normal run loop even without a public event.
    followup = post(6, a, 'slot')
    await pool.execute(
        "UPDATE marie_studio.agent_boards SET board=jsonb_insert(board,'{entries,5}',$1)",
        Jsonb(followup),
    )
    worker = asyncio.create_task(router.run())
    try:
        async with asyncio.timeout(5):
            while (await receipt())['through'] < 6:
                await asyncio.sleep(0.01)
    finally:
        router.stop()
        await worker
    expected[followup['id']] = [b, c]
    assert await receipt() == dict(through=6, recipients=expected)
    invalid = post(7, a, 'slot')
    invalid['event']['source'] = 'urn:marie:blackboard:' + str(uuid4())
    await pool.execute(
        "UPDATE marie_studio.agent_boards SET board=jsonb_insert(board,'{entries,6}',$1)",
        Jsonb(invalid),
    )
    assert await other.match_private_boards() == 1
    assert await receipt() == dict(through=6, recipients=expected, failed=True)
    assert await other.match_private_boards() == 0
    for table in ('event_log', 'event_bus_pending', 'event_delivery', 'event_rule'):
        assert not await pool.fetchval(f'SELECT count(*) FROM marie_scheduler.{table}')
