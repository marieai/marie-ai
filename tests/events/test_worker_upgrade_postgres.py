from __future__ import annotations

from pathlib import Path
from uuid import UUID

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.events.json_codec import loads
from marie.events.publish import emit
from marie.events.routing import EventRouter, PlatformSubscriptions
from marie.events.targets import SchedulerTargetDispatcher
from marie.messaging.native_handler import NativeToastHandler
from marie.messaging.worker_targets import WorkerMessagingTargets
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.conftest import SCHEMA

# Revision 111 (b6acd984) used these claim and finish statements. Keep this
# snapshot independent of the current router.
_CLAIM_111 = """
WITH due AS (
    SELECT d.id FROM marie_scheduler.event_delivery d
    WHERE d.status IN ('pending','retrying') AND d.next_attempt_at<=now()
    AND (d.target->>'delivery_fabric' IS NULL OR d.target->>'delivery_fabric'=$1::text)
    AND EXISTS (SELECT FROM marie_runtime.tenant t WHERE t.organization_id=d.organization_id
        AND t.id=d.tenant_id AND t.status='active')
    AND (SELECT count(*) FROM marie_scheduler.event_delivery busy WHERE busy.organization_id=d.organization_id
        AND busy.status='in_flight') < 20
    AND (d.order_key IS NULL OR NOT EXISTS (SELECT FROM marie_scheduler.event_delivery prior
        WHERE (prior.rule_id,prior.target_id,prior.bus,prior.organization_id,prior.tenant_id,prior.run_scope,prior.order_key)
            =(d.rule_id,d.target_id,d.bus,d.organization_id,d.tenant_id,d.run_scope,d.order_key)
        AND prior.event_log_id<d.event_log_id AND (prior.status IN ('pending','retrying','in_flight')
        OR (prior.status='dead' AND prior.block_on_dead))))
    ORDER BY d.next_attempt_at,d.event_log_id,d.id LIMIT 1 FOR UPDATE OF d SKIP LOCKED
) UPDATE marie_scheduler.event_delivery d SET status='in_flight',attempts=attempts+1,total_attempts=total_attempts+1,
    retry_started_at=COALESCE(d.retry_started_at,now()),
    lease_token=gen_random_uuid(),lease_until=now()+interval '2 minutes' FROM due
    WHERE d.id=due.id RETURNING to_jsonb(d)::text
"""
_FINISH_111 = """
UPDATE marie_scheduler.event_delivery SET status=CASE
    WHEN $3::text IS NULL THEN 'succeeded'
    WHEN $4 OR attempts>=max_attempts OR retry_deadline<=now() THEN 'dead' ELSE 'retrying' END,
    target_code=$7,exhausted_limit=CASE WHEN $3::text IS NULL OR $4 THEN NULL
       WHEN attempts>=max_attempts THEN 'attempts' WHEN retry_deadline<=now() THEN 'age' END,
    completed_at=CASE WHEN $3::text IS NULL THEN now() ELSE NULL END,
    receipt=COALESCE($5::jsonb,receipt),last_error=$3,lease_token=NULL,lease_until=NULL,
    next_attempt_at=now()+($6::float * interval '1 second')
    WHERE id=$1 AND status='in_flight' AND lease_token=$2 RETURNING status
"""


@pytest.mark.parametrize('event_database', [114], indirect=True)
async def test_upgrade_rejects_revision_111_workers_and_recovers_live_work(
    event_database: tuple[str, UUID, UUID], tmp_path: Path
) -> None:
    dsn, org, tenant = event_database
    cfg = conninfo_to_dict(dsn)
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(
            hostname=cfg['host'],
            port=cfg['port'],
            database=cfg['dbname'],
            username=cfg['user'],
            password='',
        ),
        row_factory=tuple_row,
        autocommit=True,
    )
    try:
        journal = tmp_path / 'events'
        targets = WorkerMessagingTargets(
            pool, {'native': NativeToastHandler(str(journal))}
        )
        dispatch = SchedulerTargetDispatcher(
            None, pool, fabric_group_id='east', messaging_targets=targets
        )
        router = EventRouter(pool, dispatch)
        scope = dict(organization_id=org, tenant_id=tenant)
        await dispatch.provision(
            'native', {'type': 'messaging', 'transport': 'native'}, **scope
        )
        body = {
            'pattern': {},
            'targets': [{'id': 'journal', 'type': 'messaging', 'binding': 'native'}],
        }
        await router.save_rule(org, tenant, {'name': 'tenant-audit', **body})
        await PlatformSubscriptions(pool, 'east').put(body, expected_revision=0)
        async with pool.acquire() as conn:
            await emit(
                conn, **scope, source='/upgrade', type='audit', id='completed', data={}
            )
        assert await router.match_pending() == 1
        completed = await router.claim()
        await router.deliver(completed)

        async with pool.acquire() as conn:
            for key in ['leased', 'queued']:
                await emit(
                    conn, **scope, source='/upgrade', type='audit', id=key, data={}
                )
        while await router.match_pending():
            pass
        async with pool.acquire() as conn, conn.transaction():
            lease = loads(await conn.fetchval(_CLAIM_111, 'east'))
            await conn.execute(
                'INSERT INTO marie_scheduler.event_delivery_attempt(delivery_id,number) VALUES ($1,$2)',
                lease['id'],
                lease['total_attempts'],
            )
        async with pool.acquire() as conn:
            platform = await emit(
                conn,
                scope='PLATFORM',
                extensions={'fabricgroupid': 'east'},
                source='/upgrade',
                type='audit',
                id='platform',
                data={},
            )

        migration = (
            (SCHEMA / '117_event_worker_fence.sql')
            .read_text()
            .replace('{schema}', 'marie_scheduler')
        )
        await pool.execute(migration)
        await pool.execute(migration)

        with pytest.raises(
            psycopg.errors.FeatureNotSupported, match='scoped event worker'
        ):
            await pool.fetchval(
                _FINISH_111,
                lease['id'],
                lease['lease_token'],
                None,
                False,
                Jsonb({'delivery_id': lease['id']}),
                1,
                None,
            )
        with pytest.raises(
            psycopg.errors.FeatureNotSupported, match='scoped event worker'
        ):
            await pool.fetchval(_CLAIM_111, 'east')

        # The 111 matcher finds no tenant rule for a platform event's NULL owners,
        # then drains its pending row with this unqualified-by-scope DELETE.
        with pytest.raises(
            psycopg.errors.FeatureNotSupported, match='scoped event worker'
        ):
            await pool.execute(
                'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=ANY($1::bigint[])',
                [platform['event_log_id']],
            )

        await pool.execute(
            "UPDATE marie_scheduler.event_delivery SET lease_until=now() WHERE id=$1",
            lease['id'],
        )
        assert await router.match_pending() == 1
        received = set()
        for _ in range(3):
            delivery = await router.claim()
            assert delivery
            await router.deliver(delivery)
            received.add(delivery['event']['id'])
        assert received == {'leased', 'queued', 'platform'}
        assert len(journal.read_text().splitlines()) == 4
        assert await pool.fetchrow(
            'SELECT status,total_attempts FROM marie_scheduler.event_delivery WHERE id=$1',
            completed['id'],
        ) == ('succeeded', 1)
        assert await pool.fetch(
            'SELECT outcome FROM marie_scheduler.event_delivery_attempt WHERE delivery_id=$1 ORDER BY number',
            lease['id'],
        ) == [('lease_expired',), ('succeeded',)]
        assert await router.claim() is None
    finally:
        await pool.close()
