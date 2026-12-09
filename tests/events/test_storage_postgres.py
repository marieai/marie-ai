from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import Connection
from psycopg.types.json import Jsonb

from tests.events.conftest import ORG, TENANT

EVENT = {
    'specversion': '1.0',
    'source': '/billing',
    'type': 'invoice',
    'id': 'external-44',
}


@pytest.fixture(scope='module')
def database(event_database: tuple[str, UUID, UUID]) -> str:
    return event_database[0]


def publish(
    conn: Connection, event: dict, org: UUID = ORG, tenant: UUID | None = TENANT
) -> tuple:
    return conn.execute(
        'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s,%s)',
        (org, tenant, Jsonb(event)),
    ).fetchone()


def test_receipt_compares_whole_envelope_and_preserves_accepted_form(
    database: str,
) -> None:
    with psycopg.connect(database) as conn:
        original = {**EVENT, 'subject': None, 'data': {'item': None, 'amount': 2}}
        accepted = publish(conn, original)
        retry = {
            **EVENT,
            'datacontenttype': 'application/json',
            'data': {'amount': 2.0, 'item': None},
        }
        assert accepted[0] == 'accepted'
        assert publish(conn, retry) == ('duplicate', *accepted[1:])
        assert publish(conn, {**retry, 'correlationid': 'other'})[0] == 'conflict'
        assert publish(conn, {**retry, 'data': {'amount': 2}})[0] == 'conflict'
        assert publish(conn, {**EVENT, 'source': '/other'})[0] == 'accepted'
        row = conn.execute(
            'SELECT payload, archived FROM marie_scheduler.event_bus_lookup(%s,%s,%s)',
            (ORG, TENANT, accepted[1]),
        ).fetchone()
        assert row == (
            {key: value for key, value in original.items() if key != 'subject'},
            False,
        )
        assert (
            conn.execute(
                'SELECT * FROM marie_scheduler.event_bus_lookup(%s,%s,%s)',
                (ORG, uuid4(), accepted[1]),
            ).fetchone()
            is None
        )
        data_less = {**EVENT, 'id': 'no-data'}
        accepted = publish(conn, data_less)
        assert publish(conn, {**data_less, 'datacontenttype': 'application/json'}) == (
            'duplicate',
            *accepted[1:],
        )


def test_scope_and_rollback(database: str) -> None:
    with psycopg.connect(database, autocommit=True) as conn:
        for scope in [(UUID(int=0), TENANT), (None, None), (uuid4(), TENANT)]:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                publish(conn, EVENT, *scope)
        with conn.transaction(force_rollback=True):
            conn.execute(
                "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=%s",
                (TENANT,),
            )
            with (
                pytest.raises(psycopg.errors.InsufficientPrivilege),
                conn.transaction(),
            ):
                publish(conn, EVENT)
        org_event = {**EVENT, 'id': 'org-only'}
        accepted = publish(conn, org_event, ORG, None)
        assert accepted[0] == 'accepted'
        assert publish(conn, org_event, ORG, None) == ('duplicate', *accepted[1:])
        original = {**EVENT, 'id': 'rolled-back'}
        with conn.transaction(force_rollback=True):
            old = publish(conn, original)
        new = publish(conn, original)
        assert new[0] == 'accepted' and new[1] != old[1]


def test_concurrent_repeats_and_reverse_batches(database: str) -> None:
    left = {**EVENT, 'id': 'concurrent-a', 'subject': 'subject-a'}
    right = {**EVENT, 'id': 'concurrent-b', 'subject': 'subject-b'}

    def batch(entries: list[dict]) -> dict[str, tuple]:
        with psycopg.connect(database) as conn:
            conn.execute(
                'SELECT marie_scheduler.event_bus_lock_entries(%s,%s,%s)',
                (ORG, TENANT, Jsonb(entries)),
            )
            return {entry['id']: publish(conn, entry) for entry in entries}

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(batch, [[left, right], [right, left]] * 8))
    for entry in (left, right):
        occurrences = [result[entry['id']] for result in results]
        assert [row[0] for row in occurrences].count('accepted') == 1
        assert {row[0] for row in occurrences} == {'accepted', 'duplicate'}
        assert len({row[1:] for row in occurrences}) == 1


def test_late_commit_retains_pending_work(database: str) -> None:
    with (
        psycopg.connect(database) as late,
        psycopg.connect(database, autocommit=True) as early,
    ):
        other_org, other_tenant = uuid4(), uuid4()
        early.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other','late-order',%s)",
            (other_org, uuid4()),
        )
        early.execute(
            "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Other','late-order')",
            (other_tenant, other_org),
        )
        first = publish(late, {**EVENT, 'id': 'late'})
        second = publish(
            early,
            {**EVENT, 'id': 'early', 'source': '/other-org/late-order'},
            other_org,
            other_tenant,
        )
        read = 'SELECT event_log_id FROM marie_scheduler.event_bus_pending WHERE event_log_id IN (%s,%s) ORDER BY event_log_id'
        ids = first[2], second[2]
        assert ids[0] < ids[1]
        assert early.execute(read, ids).fetchall() == [(ids[1],)]
        late.commit()
        assert early.execute(read, ids).fetchall() == [(ids[0],), (ids[1],)]


def test_archive_eligibility_and_legacy_retention(database: str) -> None:
    with psycopg.connect(database) as conn:
        accepted = publish(conn, {**EVENT, 'id': 'move-me'})
        conn.execute(
            "UPDATE marie_scheduler.event_log SET received_at=now()-interval '21 days' WHERE event_id=%s",
            (accepted[1],),
        )
        conn.execute(
            "INSERT INTO marie_scheduler.event_log(source,payload,received_at) VALUES ('legacy','{}',now()-interval '21 days')"
        )
        assert conn.execute(
            'SELECT marie_scheduler.cleanup_old_events(14)'
        ).fetchone() == (1,)
        # An older gateway may temporarily reinstall its unscoped age-only cleanup.
        assert (
            conn.execute(
                'DELETE FROM marie_scheduler.event_log WHERE event_id=%s',
                (accepted[1],),
            ).rowcount
            == 0
        )
        archive = (
            'SELECT marie_scheduler.event_bus_archive(now()-interval \'7 days\',10)'
        )
        assert conn.execute(archive).fetchone() == (0,)
        conn.execute(
            'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=%s',
            (accepted[2],),
        )
        rule = conn.execute(
            "INSERT INTO marie_scheduler.event_rule(organization_id,tenant_id,name) VALUES (%s,%s,'archive hold') RETURNING id",
            (ORG, TENANT),
        ).fetchone()[0]
        delivery = conn.execute(
            """INSERT INTO marie_scheduler.event_delivery
               (rule_id,revision,target_id,organization_id,tenant_id,bus,event_id,event_log_id,run_scope,block_on_dead,event,target,input,status)
               VALUES(%s,1,'sink',%s,%s,'default',%s,%s,'live',true,'{}','{}','{}','retrying') RETURNING id""",
            (rule, ORG, TENANT, accepted[1], accepted[2]),
        ).fetchone()[0]
        assert conn.execute(archive).fetchone() == (0,)
        conn.execute(
            "UPDATE marie_scheduler.event_delivery SET status='dead' WHERE id=%s",
            (delivery,),
        )
        assert conn.execute(archive).fetchone() == (0,)
        conn.execute(
            "UPDATE marie_scheduler.event_delivery SET status='skipped' WHERE id=%s",
            (delivery,),
        )
        with conn.transaction(force_rollback=True):
            assert conn.execute(archive).fetchone() == (1,)
        assert conn.execute(archive).fetchone() == (1,)
        assert conn.execute(archive).fetchone() == (0,)
        assert conn.execute(
            'SELECT event_log_id, archived FROM marie_scheduler.event_bus_lookup(%s,%s,%s)',
            (ORG, TENANT, accepted[1]),
        ).fetchall() == [(accepted[2], True)]
        assert publish(conn, {**EVENT, 'id': 'move-me'}) == ('duplicate', *accepted[1:])


def test_workspace_and_duplicate_when_bucket_empty(database: str) -> None:
    workspace = uuid4()
    event = {**EVENT, 'id': 'quota-and-workspace'}
    with psycopg.connect(database) as conn, conn.transaction(force_rollback=True):

        def publish_in_scope(ws: UUID) -> tuple:
            return conn.execute(
                'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s,%s,%s)',
                (ORG, TENANT, Jsonb(event), ws),
            ).fetchone()

        accepted = publish_in_scope(workspace)
        conn.execute(
            "UPDATE marie_scheduler.event_bus_quota SET tokens=0, refilled_at=now()+interval '1 hour' WHERE organization_id=%s",
            (ORG,),
        )
        assert publish_in_scope(workspace) == ('duplicate', *accepted[1:])
        assert publish_in_scope(uuid4())[0] == 'conflict'
        assert publish(conn, event)[0] == 'conflict'
        assert conn.execute(
            'SELECT workspace_id FROM marie_scheduler.event_bus_lookup(%s,%s,%s)',
            (ORG, TENANT, accepted[1]),
        ).fetchone() == (workspace,)
        with pytest.raises(psycopg.DatabaseError) as exc, conn.transaction():
            publish(conn, {**EVENT, 'id': 'over-budget'})
        assert exc.value.sqlstate == 'P0429'
        assert conn.execute(
            "SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE ce_id='over-budget'"
        ).fetchone() == (0,)
        conn.execute(
            "UPDATE marie_scheduler.event_bus_quota SET refilled_at=now()-interval '1 hour' WHERE organization_id=%s",
            (ORG,),
        )
        assert publish(conn, {**EVENT, 'id': 'over-budget'})[0] == 'accepted'


def test_notifications_include_no_event_content(database: str) -> None:
    with (
        psycopg.connect(database, autocommit=True) as listener,
        psycopg.connect(database) as writer,
    ):
        listener.execute('LISTEN event_bus')
        listener.execute('LISTEN sensor_event')
        with writer.transaction():
            for identity in ('notify-one', 'notify-two'):
                publish(writer, {**EVENT, 'id': identity})
        notifications = list(listener.notifies(timeout=0.2))
        assert [(n.channel, n.payload) for n in notifications] == [('event_bus', '{}')]
        with writer.transaction(force_rollback=True):
            publish(writer, {**EVENT, 'id': 'notify-rollback'})
        assert list(listener.notifies(timeout=0.1)) == []


def test_addressed_writers_allocate_position_after_the_sensor_lock(
    database: str,
) -> None:
    sensor = uuid4()
    insert = """INSERT INTO marie_scheduler.event_log(source,payload,sensor_external_id,sensor_type)
                VALUES ('webhook','{}',%s,'webhook'::marie_scheduler.sensor_type)
                RETURNING event_log_id"""
    with (
        psycopg.connect(database) as first,
        psycopg.connect(database, autocommit=True) as second,
    ):
        earlier = first.execute(insert, (sensor,)).fetchone()[0]
        second.execute("SET lock_timeout='150ms'")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            second.execute(insert, (sensor,))
        unrelated = second.execute(insert, (uuid4(),)).fetchone()[0]
        first.commit()
        later = second.execute(insert, (sensor,)).fetchone()[0]
        assert earlier < unrelated < later


async def test_existing_sensor_storage_writer_and_reader(database: str) -> None:
    from marie.sensors.state.psql_storage import PostgreSQLSensorStorage
    from marie.sensors.types import SensorType
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(database)
    try:
        storage = PostgreSQLSensorStorage(pool)
        external_id = str(uuid4())
        event_id = await storage.insert_event(
            source='webhook',
            sensor_type=SensorType.WEBHOOK,
            sensor_external_id=external_id,
            payload={'type': 'legacy'},
            routing_key='/legacy',
            event_key='provider-123',
        )
        rows = await storage.get_pending_events(sensor_external_id=external_id)
        assert [str(row['event_id']) for row in rows] == [event_id]
        assert rows[0]['payload'] == {'type': 'legacy'}
        assert rows[0]['bus'] is None
        assert all(row['bus'] is None for row in await storage.get_pending_events())
    finally:
        await pool.close()


def test_long_source_and_id_do_not_exceed_index_entry_size(database: str) -> None:
    generator = random.Random(42)
    source = 'https://events.example/' + generator.randbytes(6000).hex()
    event = {**EVENT, 'source': source, 'id': generator.randbytes(6000).hex()}
    with psycopg.connect(database) as conn:
        accepted = publish(conn, event)
        assert accepted[0] == 'accepted'
        assert publish(conn, event) == ('duplicate', *accepted[1:])
        assert conn.execute(
            'SELECT source FROM marie_scheduler.event_bus_lookup(%s,%s,%s)',
            (ORG, TENANT, accepted[1]),
        ).fetchone() == (source,)


def test_native_source_reused_within_organization_and_foreign_batch_rolled_back(
    database: str,
) -> None:
    with psycopg.connect(database) as conn:
        other_tenant = uuid4()
        conn.execute(
            "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Other','global-owner')",
            (other_tenant, ORG),
        )
        event = {**EVENT, 'source': '/owner-boundary'}
        accepted = publish(conn, event)
        assert publish(conn, event, ORG, other_tenant)[0] == 'accepted'
        foreign_org, foreign_tenant = uuid4(), uuid4()
        conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Foreign',%s,%s)",
            (foreign_org, str(foreign_org), uuid4()),
        )
        conn.execute(
            "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Foreign',%s)",
            (foreign_tenant, foreign_org, str(foreign_tenant)),
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            publish(conn, event, foreign_org, foreign_tenant)
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(
                'SELECT marie_scheduler.event_bus_lock_entries(%s,%s,%s)',
                (
                    foreign_org,
                    foreign_tenant,
                    Jsonb([{'source': '/rollback-test'}, event]),
                ),
            )
        assert conn.execute(
            "SELECT count(*) FROM marie_scheduler.event_bus_source WHERE source='/rollback-test'"
        ).fetchone() == (0,)
        assert publish(conn, event) == ('duplicate', *accepted[1:])
