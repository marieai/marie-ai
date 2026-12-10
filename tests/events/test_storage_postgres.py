from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from tests.events.conftest import ORG

EVENT = {
    'specversion': '1.0',
    'source': '/billing',
    'type': 'invoice',
    'id': 'external-44',
}


@pytest.fixture(scope='module')
def database(event_database: tuple[str, UUID]) -> str:
    return event_database[0]


def publish(conn: Connection, event: dict, org: UUID | None = ORG) -> tuple:
    return conn.execute(
        'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s)',
        (org, Jsonb(event)),
    ).fetchone()


def reserve_external_sources(conn: Connection, *sources: str) -> None:
    for source in sources:
        conn.execute(
            "SELECT marie_runtime.reserve_event_source(%s,%s,'external')", (ORG, source)
        )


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
            'SELECT payload, archived FROM marie_scheduler.event_bus_lookup(%s,%s)',
            (ORG, accepted[1]),
        ).fetchone()
        assert row == (
            {key: value for key, value in original.items() if key != 'subject'},
            False,
        )
        assert (
            conn.execute(
                'SELECT * FROM marie_scheduler.event_bus_lookup(%s,%s)',
                (uuid4(), accepted[1]),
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
        for org in (UUID(int=0), None, uuid4()):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                publish(conn, EVENT, org)
        original = {**EVENT, 'id': 'rolled-back'}
        with conn.transaction(force_rollback=True):
            old = publish(conn, original)
        new = publish(conn, original)
        assert new[0] == 'accepted' and new[1] != old[1]


def test_concurrent_repeats_and_reverse_batches(database: str) -> None:
    left = {**EVENT, 'id': 'concurrent-a', 'source': '/concurrent/a'}
    right = {**EVENT, 'id': 'concurrent-b', 'source': '/concurrent/b'}

    with psycopg.connect(database) as conn:
        reserve_external_sources(conn, left['source'], right['source'])

    def batch(entries: list[dict]) -> dict[str, tuple]:
        with psycopg.connect(database) as conn:
            rows = conn.execute(
                'SELECT * FROM marie_scheduler.event_bus_publish_external_batch(%s,%s)',
                (ORG, Jsonb(entries)),
            ).fetchall()
            return dict(zip((entry['id'] for entry in entries), rows, strict=True))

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
        other_org = uuid4()
        early.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other','late-order',%s)",
            (other_org, uuid4()),
        )
        first = publish(late, {**EVENT, 'id': 'late'})
        second = publish(
            early,
            {**EVENT, 'id': 'early', 'source': '/other-org/late-order'},
            other_org,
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
            "INSERT INTO marie_scheduler.event_rule(organization_id,name) VALUES (%s,'archive hold') RETURNING id",
            (ORG,),
        ).fetchone()[0]
        conn.execute(
            """INSERT INTO marie_scheduler.event_rule_revision
               (rule_id,revision,after_position,enabled,pattern,targets)
               VALUES (%s,1,0,true,'{}','[{"id":"sink"}]')""",
            (rule,),
        )
        delivery = conn.execute(
            """INSERT INTO marie_scheduler.event_delivery
               (rule_id,revision,target_id,organization_id,event_id,event_log_id,run_scope,block_on_dead,input,status)
               VALUES(%s,1,'sink',%s,%s,%s,'live',true,'{}','retrying') RETURNING id""",
            (rule, ORG, accepted[1], accepted[2]),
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
            'SELECT count(*) FROM marie_scheduler.event_log WHERE event_id=%s',
            (accepted[1],),
        ).fetchone() == (0,)
        assert conn.execute(
            'SELECT payload FROM marie_scheduler.event_log_archive WHERE event_id=%s',
            (accepted[1],),
        ).fetchone() == ({**EVENT, 'id': 'move-me'},)
        assert conn.execute(
            'SELECT event_log_id, archived FROM marie_scheduler.event_bus_lookup(%s,%s)',
            (ORG, accepted[1]),
        ).fetchall() == [(accepted[2], True)]
        assert publish(conn, {**EVENT, 'id': 'move-me'}) == ('duplicate', *accepted[1:])
        assert publish(conn, {**EVENT, 'id': 'move-me', 'data': {'changed': True}}) == (
            'conflict',
            *accepted[1:],
        )


def test_duplicate_when_organization_bucket_empty(database: str) -> None:
    event = {**EVENT, 'id': 'quota'}
    with psycopg.connect(database) as conn, conn.transaction(force_rollback=True):
        accepted = publish(conn, event)
        conn.execute(
            "UPDATE marie_scheduler.event_bus_quota SET tokens=0, refilled_at=now()+interval '1 hour' WHERE organization_id=%s",
            (ORG,),
        )
        assert publish(conn, event) == ('duplicate', *accepted[1:])
        assert publish(conn, {**event, 'subject': 'changed'})[0] == 'conflict'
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


def test_addressed_sensor_sources_keep_their_existing_size_contract(
    database: str,
) -> None:
    source = random.Random(19).randbytes(3000).hex()
    with psycopg.connect(database) as conn:
        conn.execute(
            "INSERT INTO marie_scheduler.event_log(source,sensor_external_id,payload) VALUES (%s,%s,'{}')",
            (source, uuid4()),
        )
        assert conn.execute(
            'SELECT bus FROM marie_scheduler.event_log WHERE source=%s', (source,)
        ).fetchone() == (None,)


def test_receipt_identity_byte_limits(database: str) -> None:
    generator = random.Random(42)
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    source = '/' + ''.join(generator.choices(alphabet, k=2047))
    event = {
        **EVENT,
        'source': source,
        'id': ''.join(generator.choices(alphabet, k=512)),
    }
    with psycopg.connect(database) as conn:
        accepted = publish(conn, event)
        assert accepted[0] == 'accepted'
        assert publish(conn, event) == ('duplicate', *accepted[1:])
        assert publish(conn, {**event, 'data': {'changed': True}})[0] == 'conflict'

        def platform(envelope: dict) -> tuple:
            return conn.execute(
                'SELECT * FROM marie_scheduler.event_bus_publish_platform(%s)',
                (Jsonb(envelope),),
            ).fetchone()

        platform_receipt = platform(event)
        assert platform_receipt[0] == 'accepted' and platform_receipt[1] != accepted[1]
        assert platform(event) == ('duplicate', *platform_receipt[1:])
        for oversized in (
            dict(event, source=source + 'a'),
            dict(event, id='é' * 256 + 'a'),
        ):
            with (
                pytest.raises(psycopg.errors.InvalidParameterValue),
                conn.transaction(),
            ):
                publish(conn, oversized)
            with (
                pytest.raises(psycopg.errors.InvalidParameterValue),
                conn.transaction(),
            ):
                platform(oversized)


def test_external_batch_rejects_unregistered_sources_and_disabled_retries(
    database: str,
) -> None:
    with psycopg.connect(database) as conn:
        uri = '/batch/disabled'
        conn.execute(
            """INSERT INTO marie_runtime.event_source_registration
               (organization_id,alias,kind,source,spec) VALUES (%s,'disabled','external',%s,'{}')""",
            (ORG, uri),
        )
        entry = {**EVENT, 'source': uri}
        batch = 'SELECT * FROM marie_scheduler.event_bus_publish_external_batch(%s,%s)'
        [receipt] = conn.execute(batch, (ORG, Jsonb([entry]))).fetchall()
        conn.execute(
            'UPDATE marie_runtime.event_source_registration SET enabled=false WHERE organization_id=%s AND source=%s',
            (ORG, uri),
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(batch, (ORG, Jsonb([entry])))
        other = {**entry, 'source': uri + '/unregistered'}
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(batch, (ORG, Jsonb([other])))
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(batch, (ORG, Jsonb([other, entry])))
        assert conn.execute(
            'SELECT count(*) FROM marie_scheduler.event_bus_source WHERE source=%s',
            (other['source'],),
        ).fetchone() == (0,)
        assert conn.execute(
            'SELECT event_id FROM marie_scheduler.event_bus_receipt WHERE source=%s',
            (uri,),
        ).fetchone() == (receipt[1],)


def test_external_batch_takes_one_admission_and_charges_only_new_receipts(
    database: str,
) -> None:
    batch = 'SELECT * FROM marie_scheduler.event_bus_publish_external_batch(%s,%s)'
    first = {**EVENT, 'source': '/batch/admission'}
    second = {**first, 'source': '/batch/second-source'}
    with psycopg.connect(database) as conn, conn.transaction(force_rollback=True):
        reserve_external_sources(conn, first['source'], second['source'])
        conn.execute("SET LOCAL track_functions='pl'")
        conn.execute(
            """INSERT INTO marie_scheduler.event_bus_quota(organization_id,tokens,refilled_at)
               VALUES (%s,2,now()+interval '1 hour')
               ON CONFLICT (organization_id) DO UPDATE SET tokens=2,refilled_at=EXCLUDED.refilled_at""",
            (ORG,),
        )
        quota_updates = """SELECT n_tup_upd FROM pg_stat_xact_user_tables
                          WHERE schemaname='marie_scheduler' AND relname='event_bus_quota'"""
        before_updates = conn.execute(quota_updates).fetchone()[0]
        rows = conn.execute(
            batch,
            (ORG, Jsonb([first, first, {**first, 'type': 'changed'}, second])),
        ).fetchall()
        assert [row[0] for row in rows] == [
            'accepted',
            'duplicate',
            'conflict',
            'accepted',
        ]
        assert rows[0][1:] == rows[1][1:] == rows[2][1:]
        assert conn.execute(quota_updates).fetchone()[0] == before_updates + 1
        assert (
            conn.execute(
                """SELECT calls FROM pg_stat_xact_user_functions
               WHERE schemaname='marie_scheduler' AND funcname='event_bus_lock_sources'"""
            ).fetchone()
            == (1,)
        )
        assert conn.execute(
            'SELECT tokens FROM marie_scheduler.event_bus_quota WHERE organization_id=%s',
            (ORG,),
        ).fetchone() == (0,)
        retries = conn.execute(
            batch, (ORG, Jsonb([second, {**first, 'type': 'changed'}]))
        ).fetchall()
        assert [row[0] for row in retries] == ['duplicate', 'conflict']
        position = "SELECT currval(pg_get_serial_sequence('marie_scheduler.event_log', 'event_log_id'))"
        before = conn.execute(position).fetchone()
        conn.execute(
            'UPDATE marie_scheduler.event_bus_quota SET tokens=1 WHERE organization_id=%s',
            (ORG,),
        )
        with pytest.raises(psycopg.DatabaseError) as exc, conn.transaction():
            conn.execute(
                batch,
                (ORG, Jsonb([{**first, 'id': 'third'}, {**first, 'id': 'fourth'}])),
            )
        assert exc.value.sqlstate == 'P0429'
        assert conn.execute(position).fetchone() == before
        assert conn.execute(
            'SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE source=ANY(%s)',
            ([first['source'], second['source']],),
        ).fetchone() == (2,)
        assert conn.execute(
            'SELECT tokens FROM marie_scheduler.event_bus_quota WHERE organization_id=%s',
            (ORG,),
        ).fetchone() == (1,)


async def test_external_batch_preserves_wire_numbers_and_member_positions(
    database: str,
) -> None:
    from marie.events.envelope import decode_entries
    from marie.events.publish import publish_external_entries
    from marie.storage.database.postgres_pool import AsyncPostgresConnection

    with psycopg.connect(database) as setup:
        reserve_external_sources(setup, '/batch/precision')
    raw = b'{"specversion":"1.0","id":"1","type":"test","source":"/batch/precision","data":{"amount":1.0000000000000000001}}'
    entries = decode_entries(
        b'[null,' + raw + b',' + raw.replace(b'001}', b'002}') + b']', batch=True
    )
    async with await psycopg.AsyncConnection.connect(database) as connection:
        conn = AsyncPostgresConnection(connection)
        receipts = await publish_external_entries(conn, ORG, entries)
        assert [(r['index'], r['status']) for r in receipts] == [
            (0, 'invalid'),
            (1, 'accepted'),
            (2, 'conflict'),
        ]
        assert (
            await conn.fetchval(
                "SELECT payload#>>'{data,amount}' FROM marie_scheduler.event_log WHERE event_id=$1",
                receipts[1]['event_id'],
            )
            == '1.0000000000000000001'
        )


def test_external_database_role_can_only_publish_admitted_external_events(
    database: str,
) -> None:
    batch = 'SELECT * FROM marie_scheduler.event_bus_publish_external_batch(%s,%s)'
    with psycopg.connect(database) as conn, conn.transaction(force_rollback=True):
        role = sql.Identifier('external_publisher_' + uuid4().hex)
        conn.execute(sql.SQL('CREATE ROLE {}').format(role))
        conn.execute(
            sql.SQL('GRANT USAGE ON SCHEMA marie_scheduler TO {}').format(role)
        )
        conn.execute(
            sql.SQL(
                'GRANT EXECUTE ON FUNCTION marie_scheduler.event_bus_publish_external_batch(uuid,jsonb) TO {}'
            ).format(role)
        )
        native = {**EVENT, 'source': '/native/registered'}
        conn.execute(
            "SELECT marie_runtime.reserve_event_source(%s,%s,'workflow')",
            (ORG, native['source']),
        )
        entry = {**EVENT, 'source': '/role/external'}
        reserve_external_sources(conn, entry['source'])
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(role))
        assert conn.execute(batch, (ORG, Jsonb([entry]))).fetchone()[0] == 'accepted'
        for query, parameters in (
            (batch, (None, Jsonb([entry]))),
            (batch, (ORG, Jsonb([{**entry, 'source': '/role/external/new'}]))),
            (batch, (ORG, Jsonb([native]))),
            (batch, (ORG, Jsonb([{**entry, 'source': f'urn:marie:review:{ORG}'}]))),
            (
                'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s)',
                (ORG, Jsonb(native)),
            ),
            (
                'SELECT * FROM marie_scheduler.event_bus_publish_platform(%s)',
                (Jsonb(entry),),
            ),
            (
                'SELECT * FROM marie_scheduler.event_bus_append(%s,%s)',
                (ORG, Jsonb(native)),
            ),
            (
                'SELECT * FROM marie_scheduler.event_bus_append_metered(%s,ARRAY[%s::jsonb])',
                (ORG, Jsonb(native)),
            ),
        ):
            with (
                pytest.raises(psycopg.errors.InsufficientPrivilege),
                conn.transaction(),
            ):
                conn.execute(query, parameters)


@pytest.mark.parametrize('platform', [False, True], ids=['organization', 'platform'])
def test_trusted_database_publisher_uses_its_own_entry_point(
    database: str, platform: bool
) -> None:
    function = (
        'event_bus_publish_platform(jsonb)'
        if platform
        else 'event_bus_publish(uuid,jsonb)'
    )
    event = Jsonb({**EVENT, 'source': '/role/trusted'})
    with psycopg.connect(database) as conn, conn.transaction(force_rollback=True):
        role = sql.Identifier('trusted_publisher_' + uuid4().hex)
        conn.execute(sql.SQL('CREATE ROLE {}').format(role))
        conn.execute(
            sql.SQL('GRANT USAGE ON SCHEMA marie_scheduler TO {}').format(role)
        )
        conn.execute(
            sql.SQL('GRANT EXECUTE ON FUNCTION marie_scheduler.{} TO {}').format(
                sql.SQL(function), role
            )
        )
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(role))
        organization_query = (
            'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s)',
            (ORG, event),
        )
        platform_query = (
            'SELECT * FROM marie_scheduler.event_bus_publish_platform(%s)',
            (event,),
        )
        permitted, forbidden = (
            (platform_query, organization_query)
            if platform
            else (organization_query, platform_query)
        )
        assert conn.execute(*permitted).fetchone()[0] == 'accepted'
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(*forbidden)
