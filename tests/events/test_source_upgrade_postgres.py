"""Exercise the organization event bootstrap with existing sources and archived receipts."""

from __future__ import annotations

from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from tests.events.conftest import SCHEMA
from tests.events.runtime_identity import INSERT_REVIEW_VOTE, SEED_MEMBER


def install(conn: Connection, *names: str) -> None:
    for name in names:
        conn.execute((SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler'))


def test_reinstall_preserves_bound_source_provenance(
    event_database: tuple[str, UUID],
) -> None:
    dsn, org = event_database
    external, workflow, webhook, native = ('/' + uuid4().hex for _ in range(4))
    external_publish = 'SELECT marie_scheduler.event_bus_lock_sources(%s,%s,true)'
    with psycopg.connect(dsn) as conn:
        for source, kind in [
            (workflow, 'workflow'),
            (webhook, 'webhook'),
            (external, 'external'),
        ]:
            conn.execute(
                'SELECT marie_runtime.reserve_event_source(%s,%s,%s)',
                (org, source, kind),
            )
        event = Jsonb(dict(source=native, type='test', id='native', specversion='1.0'))
        accepted = conn.execute(
            'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s)', (org, event)
        ).fetchone()
        conn.execute(
            'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=%s',
            (accepted[2],),
        )
        assert conn.execute(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 day',1)"
        ).fetchone() == (1,)

        install(
            conn,
            '106_event_bus.sql',
            '107_event_routing.sql',
            '109_event_access.sql',
            '110_event_target_registry.sql',
            '111_event_source_registry.sql',
            '113_event_scope.sql',
        )
        assert dict(
            conn.execute(
                'SELECT source,producer_kind FROM marie_scheduler.event_bus_source WHERE source=ANY(%s)',
                ([external, workflow, webhook, native],),
            ).fetchall()
        ) == {
            external: 'external',
            workflow: 'workflow',
            webhook: 'webhook',
            native: 'unclassified',
        }
        assert conn.execute(
            'SELECT archived FROM marie_scheduler.event_bus_lookup(%s,%s)',
            (org, accepted[1]),
        ).fetchone() == (True,)
        assert conn.execute(
            'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s)', (org, event)
        ).fetchone() == ('duplicate', *accepted[1:])

        conn.execute(external_publish, (org, [external]))
        for source in (workflow, webhook, native):
            with (
                pytest.raises(psycopg.errors.InsufficientPrivilege),
                conn.transaction(),
            ):
                conn.execute(external_publish, (org, [source]))
            with (
                pytest.raises(psycopg.errors.InsufficientPrivilege),
                conn.transaction(),
            ):
                conn.execute(
                    "SELECT marie_runtime.reserve_event_source(%s,%s,'external')",
                    (org, source),
                )


def test_scheduler_job_source_requires_its_own_organization(
    event_database: tuple[str, UUID],
) -> None:
    dsn, org = event_database
    uri = f'urn:marie:job:{org}'
    other_org = uuid4()
    with psycopg.connect(dsn) as conn:
        install(conn, '002_enums.sql', '007_dag.sql', '115_job_event_scope.sql')
        conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'Other',%s,%s)",
            (other_org, str(other_org), uuid4()),
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(
                "SELECT marie_runtime.reserve_event_source(%s,%s,'external')",
                (org, uri),
            )
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                'SELECT marie_scheduler.event_bus_lock_sources(%s,%s,false)',
                (other_org, [uri]),
            )
        conn.execute(
            'SELECT marie_scheduler.event_bus_lock_sources(%s,%s,false)', (org, [uri])
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(
                'SELECT marie_scheduler.event_bus_lock_sources(%s,%s,true)',
                (org, [uri]),
            )


@pytest.mark.parametrize('changed_decision', [False, True])
def test_review_completion_preserves_archived_receipt(
    event_database: tuple[str, UUID], changed_decision: bool
) -> None:
    dsn, org = event_database
    review, reviewer, event = (uuid4() for _ in range(3))
    with psycopg.connect(dsn) as conn, conn.transaction(force_rollback=True):
        install(
            conn,
            '108_event_review_completion.sql',
            '116_native_review_completion.sql',
            '123_shared_review_trigger.sql',
        )
        rule = conn.execute(
            "INSERT INTO marie_scheduler.event_rule(organization_id,name) VALUES (%s,'reviews') RETURNING id",
            (org,),
        ).fetchone()[0]
        payload = Jsonb(
            {
                'document_id': 'd17',
                'document_revision': 7,
                'suspension_id': str(uuid4()),
            }
        )
        target = {'id': 'review', 'type': 'human_review', 'binding': 'review'}
        conn.execute(
            """INSERT INTO marie_scheduler.event_rule_revision
               (rule_id,revision,after_position,enabled,pattern,targets)
               VALUES (%s,1,0,true,'{}',%s)""",
            (rule, Jsonb([target])),
        )
        event_id, position = conn.execute(
            'SELECT event_id,event_log_id FROM marie_scheduler.event_bus_publish(%s,%s)',
            (
                org,
                Jsonb(
                    {
                        'specversion': '1.0',
                        'type': 'review.requested',
                        'id': str(event),
                        'source': f'urn:marie:suspension:{org}',
                    }
                ),
            ),
        ).fetchone()
        conn.execute(
            """INSERT INTO marie_scheduler.event_delivery
                (id,rule_id,revision,target_id,organization_id,event_id,event_log_id,
                 run_scope,block_on_dead,input,receipt,status)
                VALUES (%s,%s,1,'review',%s,%s,%s,'live',true,%s,%s,'succeeded')""",
            (
                review,
                rule,
                org,
                event_id,
                position,
                payload,
                Jsonb({'review_id': str(review)}),
            ),
        )
        conn.execute(
            SEED_MEMBER,
            (org, reviewer, 'member'),
        )
        conn.execute(
            'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=%s',
            (position,),
        )
        conn.execute(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 day',1000)"
        )
        assert (
            conn.execute(
                'SELECT 1 FROM marie_scheduler.event_log WHERE event_log_id=%s',
                (position,),
            ).fetchone()
            is None
        )
        assert conn.execute(
            'SELECT event_id FROM marie_scheduler.event_log_archive WHERE event_log_id=%s',
            (position,),
        ).fetchone() == (event_id,)
        conn.execute(
            """INSERT INTO marie_runtime.hitl_request
               (id,status,request_payload,assigned_user_ids,response_data,responded_by,context_data,
                job_id,dag_id,node_task_id,request_type,title,assigned_roles,escalate_user_ids)
               VALUES(%s,'in_review',%s,ARRAY[%s],%s,%s,%s,gen_random_uuid(),gen_random_uuid(),
                      'review','approval','Review','{}','{}')""",
            (
                review,
                payload,
                reviewer,
                Jsonb({'decision': 'approve'}),
                reviewer,
                Jsonb({'organization_id': str(org)}),
            ),
        )
        conn.execute(
            INSERT_REVIEW_VOTE,
            (review, reviewer, 'approve'),
        )
        complete = (
            "UPDATE marie_runtime.hitl_request SET status='completed' WHERE id=%s"
        )
        writer = sql.Identifier('review_writer_' + uuid4().hex)
        conn.execute(sql.SQL('CREATE ROLE {}').format(writer))
        conn.execute(
            sql.SQL('GRANT USAGE ON SCHEMA marie_runtime TO {}').format(writer)
        )
        conn.execute(
            sql.SQL(
                'GRANT SELECT(id),UPDATE(status) ON marie_runtime.hitl_request TO {}'
            ).format(writer)
        )
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(writer))
        conn.execute(complete, (review,))
        conn.execute('RESET ROLE')
        identity = 'SELECT event_id,event_log_id,source FROM marie_scheduler.event_bus_receipt WHERE ce_id=%s'
        [original] = conn.execute(identity, (str(review),)).fetchall()
        assert original[2] == f'urn:marie:review:{org}'
        conn.execute(
            'DELETE FROM marie_scheduler.event_bus_pending WHERE event_log_id=%s',
            (original[1],),
        )
        assert conn.execute(
            "SELECT marie_scheduler.event_bus_archive(now()+interval '1 day',1)"
        ).fetchone() == (1,)
        install(
            conn,
            '108_event_review_completion.sql',
            '116_native_review_completion.sql',
            '123_shared_review_trigger.sql',
        )
        conn.execute(
            "UPDATE marie_runtime.hitl_request SET status='in_review' WHERE id=%s",
            (review,),
        )
        if changed_decision:
            conn.execute(
                INSERT_REVIEW_VOTE,
                (review, reviewer, 'reject'),
            )
            conn.execute(
                "UPDATE marie_runtime.hitl_request SET response_data=%s WHERE id=%s",
                (Jsonb({'decision': 'reject'}), review),
            )
            with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
                conn.execute(complete, (review,))
        else:
            conn.execute(complete, (review,))
        assert conn.execute(identity, (str(review),)).fetchall() == [original]
        assert (
            conn.execute(
                'SELECT 1 FROM marie_scheduler.event_bus_pending WHERE event_log_id=%s',
                (original[1],),
            ).fetchone()
            is None
        )


def test_event_schema_exposes_only_organization_ownership(
    event_database: tuple[str, UUID],
) -> None:
    dsn, _ = event_database
    with psycopg.connect(dsn) as conn:
        assert (
            conn.execute(
                """SELECT table_name,column_name FROM information_schema.columns
            WHERE table_schema IN ('marie_scheduler','marie_runtime') AND left(table_name,6)='event_'
              AND column_name IN ('tenant_id','workspace_id','tenant_filter','delegated_tenant_id','legacy_use_scope')"""
            ).fetchall()
            == []
        )
        assert conn.execute(
            "SELECT to_regclass('marie_runtime.event_access_source')"
        ).fetchone() == (None,)
        signatures = conn.execute(
            """SELECT p.proname,oidvectortypes(p.proargtypes)
            FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
            WHERE n.nspname IN ('marie_runtime','marie_scheduler') AND p.proname=ANY(%s) ORDER BY p.proname""",
            (
                [
                    'event_bus_publish',
                    'event_bus_publish_external_batch',
                    'event_bus_lock_sources',
                    'event_bus_lookup',
                    'put_event_access_grant',
                    'reserve_event_source',
                ],
            ),
        ).fetchall()
        assert signatures == [
            ('event_bus_lock_sources', 'uuid, text[], boolean'),
            ('event_bus_lookup', 'uuid, uuid'),
            ('event_bus_publish', 'uuid, jsonb'),
            ('event_bus_publish_external_batch', 'uuid, jsonb'),
            ('put_event_access_grant', 'uuid, uuid, uuid, text[], text[]'),
            ('reserve_event_source', 'uuid, text, text'),
        ]
