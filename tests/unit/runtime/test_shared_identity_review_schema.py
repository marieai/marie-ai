from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from tests.unit.runtime.test_runtime_schema import database
from tests.unit.runtime.test_shared_platform_schema import install as install_platform

ROOT = Path(__file__).resolve().parents[3]
SCHEMAS = ROOT / 'config/psql/schema'
HELM = ROOT / 'deploy/helm/charts/marie/charts/server/files/psql/schema'
REVIEW = '046_hitl_tables.sql'
IDENTITY = '102_shared_runtime_identity.sql'
TRIGGER = '123_shared_review_trigger.sql'


def install(connection: psycopg.Connection) -> None:
    connection.execute((SCHEMAS / REVIEW).read_text())
    install_platform(connection)
    connection.execute((SCHEMAS / IDENTITY).read_text())


def test_shared_ddl_is_bundled_and_independent_of_application_schemas() -> None:
    for filename in (REVIEW, '102_shared_platform_registry.sql', IDENTITY, TRIGGER):
        ddl = (SCHEMAS / filename).read_text()
        assert 'marie_studio' not in ddl
        assert (HELM / filename).read_text() == ddl


def test_identity_defaults_foreign_keys_and_replay(
    database: psycopg.Connection,
) -> None:
    install(database)
    assert database.execute(
        "SELECT to_regnamespace('marie_studio'), to_regnamespace('marie_scheduler')"
    ).fetchone() == (None, None)
    user, role, active = database.execute(
        """INSERT INTO marie_runtime."user"(email) VALUES ('owner@example.test')
           RETURNING id, role_slug, is_active"""
    ).fetchone()
    assert (role, active) == ('global:member', True)
    org = database.execute(
        """INSERT INTO marie_runtime.organization(name, slug, owner_id)
           VALUES ('Example','example',%s) RETURNING id""",
        (user,),
    ).fetchone()[0]
    member = database.execute(
        """INSERT INTO marie_runtime.organization_membership(organization_id,user_id)
           VALUES (%s,%s) RETURNING role,status""",
        (org, user),
    ).fetchone()
    assert member == ('member', 'active')
    key = database.execute(
        """INSERT INTO marie_runtime.api_key(organization_id,user_id,key_hash,key_prefix,key_type)
           VALUES (%s,%s,'test-hash','mau_','mau') RETURNING id,enabled,roles""",
        (org, user),
    ).fetchone()
    assert key[1:] == (True, [])
    database.execute(
        """INSERT INTO marie_runtime.external_identity_link(organization_id,user_id,issuer,auth_method)
           VALUES (%s,%s,'https://issuer.invalid','oidc')""",
        (org, user),
    )
    database.execute(
        """INSERT INTO marie_runtime.scope(slug, resource, operation)
           VALUES ('test:read','test','read')"""
    )
    database.execute(
        "INSERT INTO marie_runtime.role_scope VALUES ('global:member', 'test:read')"
    )
    install(database)
    assert database.execute('SELECT id FROM marie_runtime.api_key').fetchall() == [
        (key[0],)
    ]
    assert database.execute(
        'SELECT scope_slug FROM marie_runtime.role_scope'
    ).fetchall() == [('test:read',)]
    with pytest.raises(psycopg.errors.UniqueViolation):
        database.execute(
            'INSERT INTO marie_runtime.organization_membership(organization_id,user_id) VALUES (%s,%s)',
            (org, user),
        )
    with pytest.raises(psycopg.errors.CheckViolation):
        database.execute("UPDATE marie_runtime.api_key SET key_type='invalid'")
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        database.execute('UPDATE marie_runtime.api_key SET user_id=%s', (uuid4(),))
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        database.execute("""UPDATE marie_runtime."user" SET role_slug='unknown'""")
    database.execute('DELETE FROM marie_runtime."user" WHERE id=%s', (user,))
    for table in ('api_key', 'external_identity_link', 'organization_membership'):
        assert database.execute(
            f'SELECT count(*) FROM marie_runtime.{table}'
        ).fetchone() == (0,)


def test_review_records_replay_and_request_deletion(
    database: psycopg.Connection,
) -> None:
    install(database)
    row = database.execute(
        """INSERT INTO marie_runtime.hitl_request(job_id,dag_id,node_task_id,request_type,title)
           VALUES (%s,%s,'node-1','approval','Review') RETURNING id,status,priority,context_data""",
        (uuid4(), uuid4()),
    ).fetchone()
    request = row[0]
    assert row[1:] == ('pending', 'medium', {})
    response = database.execute(
        """INSERT INTO marie_runtime.hitl_response(request_id,user_id,user_name,user_email,response_type,decision)
           VALUES (%s,%s,'Reviewer','reviewer@example.test','approval','approve') RETURNING id""",
        (request, uuid4()),
    ).fetchone()[0]
    notification = database.execute(
        """INSERT INTO marie_runtime.hitl_notification(request_id,channel,status,notification_type)
           VALUES (%s,'email','sent','reminder') RETURNING id""",
        (request,),
    ).fetchone()[0]
    metrics = database.execute(
        """INSERT INTO marie_runtime.hitl_metrics(date) VALUES (CURRENT_DATE)
           RETURNING id,total_requests,timed_out_requests"""
    ).fetchone()
    assert (response, notification, metrics) == (1, 1, (1, 0, 0))
    install(database)
    assert database.execute(
        'SELECT request_id FROM marie_runtime.hitl_response'
    ).fetchone() == (request,)
    database.execute('DELETE FROM marie_runtime.hitl_request WHERE id=%s', (request,))
    assert database.execute(
        'SELECT count(*) FROM marie_runtime.hitl_response'
    ).fetchone() == (0,)
    assert database.execute(
        'SELECT count(*) FROM marie_runtime.hitl_notification'
    ).fetchone() == (0,)
    with pytest.raises(psycopg.errors.UniqueViolation):
        database.execute(
            'INSERT INTO marie_runtime.hitl_metrics(date) VALUES (CURRENT_DATE)'
        )


def test_preexisting_scheduler_hitl_requires_the_explicit_transfer(
    database: psycopg.Connection,
) -> None:
    database.execute('CREATE SCHEMA marie_scheduler')
    database.execute('CREATE TABLE marie_scheduler.hitl_request(id uuid PRIMARY KEY)')
    with pytest.raises(psycopg.Error, match='handoff'):
        database.execute((SCHEMAS / REVIEW).read_text())
    assert database.execute(
        "SELECT to_regclass('marie_runtime.hitl_request')"
    ).fetchone() == (None,)
