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
    assert 'marie_scheduler' not in (SCHEMAS / REVIEW).read_text()


def test_workspace_default_is_provisioned_and_cannot_be_lost(database: psycopg.Connection) -> None:
    install(database)
    org = database.execute(
        "INSERT INTO marie_runtime.organization(name,slug,owner_id) VALUES ('Org','org',%s) RETURNING id",
        (uuid4(),),
    ).fetchone()[0]
    workspace, other = uuid4(), uuid4()
    database.execute(
        "INSERT INTO marie_runtime.workspace_identity VALUES (%s,%s,'initializing'),(%s,%s,'active')",
        (workspace, org, other, org),
    )
    database.execute("UPDATE marie_runtime.workspace_identity SET status='active'")
    install(database)
    rows = database.execute(
        """SELECT workspace_id, client_id FROM marie_runtime.workspace_client a
           JOIN marie_runtime.tenant t ON (t.organization_id,t.id)=(a.organization_id,a.client_id)
           WHERE a.is_default AND a.status='active' AND t.status='active' AND t.parent_id IS NULL"""
    ).fetchall()
    assert len(rows) == 2
    first, second = dict(rows)[workspace], dict(rows)[other]
    assert first != second
    with pytest.raises(psycopg.errors.UniqueViolation):
        database.execute(
            "INSERT INTO marie_runtime.workspace_client(organization_id,workspace_id,client_id,is_default) VALUES (%s,%s,%s,true)",
            (org, workspace, second),
        )
    for statement in (
        "UPDATE marie_runtime.workspace_client SET is_default=false WHERE client_id=%s",
        "UPDATE marie_runtime.workspace_client SET status='suspended' WHERE client_id=%s",
        "DELETE FROM marie_runtime.workspace_client WHERE client_id=%s",
        "UPDATE marie_runtime.tenant SET status='archived' WHERE id=%s",
        "DELETE FROM marie_runtime.tenant WHERE id=%s",
    ):
        with pytest.raises(psycopg.errors.CheckViolation):
            database.execute(statement, (first,))
    with database.transaction():
        database.execute("UPDATE marie_runtime.workspace_client SET is_default=false WHERE client_id=%s", (first,))
        database.execute(
            "INSERT INTO marie_runtime.workspace_client(organization_id,workspace_id,client_id,is_default) VALUES (%s,%s,%s,true)",
            (org, workspace, second),
        )
    database.execute("UPDATE marie_runtime.tenant SET status='archived' WHERE id=%s", (first,))
    with pytest.raises(psycopg.errors.CheckViolation):
        database.execute("UPDATE marie_runtime.tenant SET status='archived' WHERE id=%s", (second,))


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
    workspace = uuid4()
    database.execute(
        "INSERT INTO marie_runtime.workspace_identity VALUES (%s,%s,'active')",
        (workspace, org),
    )
    database.execute(
        "INSERT INTO marie_runtime.workspace_membership VALUES (%s,%s,%s,'admin','active')",
        (org, workspace, user),
    )
    key = database.execute(
        """INSERT INTO marie_runtime.api_key(organization_id,user_id,workspace_id,issued_by,key_hash,key_prefix,key_type)
           VALUES (%s,%s,%s,%s,'test-hash','mau_','mau') RETURNING id,enabled,roles""",
        (org, user, workspace, user),
    ).fetchone()
    assert key[1:] == (True, [])
    lookup = "SELECT workspace_id FROM marie_runtime.resolve_workspace_key('test-hash')"
    assert database.execute(lookup).fetchall() == [(workspace,)]
    assert not database.execute("SELECT * FROM marie_runtime.resolve_workspace_key('unknown')").fetchall()
    database.execute('UPDATE marie_runtime."user" SET active_workspace_id=%s', (uuid4(),))
    assert database.execute(lookup).fetchall() == [(workspace,)]
    with pytest.raises(psycopg.errors.CheckViolation):
        database.execute("UPDATE marie_runtime.api_key SET workspace_id=%s", (uuid4(),))
    other = database.execute(
        "INSERT INTO marie_runtime.organization(name,slug,owner_id) VALUES ('B','other',%s) RETURNING id",
        (user,),
    ).fetchone()[0]
    second = uuid4()
    database.execute("INSERT INTO marie_runtime.workspace_identity VALUES (%s,%s,'active')", (second, org))
    database.execute(
        "INSERT INTO marie_runtime.workspace_membership VALUES (%s,%s,%s,'admin','active')",
        (org, second, user),
    )
    with pytest.raises(psycopg.errors.CheckViolation, match='Invalid rotation'):
        database.execute(
            """INSERT INTO marie_runtime.api_key(organization_id,workspace_id,user_id,issued_by,
               key_hash,key_prefix,key_type,rotated_from) VALUES (%s,%s,%s,%s,'bad','mau_','mau',%s)""",
            (org, second, user, user, key[0]),
        )
    assert database.execute(lookup).fetchall() == [(workspace,)]
    clients = database.execute(
        """INSERT INTO marie_runtime.tenant(name,slug,organization_id)
           VALUES ('East','east',%s), ('East','east',%s) RETURNING id""", (org, other),
    ).fetchall()
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        database.execute("UPDATE marie_runtime.tenant SET parent_id=%s WHERE id=%s", (clients[1][0], clients[0][0]))
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        database.execute("INSERT INTO marie_runtime.workspace_client VALUES (%s,%s,%s)", (org, workspace, clients[1][0]))
    database.execute("INSERT INTO marie_runtime.workspace_client VALUES (%s,%s,%s)", (org, workspace, clients[0][0]))
    for target, tenant in [(None, org), (uuid4(), org), (workspace, other)]:
        with pytest.raises(psycopg.IntegrityError):
            database.execute(
                """INSERT INTO marie_runtime.api_key(organization_id,workspace_id,user_id,issued_by,key_hash,key_prefix,key_type)
                   VALUES (%s,%s,%s,%s,'other','mau_','mau')""",
                (tenant, target, user, user),
            )
    for table in ('workspace_identity', 'workspace_membership', 'organization_membership'):
        database.execute(f"UPDATE marie_runtime.{table} SET status='suspended'")
        assert database.execute(lookup).fetchall() == []
        database.execute(f"UPDATE marie_runtime.{table} SET status='active'")
    assert database.execute(lookup).fetchall() == []
    database.execute("UPDATE marie_runtime.workspace_membership SET status='active' WHERE workspace_id=%s", (workspace,))
    assert database.execute(lookup).fetchall() == [(workspace,)]
    database.execute("UPDATE marie_runtime.workspace_membership SET role='viewer'")
    assert database.execute(lookup).fetchall() == []
    database.execute("UPDATE marie_runtime.workspace_membership SET role='admin'")
    assert database.execute(lookup).fetchall() == [(workspace,)]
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
    with pytest.raises(psycopg.errors.CheckViolation):
        database.execute('UPDATE marie_runtime.api_key SET user_id=%s', (uuid4(),))
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        database.execute("""UPDATE marie_runtime."user" SET role_slug='unknown'""")
    principal = database.execute(
        """INSERT INTO marie_runtime.workspace_service_principal(organization_id,workspace_id,name,grants)
           VALUES (%s,%s,'automation',ARRAY['jobs:read']) RETURNING id""",
        (org, workspace),
    ).fetchone()[0]
    issue = """INSERT INTO marie_runtime.api_key(organization_id,workspace_id,issued_by,
               service_principal_id,key_hash,key_prefix,key_type,roles)
               VALUES (%s,%s,%s,%s,'service','mas_','mas',%s)"""
    with pytest.raises(psycopg.errors.CheckViolation):
        database.execute(issue, (org, workspace, user, principal, ['jobs:write']))
    database.execute(issue, (org, workspace, user, principal, ['jobs:read']))
    service = "SELECT workspace_id FROM marie_runtime.resolve_workspace_key('service')"
    database.execute('DELETE FROM marie_runtime."user" WHERE id=%s', (user,))
    assert database.execute(lookup).fetchall() == []
    assert database.execute(service).fetchall() == [(workspace,)]
    database.execute("UPDATE marie_runtime.workspace_service_principal SET grants='{}'")
    assert database.execute(service).fetchall() == []
    database.execute("DELETE FROM marie_runtime.workspace_service_principal")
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
    assert (response, notification) == (1, 1)
    install(database)
    assert database.execute(
        "SELECT to_regclass('marie_runtime.hitl_metrics')"
    ).fetchone() == (None,)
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
