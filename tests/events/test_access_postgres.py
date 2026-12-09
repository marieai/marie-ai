from __future__ import annotations

from uuid import uuid4

import psycopg
import pytest

from marie.events.access import resolve_event_actor, resolve_event_grant
from marie.events.manage_access import bind_key, revoke_grant, set_grant, unbind_key
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.conftest import SCHEMA
from tests.events.studio_identity import install_studio_identity, seed_studio_key


@pytest.fixture
async def access_db(event_database):
    dsn, org, tenant = event_database
    with psycopg.connect(dsn) as connection:
        for name in ('109_event_access.sql', '111_event_source_registry.sql'):
            connection.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
        install_studio_identity(connection)
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(dsn)
    try:
        yield pool, dsn, org, tenant
    finally:
        await pool.close()


@pytest.mark.parametrize('key_type', ['mau', 'mas'])
async def test_rotation_and_live_revocation(access_db, key_type):
    pool, dsn, org, tenant = access_db
    principal = uuid4()
    with psycopg.connect(dsn) as c:
        token, key, user = seed_studio_key(c, org, key_type=key_type)
        new_token, new_key, _ = seed_studio_key(c, org, user_id=user, key_type=key_type)
        set_grant(c, principal, key, tenant, scopes=['events:read'])
        set_grant(c, principal, key, tenant, scopes=['events:read'])
        bind_key(c, principal, new_key)
    grant = await resolve_event_grant(pool, token, 'events:read')
    assert (
        grant.principal_id == principal
        and grant.user_id == user
        and grant.credential_id == key
    )
    assert (await resolve_event_actor(pool, key, 'events:read')) == grant
    assert (await resolve_event_grant(pool, new_token)).principal_id == principal
    assert await resolve_event_grant(pool, token, 'events:rules:write') is None
    with psycopg.connect(dsn) as c:
        c.execute(
            'UPDATE marie_studio.api_key SET enabled=false,roles=%s WHERE id=%s',
            (['events:rules:write'], key),
        )
    assert await resolve_event_actor(pool, key, 'events:read') is None
    assert await resolve_event_grant(pool, token) is None
    with psycopg.connect(dsn) as c:
        unbind_key(c, key)
        revoke_grant(c, principal)
    assert await resolve_event_grant(pool, new_token) is None


async def test_active_owner_membership_tenant_and_workspace(access_db):
    pool, dsn, org, tenant = access_db
    principal = uuid4()
    workspace = uuid4()
    with psycopg.connect(dsn) as c:
        token, key, user = seed_studio_key(c, org)
        c.execute(
            "INSERT INTO marie_studio.workspace VALUES (%s,%s,%s,'user','active')",
            (workspace, org, user),
        )
        set_grant(
            c,
            principal,
            key,
            tenant,
            workspace_id=workspace,
            scopes=['events:emit'],
            sources=['/claims/issue'],
        )
    grant = await resolve_event_grant(pool, token, 'events:emit')
    assert grant.workspace_id == workspace and grant.allows('/claims/issue')
    for statement, reset, args in [
        (
            'UPDATE marie_studio."user" SET is_active=false WHERE id=%s',
            'UPDATE marie_studio."user" SET is_active=true WHERE id=%s',
            (user,),
        ),
        (
            "UPDATE marie_studio.organization_membership SET status='suspended' WHERE user_id=%s",
            "UPDATE marie_studio.organization_membership SET status='active' WHERE user_id=%s",
            (user,),
        ),
        (
            "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=%s",
            "UPDATE marie_runtime.tenant SET status='active' WHERE id=%s",
            (tenant,),
        ),
        (
            "UPDATE marie_studio.workspace SET status='archived' WHERE id=%s",
            "UPDATE marie_studio.workspace SET status='active' WHERE id=%s",
            (workspace,),
        ),
    ]:
        with psycopg.connect(dsn) as c:
            c.execute(statement, args)
        assert await resolve_event_actor(pool, key, 'events:emit') is None
        with psycopg.connect(dsn) as c:
            c.execute(reset, args)
        assert await resolve_event_actor(pool, key, 'events:emit') == grant
    with psycopg.connect(dsn) as c:
        c.execute('DELETE FROM marie_studio.api_key WHERE id=%s', (key,))
    assert await resolve_event_grant(pool, token) is None


async def test_indexed_source_grants_and_cross_tenant_rejection(access_db):
    pool, dsn, org, tenant = access_db
    principal, key_source = uuid4(), 'https://issuer.example/marie/claims'
    with psycopg.connect(dsn) as c:
        token, key, _ = seed_studio_key(c, org)
        set_grant(
            c,
            principal,
            key,
            tenant,
            scopes=['events:publish'],
            sources=[key_source + '/exact'],
            source_subtrees=[key_source + '/native'],
        )
        other_tenant = uuid4()
        c.execute(
            "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'other',%s)",
            (other_tenant, org, str(other_tenant)),
        )
        _, other, _ = seed_studio_key(c, org)
        with pytest.raises(ValueError, match='overlaps another tenant'):
            set_grant(
                c,
                uuid4(),
                other,
                other_tenant,
                scopes=['events:publish'],
                sources=[key_source + '/native/other'],
            )
        set_grant(
            c,
            uuid4(),
            other,
            other_tenant,
            scopes=['events:publish'],
            source_subtrees=[key_source + '/native-sibling'],
        )
        assert c.execute(
            'SELECT producer_kind FROM marie_scheduler.event_bus_source WHERE source=%s',
            (key_source + '/exact',),
        ).fetchone() == ('external',)
    grant = await resolve_event_grant(pool, token, 'events:publish')
    assert grant.allows(key_source + '/native/sub') and grant.allows(
        key_source + '/exact'
    )
    assert not grant.allows(key_source + '/native-sibling/sub')
    assert not grant.allows(key_source + '/exact/sub')
    assert not grant.allows(key_source + '/native/%2e%2e/admin')


async def test_studio_roles_do_not_self_delegate_and_workspace_owner_is_enforced(
    access_db,
):
    pool, dsn, org, tenant = access_db
    with psycopg.connect(dsn) as c:
        token, key, _ = seed_studio_key(c, org)
        c.execute(
            "UPDATE marie_studio.api_key SET roles=ARRAY['events:rules:write'] WHERE id=%s",
            (key,),
        )
    assert await resolve_event_grant(pool, token) is None
    with psycopg.connect(dsn) as c:
        workspace = uuid4()
        c.execute(
            "INSERT INTO marie_studio.workspace VALUES (%s,%s,%s,'user','active')",
            (workspace, org, uuid4()),
        )
        with pytest.raises(ValueError, match='outside the grant'):
            set_grant(
                c,
                uuid4(),
                key,
                tenant,
                workspace_id=workspace,
                scopes=['events:emit'],
                sources=['urn:tenant:local'],
            )
        with pytest.raises(ValueError, match='publishing only'):
            set_grant(
                c,
                uuid4(),
                key,
                tenant,
                workspace_id=workspace,
                scopes=['events:targets:write'],
            )
    assert await resolve_event_grant(pool, token) is None


async def test_resolver_works_with_read_only_credentials(access_db):
    import hashlib

    from psycopg import sql

    _, dsn, org, tenant = access_db
    with psycopg.connect(dsn) as c, c.transaction(force_rollback=True):
        token, key, _ = seed_studio_key(c, org)
        principal = uuid4()
        set_grant(c, principal, key, tenant, scopes=['events:read'])
        role = sql.Identifier('event_reader_' + uuid4().hex)
        c.execute(sql.SQL('CREATE ROLE {}').format(role))
        c.execute(
            sql.SQL('GRANT USAGE ON SCHEMA marie_runtime,marie_studio TO {}').format(
                role
            )
        )
        c.execute(
            sql.SQL(
                'GRANT SELECT ON marie_studio."user",marie_studio.api_key,marie_studio.organization_membership,marie_studio.workspace,marie_runtime.tenant,marie_runtime.event_access_grant,marie_runtime.event_access_source,marie_runtime.event_credential_binding TO {}'
            ).format(role)
        )
        c.execute(sql.SQL('SET LOCAL ROLE {}').format(role))
        result = c.execute(
            'SELECT marie_runtime.event_access_for_token(%s,%s)',
            (hashlib.sha256(token.encode()).hexdigest(), 'events:read'),
        ).fetchone()[0]
        assert result['principal_id'] == str(principal)


async def test_database_grant_refuses_scheduler_org_source(access_db):
    from psycopg.types.json import Jsonb

    _, dsn, org, tenant = access_db
    with psycopg.connect(dsn) as c:
        _, key, _ = seed_studio_key(c, org)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(
                "SELECT marie_runtime.put_event_access_grant(NULL,%s,%s,NULL,NULL,ARRAY['events:emit'],%s)",
                (
                    tenant,
                    key,
                    Jsonb(
                        [
                            dict(
                                source=f'urn:marie:job:{org}',
                                subtree=False,
                                origin=None,
                            )
                        ]
                    ),
                ),
            )
