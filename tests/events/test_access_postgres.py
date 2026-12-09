from __future__ import annotations

from uuid import uuid4

import psycopg
import pytest

from marie.events.access import (
    grant_parameters,
    resolve_event_actor,
    resolve_event_grant,
)
from marie.events.manage_access import bind_key, revoke_grant, set_grant, unbind_key
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.conftest import SCHEMA
from tests.events.runtime_identity import seed_runtime_key


@pytest.fixture
async def access_db(event_database):
    dsn, org = event_database
    with psycopg.connect(dsn) as connection:
        for name in ('109_event_access.sql', '111_event_source_registry.sql'):
            connection.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )

    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(dsn)
    try:
        yield pool, dsn, org
    finally:
        await pool.close()


@pytest.mark.parametrize('key_type', ['mau', 'mas'])
async def test_rotation_and_live_revocation(access_db, key_type):
    pool, dsn, org = access_db
    principal = uuid4()
    with psycopg.connect(dsn) as c:
        token, key, user = seed_runtime_key(c, org, key_type=key_type)
        new_token, new_key, _ = seed_runtime_key(
            c, org, user_id=user, key_type=key_type
        )
        set_grant(c, principal, key, org, scopes=['events:read'])
        set_grant(c, principal, key, org, scopes=['events:read'])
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
            'UPDATE marie_runtime.api_key SET enabled=false,roles=%s WHERE id=%s',
            (['events:rules:write'], key),
        )
    assert await resolve_event_actor(pool, key, 'events:read') is None
    assert await resolve_event_grant(pool, token) is None
    with psycopg.connect(dsn) as c:
        unbind_key(c, key)
        revoke_grant(c, principal)
    assert await resolve_event_grant(pool, new_token) is None


async def test_active_key_user_and_organization_membership(access_db):
    pool, dsn, org = access_db
    principal = uuid4()
    with psycopg.connect(dsn) as c:
        token, key, user = seed_runtime_key(c, org)
        set_grant(
            c,
            principal,
            key,
            org,
            scopes=['events:emit'],
            sources=['/claims/issue'],
        )
    grant = await resolve_event_grant(pool, token, 'events:emit')
    assert grant.organization_id == org and grant.allows('/claims/issue')
    for statement, reset, args in [
        (
            'UPDATE marie_runtime."user" SET is_active=false WHERE id=%s',
            'UPDATE marie_runtime."user" SET is_active=true WHERE id=%s',
            (user,),
        ),
        (
            "UPDATE marie_runtime.organization_membership SET status='suspended' WHERE user_id=%s",
            "UPDATE marie_runtime.organization_membership SET status='active' WHERE user_id=%s",
            (user,),
        ),
    ]:
        with psycopg.connect(dsn) as c:
            c.execute(statement, args)
        assert await resolve_event_actor(pool, key, 'events:emit') is None
        with psycopg.connect(dsn) as c:
            c.execute(reset, args)
        assert await resolve_event_actor(pool, key, 'events:emit') == grant
    with psycopg.connect(dsn) as c:
        c.execute('DELETE FROM marie_runtime.api_key WHERE id=%s', (key,))
    assert await resolve_event_grant(pool, token) is None


async def test_concurrent_grants_and_subtree_delegation_are_organization_local(
    access_db,
):
    pool, dsn, org = access_db
    key_source = 'https://issuer.example/marie/claims'
    other_org = uuid4()
    with psycopg.connect(dsn) as c:
        c.execute(
            "INSERT INTO marie_runtime.organization(id,owner_id,name,slug) VALUES (%s,%s,'other',%s)",
            (other_org, uuid4(), str(other_org)),
        )
        token, key, _ = seed_runtime_key(c, org)
        other_token, other_key, _ = seed_runtime_key(c, other_org)

    exact = key_source + '/exact'
    subtree = key_source + '/native'
    with psycopg.connect(dsn) as first, psycopg.connect(dsn) as second:
        # Keep the first policy uncommitted while the other account writes its own.
        with first.transaction():
            set_grant(
                first,
                uuid4(),
                key,
                org,
                scopes=['events:publish'],
                sources=[exact],
                source_subtrees=[subtree],
            )
            second.execute("SET LOCAL lock_timeout='2s'")
            set_grant(
                second,
                uuid4(),
                other_key,
                other_org,
                scopes=['events:publish'],
                sources=[exact, subtree + '/other'],
                source_subtrees=[subtree + '/nested'],
            )
            second.commit()
        assert set(
            first.execute(
                'SELECT organization_id,producer_kind FROM marie_scheduler.event_bus_source WHERE source=%s',
                (exact,),
            ).fetchall()
        ) == {(org, 'external'), (other_org, 'external')}

    grant = await resolve_event_grant(pool, token, 'events:publish')
    other = await resolve_event_grant(pool, other_token, 'events:publish')
    assert grant.allows(subtree + '/sub') and grant.allows(exact)
    assert not grant.allows(subtree + '-sibling/sub')
    assert not grant.allows(exact + '/sub')
    assert not grant.allows(subtree + '/%2e%2e/admin')
    assert other.allows(exact) and other.allows(subtree + '/nested/sub')
    assert not other.allows(subtree + '/sub')

    with psycopg.connect(dsn) as c:
        _, app_key, _ = seed_runtime_key(c, other_org)
        put = 'SELECT marie_runtime.put_event_access_grant(%s,%s,%s,%s,%s)'
        for uri in (subtree + '/sub', subtree + '/nested-sibling/sub'):
            with (
                pytest.raises(psycopg.Error, match='requires platform authorization'),
                c.transaction(),
            ):
                c.execute(
                    put,
                    grant_parameters(
                        other_org, app_key, None, ['events:publish'], [uri], []
                    ),
                )
        c.execute(
            put,
            grant_parameters(
                other_org,
                app_key,
                None,
                ['events:publish'],
                [subtree + '/nested/sub'],
                [],
            ),
        )


async def test_studio_roles_do_not_self_delegate_and_key_owner_is_enforced(
    access_db,
):
    pool, dsn, org = access_db
    with psycopg.connect(dsn) as c:
        token, key, _ = seed_runtime_key(c, org)
        c.execute(
            "UPDATE marie_runtime.api_key SET roles=ARRAY['events:rules:write'] WHERE id=%s",
            (key,),
        )
    assert await resolve_event_grant(pool, token) is None
    with psycopg.connect(dsn) as c:
        other = uuid4()
        c.execute(
            "INSERT INTO marie_runtime.organization(id,owner_id,name,slug) VALUES (%s,%s,'other',%s)",
            (other, uuid4(), str(other)),
        )
        with pytest.raises(ValueError):
            set_grant(c, uuid4(), key, other, scopes=['events:read'])
    assert await resolve_event_grant(pool, token) is None


async def test_resolver_works_with_read_only_credentials(access_db):
    import hashlib

    from psycopg import sql

    _, dsn, org = access_db
    with psycopg.connect(dsn) as c, c.transaction(force_rollback=True):
        token, key, _ = seed_runtime_key(c, org)
        principal = uuid4()
        set_grant(c, principal, key, org, scopes=['events:read'])
        role = sql.Identifier('event_reader_' + uuid4().hex)
        c.execute(sql.SQL('CREATE ROLE {}').format(role))
        c.execute(sql.SQL('GRANT USAGE ON SCHEMA marie_runtime TO {}').format(role))
        for privileges in (
            'SELECT(id,is_active) ON marie_runtime."user"',
            'SELECT(id,key_hash,enabled,key_type,user_id,organization_id) ON marie_runtime.api_key',
            'SELECT(user_id,organization_id,status) ON marie_runtime.organization_membership',
            'SELECT ON marie_runtime.event_access_grant,marie_runtime.event_access_source,marie_runtime.event_credential_binding',
        ):
            c.execute(sql.SQL('GRANT ' + privileges + ' TO {}').format(role))
        c.execute(sql.SQL('SET LOCAL ROLE {}').format(role))
        result = c.execute(
            'SELECT marie_runtime.event_access_for_token(%s,%s)',
            (hashlib.sha256(token.encode()).hexdigest(), 'events:read'),
        ).fetchone()[0]
        assert result['principal_id'] == str(principal)


async def test_database_grant_refuses_scheduler_org_source(access_db):
    from psycopg.types.json import Jsonb

    _, dsn, org = access_db
    with psycopg.connect(dsn) as c:
        _, key, _ = seed_runtime_key(c, org)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(
                "SELECT marie_runtime.put_event_access_grant(%s,%s,%s,ARRAY['events:emit'],%s)",
                (
                    org,
                    key,
                    uuid4(),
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
