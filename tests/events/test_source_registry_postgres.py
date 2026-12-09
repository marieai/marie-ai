from __future__ import annotations

import asyncio
import base64
import hmac
import os
from uuid import uuid4

import psycopg
import pytest

from marie.events.publish import publish_entries
from marie.events.signing_keys import unseal
from marie.events.webhook_sources import (
    authorize_external_sources,
    list_sources,
    load_webhook,
    provision_source,
    set_source_enabled,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from tests.events.conftest import ORG, SCHEMA, TENANT


@pytest.fixture
async def source_db(event_database, monkeypatch):
    monkeypatch.setenv(
        'MARIE_EVENT_WEBHOOK_MASTER_KEY',
        base64.urlsafe_b64encode(os.urandom(32)).decode(),
    )
    async with await psycopg.AsyncConnection.connect(
        event_database[0], autocommit=True
    ) as raw:
        conn = AsyncPostgresConnection(raw)
        for name in ('110_event_target_registry.sql', '111_event_source_registry.sql'):
            await conn.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
        yield conn


@pytest.mark.asyncio
async def test_reinstall_preserves_source_authorization(source_db):
    definition = "SELECT pg_get_functiondef('marie_scheduler.event_bus_lock_entries(uuid,uuid,jsonb)'::regprocedure)"
    before = await source_db.fetchval(definition)
    await source_db.execute(
        (SCHEMA / '106_event_bus.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    assert await source_db.fetchval(definition) == before


@pytest.mark.asyncio
async def test_tenant_provider_rotation_revocation_and_ownership(source_db):
    conn = source_db
    second = uuid4()
    await conn.execute(
        "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES($1,$2,'Other',$3)",
        second,
        ORG,
        str(second),
    )
    owners = [
        dict(organization_id=ORG, tenant_id=t, self_service=True)
        for t in (TENANT, second)
    ]
    spec = dict(type='provider.updated', id_path='$.occurrence', data_path='$.payload')
    keys = ['first-provider-key', 'second-provider-key']
    first, other = [
        await provision_source(
            conn, 'records', 'webhook', spec, **owner, signing_secret=key
        )
        for owner, key in zip(owners, keys)
    ]
    assert first != other
    body = b'{"occurrence":"instance-1","payload":{"exact":3.0000000000000000001}}'

    def signature(key: str) -> str:
        return 'sha256=' + hmac.digest(key.encode(), body, 'sha256').hex()

    for id_, owner, key, other_key in zip((first, other), owners, keys, reversed(keys)):
        async with conn.transaction():
            binding = await load_webhook(conn, id_)
            assert binding.authenticated(body, signature(key))
            assert not binding.authenticated(body, signature(other_key))
            [result] = await publish_entries(
                conn, ORG, owner['tenant_id'], [binding.normalize(body)]
            )
            assert result['source'] == f'urn:marie:webhook:{owner["tenant_id"]}:records'
            assert result['status'] == 'accepted'
        assert key not in repr(binding)
        [descriptor] = await list_sources(conn, **owner)
        assert descriptor['id'] == str(id_)
        assert key not in str(descriptor) and 'ciphertext' not in str(descriptor)
    ciphertext = await conn.fetchval(
        'SELECT signing_ciphertext FROM marie_runtime.event_source_registration WHERE id=$1',
        first,
    )
    assert keys[0].encode() not in ciphertext
    with pytest.raises(RuntimeError):
        unseal(
            ciphertext,
            organization_id=ORG,
            tenant_id=second,
            registration_id=other,
            purpose='source',
        )
    with pytest.raises(RuntimeError):
        unseal(
            ciphertext,
            organization_id=ORG,
            tenant_id=TENANT,
            registration_id=first,
            purpose='target',
        )
    assert (
        await provision_source(
            conn,
            'records',
            'webhook',
            spec,
            **owners[0],
            signing_secret='rotated-provider-key',
        )
        == first
    )
    binding = await load_webhook(conn, first)
    assert binding.authenticated(body, signature('rotated-provider-key'))
    assert not binding.authenticated(body, signature(keys[0]))
    assert not await set_source_enabled(conn, other, False, **owners[0])
    assert await set_source_enabled(conn, first, False, **owners[0])
    assert await load_webhook(conn, first) is None
    assert await load_webhook(conn, other)
    assert await set_source_enabled(conn, first, True, **owners[0])
    with pytest.raises(PermissionError):
        await provision_source(
            conn,
            'custom',
            'webhook',
            dict(spec, source='https://other.example'),
            **owners[0],
            signing_secret=keys[0],
        )
    with pytest.raises(PermissionError):
        await provision_source(
            conn,
            'custom',
            'webhook',
            spec,
            **owners[0],
            workspace_id=uuid4(),
            signing_secret=keys[0],
        )
    operator = await provision_source(
        conn,
        'trusted',
        'webhook',
        dict(spec, source='https://provider.example/operators'),
        organization_id=ORG,
        tenant_id=TENANT,
        signing_secret=keys[0],
    )
    assert not await set_source_enabled(conn, operator, False, **owners[0])
    with pytest.raises(PermissionError):
        await provision_source(
            conn, 'trusted', 'webhook', spec, **owners[0], signing_secret=keys[0]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('native_first', [True, False])
async def test_every_source_reservation_serializes_against_external_publish(
    source_db, event_database, native_first
):
    conn = source_db
    uri = 'https://provider.example/race/' + str(uuid4())
    spec = dict(
        type='native',
        queue='extract',
        planner='extract',
        node='Extract',
        target_binding='extract',
        input_path='$.output',
        source=uri,
    )

    async def native(c: AsyncPostgresConnection):
        return await provision_source(
            c,
            'operator-' + str(uuid4()),
            'workflow',
            spec,
            organization_id=ORG,
            tenant_id=TENANT,
        )

    async def external(c: AsyncPostgresConnection):
        await authorize_external_sources(c, ORG, TENANT, [uri])

    first, second = (native, external) if native_first else (external, native)
    async with await psycopg.AsyncConnection.connect(
        event_database[0], autocommit=True
    ) as other:

        async def contender():
            wrapper = AsyncPostgresConnection(other)
            async with wrapper.transaction():
                await second(wrapper)

        async with conn.transaction():
            await first(conn)
            pending = asyncio.create_task(contender())
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(pending), 0.05)
        with pytest.raises((psycopg.errors.InsufficientPrivilege, PermissionError)):
            await pending
    if native_first:
        registration = await conn.fetchval(
            'SELECT id FROM marie_runtime.event_source_registration WHERE source=$1',
            uri,
        )
        assert await set_source_enabled(
            conn, registration, False, organization_id=ORG, tenant_id=TENANT
        )
        with pytest.raises(PermissionError):
            async with conn.transaction():
                await external(conn)
    for reserved in ('urn:marie:review:any', 'urn:marie:webhook:any'):
        with pytest.raises(PermissionError):
            await authorize_external_sources(conn, ORG, TENANT, [reserved])
        with pytest.raises(PermissionError):
            await provision_source(
                conn,
                'blocked',
                'workflow',
                dict(spec, source=reserved),
                organization_id=ORG,
                tenant_id=TENANT,
            )


async def test_shared_external_registration_uses_authenticated_occurrence_tenant(
    source_db, event_database
):
    from marie.events.access import resolve_event_grant
    from marie.events.envelope import decode_entries
    from marie.events.manage_access import set_grant
    from tests.events.studio_identity import install_studio_identity, seed_studio_key

    conn = source_db
    second, other_org, foreign_tenant = uuid4(), uuid4(), uuid4()
    uri = 'https://partner.example/' + uuid4().hex
    alias = uuid4().hex
    registration = await provision_source(
        conn,
        alias,
        'external',
        {'source': uri},
        organization_id=ORG,
    )
    with pytest.raises(PermissionError):
        await provision_source(
            conn,
            alias,
            'webhook',
            dict(type='partner', id_path='$.id', data_path='$.data'),
            organization_id=ORG,
            self_service=True,
            signing_secret='organization-test-key',
        )
    with psycopg.connect(event_database[0]) as c:
        install_studio_identity(c)
        c.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other',%s,%s)",
            (other_org, str(other_org), uuid4()),
        )
        for org, tenant in [(ORG, second), (other_org, foreign_tenant)]:
            c.execute(
                "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Other',%s)",
                (tenant, org, str(tenant)),
            )
        tokens = []
        for tenant in (TENANT, second):
            token, key, _ = seed_studio_key(c, ORG)
            set_grant(c, uuid4(), key, tenant, scopes=['events:publish'], sources=[uri])
            tokens.append(token)
        _, foreign, _ = seed_studio_key(c, other_org)
        with pytest.raises((psycopg.Error, ValueError)), c.transaction():
            set_grant(
                c,
                uuid4(),
                foreign,
                foreign_tenant,
                scopes=['events:publish'],
                sources=[uri],
            )
    for tenant, token in zip((TENANT, second), tokens):
        grant = await resolve_event_grant(conn, token, 'events:publish')
        assert grant.tenant_id == tenant and grant.allows(uri)
        async with conn.transaction():
            await authorize_external_sources(
                conn, grant.organization_id, grant.tenant_id, [uri]
            )
            entries = decode_entries(
                (
                    '{"specversion":"1.0","id":"once","type":"data","source":"'
                    + uri
                    + '"}'
                ).encode(),
                batch=False,
            )
            [receipt] = await publish_entries(
                conn, grant.organization_id, grant.tenant_id, entries
            )
            assert receipt['status'] == 'accepted'
    assert set(
        await conn.fetch(
            'SELECT organization_id,tenant_id FROM marie_scheduler.event_log WHERE source=$1',
            uri,
        )
    ) == {(ORG, TENANT), (ORG, second)}
    with pytest.raises(PermissionError):
        await authorize_external_sources(conn, other_org, foreign_tenant, [uri])
    await set_source_enabled(conn, registration, False, organization_id=ORG)
    with pytest.raises(PermissionError):
        await authorize_external_sources(conn, ORG, TENANT, [uri])


async def test_org_webhook_publishes_without_tenant_and_ignores_payload_owner(
    source_db,
):
    alias = uuid4().hex
    registration = await provision_source(
        source_db,
        alias,
        'webhook',
        dict(
            type='partner.created',
            id_path='$.id',
            data_path='$.data',
        ),
        organization_id=ORG,
        self_service=True,
        signing_secret='org-provider-test-key',
    )
    raw = b'{"id":"one","data":{"tenant_id":"untrusted","organization_id":"other"}}'
    for status in ('accepted', 'duplicate'):
        async with source_db.transaction():
            binding = await load_webhook(source_db, registration)
            assert binding.organization_id == ORG and binding.tenant_id is None
            assert binding.authenticated(
                raw,
                'sha256=' + hmac.digest(b'org-provider-test-key', raw, 'sha256').hex(),
            )
            [receipt] = await publish_entries(
                source_db,
                binding.organization_id,
                binding.tenant_id,
                [binding.normalize(raw)],
            )
            assert receipt['status'] == status
    assert await source_db.fetchrow(
        'SELECT scope,organization_id,tenant_id FROM marie_scheduler.event_log WHERE event_id=$1',
        receipt['event_id'],
    ) == ('ORGANIZATION', ORG, None)


async def test_retained_suspension_occurrence_survives_inactive_tenant(source_db):
    from marie.events.publish import publish_organization

    tenant = uuid4()
    await source_db.execute(
        "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES($1,$2,'Archived',$3)",
        tenant,
        ORG,
        str(tenant),
    )
    uri = f'urn:marie:suspension:{ORG}:{tenant}'
    await source_db.execute(
        "INSERT INTO marie_scheduler.event_bus_source(source,source_digest,organization_id,tenant_id) VALUES ($1,sha256(convert_to($1,'UTF8')),$2,$3)",
        uri,
        ORG,
        tenant,
    )
    await source_db.execute(
        "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=$1", tenant
    )
    receipt = await publish_organization(
        source_db,
        organization_id=ORG,
        tenant_id=tenant,
        id='continued',
        source=uri,
        type='marie.resume',
    )
    assert receipt['status'] == 'accepted'
    with pytest.raises(PermissionError):
        await authorize_external_sources(source_db, ORG, tenant, [uri])


async def test_only_retained_sources_accept_workspace_qualified_edits(source_db):
    from psycopg.types.json import Jsonb

    workspace, registration = uuid4(), uuid4()
    alias = uuid4().hex
    uri = 'urn:example:' + alias
    spec = dict(
        type='finished',
        planner='extract',
        queue='extract',
        node='page',
        target_binding='extract',
        input_path='$.output',
    )
    restriction = {'tenant_id': str(TENANT), 'workspace_id': str(workspace)}
    owner = dict(organization_id=ORG, tenant_id=TENANT, workspace_id=workspace)
    with pytest.raises(ValueError, match='existing workspace'):
        await provision_source(
            source_db, alias, 'workflow', dict(source=uri, **spec), **owner
        )
    await source_db.execute(
        """INSERT INTO marie_runtime.event_source_registration(id, organization_id, legacy_use_scope, alias, kind, source, spec)
           VALUES ($1,$2,$3,$4,'workflow',$5,$6)""",
        registration,
        ORG,
        Jsonb(restriction),
        alias,
        uri,
        Jsonb(spec),
    )
    assert (
        await provision_source(
            source_db,
            alias,
            'workflow',
            {**spec, 'source': uri, 'type': 'completed'},
            **owner,
        )
        == registration
    )
    assert (
        await source_db.fetchval(
            "SELECT spec->>'type' FROM marie_runtime.event_source_registration WHERE id=$1",
            registration,
        )
        == 'completed'
    )
    assert await set_source_enabled(
        source_db, registration, False, organization_id=ORG, tenant_id=TENANT
    )
