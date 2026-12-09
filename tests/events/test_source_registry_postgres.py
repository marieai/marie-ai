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
        (SCHEMA / '106_event_bus.sql').read_text().replace('{schema}', 'marie_scheduler')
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
