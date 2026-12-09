from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
from uuid import uuid4

import psycopg
import pytest

from marie.events.access import resolve_event_grant
from marie.events.envelope import Entry, decode_entries
from marie.events.manage_access import set_grant
from marie.events.publish import publish_entries, publish_external_entries
from marie.events.signing_keys import unseal
from marie.events.webhook_sources import (
    list_sources,
    load_webhook,
    provision_source,
    set_source_enabled,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from tests.events.conftest import ORG, SCHEMA
from tests.events.runtime_identity import seed_runtime_key


def external_event(source: str, occurrence: str = 'once') -> list[Entry]:
    event = dict(specversion='1.0', type='data', source=source, id=occurrence)
    return decode_entries(json.dumps(event).encode(), batch=False)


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
    definition = "SELECT pg_get_functiondef('marie_scheduler.event_bus_lock_sources(uuid,text[],boolean)'::regprocedure)"
    before = await source_db.fetchval(definition)
    await source_db.execute(
        (SCHEMA / '106_event_bus.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    assert await source_db.fetchval(definition) == before


@pytest.mark.asyncio
async def test_organization_provider_rotation_revocation_and_ownership(source_db):
    conn = source_db
    second = uuid4()
    await conn.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES($1,'Other',$2,$3)",
        second,
        str(second),
        uuid4(),
    )
    owners = [dict(organization_id=org, self_service=True) for org in (ORG, second)]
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
                conn, owner['organization_id'], [binding.normalize(body)]
            )
            assert (
                result['source']
                == f'urn:marie:webhook:{owner["organization_id"]}:records'
            )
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
            organization_id=second,
            registration_id=first,
            purpose='source',
        )
    with pytest.raises(RuntimeError):
        unseal(
            ciphertext,
            organization_id=ORG,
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
    operator = await provision_source(
        conn,
        'trusted',
        'webhook',
        dict(spec, source='https://provider.example/operators'),
        organization_id=ORG,
        signing_secret=keys[0],
    )
    assert not await set_source_enabled(conn, operator, False, **owners[0])
    with pytest.raises(PermissionError):
        await provision_source(
            conn, 'trusted', 'webhook', spec, **owners[0], signing_secret=keys[0]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('native_first', [True, False])
async def test_native_registration_serializes_against_external_registration_and_publish(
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
        )

    async def external(c: AsyncPostgresConnection):
        await provision_source(
            c,
            'external-' + str(uuid4()),
            'external',
            {'source': uri},
            organization_id=ORG,
        )
        await publish_external_entries(c, ORG, external_event(uri))

    with pytest.raises(PermissionError):
        async with conn.transaction():
            await publish_external_entries(conn, ORG, external_event(uri))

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
            'SELECT id FROM marie_runtime.event_source_registration WHERE organization_id=$1 AND source=$2',
            ORG,
            uri,
        )
        assert await set_source_enabled(conn, registration, False, organization_id=ORG)
        with pytest.raises(PermissionError):
            async with conn.transaction():
                await publish_external_entries(conn, ORG, external_event(uri))
    for reserved in ('urn:marie:review:any', 'urn:marie:webhook:any'):
        with pytest.raises(PermissionError):
            await publish_external_entries(conn, ORG, external_event(reserved))
        with pytest.raises(PermissionError):
            await provision_source(
                conn,
                'blocked',
                'workflow',
                dict(spec, source=reserved),
                organization_id=ORG,
            )


async def test_shared_external_registration_uses_authenticated_organization(
    source_db, event_database
):
    conn = source_db
    dsn, org = event_database
    other_org = uuid4()
    uri = 'https://partner.example/' + uuid4().hex
    alias = uuid4().hex
    with psycopg.connect(dsn) as c:
        c.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other',%s,%s)",
            (other_org, str(other_org), uuid4()),
        )
        credentials = [seed_runtime_key(c, owner) for owner in (org, org, other_org)]

    # The second account can register the same alias and URI before the first commits.
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as raw:
        other = AsyncPostgresConnection(raw)
        async with conn.transaction(), other.transaction():
            first_id = await provision_source(
                conn, alias, 'external', {'source': uri}, organization_id=org
            )
            await other.execute("SET LOCAL lock_timeout='2s'")
            second_id = await provision_source(
                other, alias, 'external', {'source': uri}, organization_id=other_org
            )
    assert first_id != second_id
    for owner, registration in ((org, first_id), (other_org, second_id)):
        sources = await list_sources(conn, organization_id=owner, kind='external')
        assert [source['id'] for source in sources if source['alias'] == alias] == [
            str(registration)
        ]
    with pytest.raises(PermissionError):
        await provision_source(
            conn,
            alias,
            'webhook',
            dict(type='partner', id_path='$.id', data_path='$.data'),
            organization_id=org,
            self_service=True,
            signing_secret='organization-test-key',
        )
    with psycopg.connect(dsn) as c:
        for (_, key, _), owner in zip(credentials, (org, org, other_org)):
            set_grant(c, uuid4(), key, owner, scopes=['events:publish'], sources=[uri])

    receipts = []
    for (token, _, _), owner in zip(credentials, (org, org, other_org)):
        grant = await resolve_event_grant(conn, token, 'events:publish')
        assert grant.organization_id == owner and grant.allows(uri)
        [receipt] = await publish_external_entries(
            conn, grant.organization_id, external_event(uri)
        )
        receipts.append(receipt)
    assert [r['status'] for r in receipts] == ['accepted', 'duplicate', 'accepted']
    assert receipts[0]['event_id'] == receipts[1]['event_id'] != receipts[2]['event_id']

    assert not await set_source_enabled(
        conn, first_id, False, organization_id=other_org
    )
    assert await set_source_enabled(conn, first_id, False, organization_id=org)
    with pytest.raises(PermissionError):
        await publish_external_entries(conn, org, external_event(uri, 'next'))
    [receipt] = await publish_external_entries(
        conn, other_org, external_event(uri, 'next')
    )
    assert receipt['status'] == 'accepted'
    assert await set_source_enabled(conn, first_id, True, organization_id=org)
    [receipt] = await publish_external_entries(conn, org, external_event(uri, 'next'))
    assert receipt['status'] == 'accepted'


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
            assert binding.organization_id == ORG
            assert binding.authenticated(
                raw,
                'sha256=' + hmac.digest(b'org-provider-test-key', raw, 'sha256').hex(),
            )
            [receipt] = await publish_entries(
                source_db,
                binding.organization_id,
                [binding.normalize(raw)],
            )
            assert receipt['status'] == status
    assert await source_db.fetchrow(
        'SELECT scope,organization_id FROM marie_scheduler.event_bus_readable WHERE event_id=$1',
        receipt['event_id'],
    ) == ('ORGANIZATION', ORG)
