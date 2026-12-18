from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import psycopg
from fastapi import FastAPI
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.events.access import resolve_event_grant
from marie.events.gateway import register_event_routes
from marie.events.manage_access import bind_key, revoke_grant, set_grant
from marie.events.webhook_sources import provision_source, set_source_enabled
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.runtime_identity import seed_runtime_key


async def test_studio_manages_organization_grants(event_database, monkeypatch):
    dsn, org = event_database
    org_b, foreign_principal = uuid4(), uuid4()
    with psycopg.connect(dsn) as conn:
        token, key, actor = seed_runtime_key(conn, org)
        conn.execute(
            "UPDATE marie_runtime.event_credential SET name='Extraction service' WHERE id=%s",
            (key,),
        )
        replacement_token, replacement, _ = seed_runtime_key(conn, org, user_id=actor)
        conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other','other',%s)",
            (org_b, uuid4()),
        )
        _, foreign, _ = seed_runtime_key(conn, org_b)
        set_grant(conn, foreign_principal, foreign, org_b, scopes=['events:read'])
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    service = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key(
        dict(name='studio', api_key=service, scopes=['event-management'])
    )
    headers = {
        'Authorization': 'Bearer ' + service,
        'X-Marie-Organization-ID': str(org),
        'X-Marie-Actor-ID': str(actor),
    }
    pool = AsyncPostgresConnectionPool()
    settings = conninfo_to_dict(dsn)
    await pool.initialize(
        dict(
            host=settings['host'],
            port=settings['port'],
            user=settings['user'],
            password='',
            database=settings['dbname'],
        ),
        row_factory=tuple_row,
        autocommit=True,
    )
    app = FastAPI()

    async def capture_submission(registration, body):
        return {'registration': registration, 'reference': body['ref_id']}

    register_event_routes(
        app, lambda: SimpleNamespace(pool=pool), submit_workflow=capture_submission
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://local/api/events/'
        ) as client:
            assert (await client.get('access', headers=headers)).status_code == 403
            with psycopg.connect(dsn) as conn:
                conn.execute(
                    "UPDATE marie_runtime.organization_membership SET role='owner' WHERE organization_id=%s AND user_id=%s",
                    (org, actor),
                )
            inventory = (await client.get('access', headers=headers)).json()
            issued = await client.post('access/credentials', headers=headers, json={'name': 'Service'})
            assert issued.status_code == 200
            assert issued.headers['cache-control'] == 'no-store'
            assert issued.json()['key'].startswith('mev_')
            assert issued.json()['key'] not in (await client.get('access', headers=headers)).text
            assert inventory['grants'] == []
            assert {r['id'] for r in inventory['keys']} == {str(key), str(replacement)}
            assert {
                'id': str(key),
                'name': 'Extraction service',
                'enabled': True,
            } in inventory['keys']
            assert all(set(k) == {'id', 'name', 'enabled'} for k in inventory['keys'])

            async def put(key_id, policy):
                return await client.put(
                    f'access/keys/{key_id}', json=policy, headers=headers
                )

            async def publish(source: str, occurrence: str) -> httpx.Response:
                return await client.post(
                    'put',
                    headers={
                        'Authorization': 'Bearer ' + token,
                        'Content-Type': 'application/cloudevents+json',
                    },
                    json={
                        'specversion': '1.0',
                        'source': source,
                        'id': occurrence,
                        'type': 'sample.completed',
                    },
                )

            source = f'urn:marie:organization:{org}:extraction'
            policy = {
                'scopes': ['events:publish'],
                'sources': [source],
            }
            writes = await asyncio.gather(*(put(key, policy) for _ in range(5)))
            assert all(r.status_code == 200 for r in writes), [r.text for r in writes]
            initial = writes[0].json()
            principal = UUID(initial['id'])
            assert all(r.json() == initial for r in writes)
            assert initial == dict(
                id=str(principal),
                key_ids=[str(key)],
                enabled=True,
                operator_disabled=False,
                **policy,
            )
            assert (await resolve_event_grant(pool, token, 'events:publish')).allows(
                source
            )
            first_event = await publish(source, 'initial')
            assert (
                first_event.status_code == 200
                and first_event.json()['status'] == 'accepted'
            )
            assert (
                await client.get('access', headers={'Authorization': 'Bearer ' + token})
            ).status_code == 403
            assert (
                await client.put(
                    f'access/keys/{key}',
                    json=policy,
                    headers={'Authorization': 'Bearer ' + token},
                )
            ).status_code == 403
            assert (
                await client.post(
                    f'access/{principal}/revoke',
                    headers={'Authorization': 'Bearer ' + token},
                )
            ).status_code == 403

            assert (await put(key, dict(policy, source_subtrees=[]))).status_code == 400
            for forbidden in (
                dict(policy, sources=[f'urn:marie:organization:{org_b}:private']),
                dict(policy, sources=['https://unverified.example/scanner']),
                dict(
                    scopes=['events:read'],
                    sources=['https://unverified.example/scanner'],
                ),
            ):
                assert (await put(key, forbidden)).status_code == 403
            assert (await put(foreign, policy)).status_code == 404
            assert (
                await client.post(f'access/{foreign_principal}/revoke', headers=headers)
            ).status_code == 404
            assert (await client.get('access', headers=headers)).json()['grants'] == [
                initial
            ]

            native_source = f'https://workflow.example/{org}/native'
            async with pool.acquire() as conn:
                workflow_id = await provision_source(
                    conn,
                    'sample-native',
                    'workflow',
                    dict(
                        source=native_source,
                        type='example.completed',
                        queue='sample',
                        planner='sample',
                        node='sample',
                        publisher_principal_id=str(principal),
                        input_path='$.output',
                    ),
                    organization_id=org,
                )
            native_policy = dict(scopes=['events:emit'], sources=[native_source])
            assert (await put(key, native_policy)).status_code == 200
            assert (await put(replacement, native_policy)).status_code == 403
            assert (
                await put(key, dict(scopes=['events:publish'], sources=[native_source]))
            ).status_code == 403
            assert (await resolve_event_grant(pool, token, 'events:emit')).allows(
                native_source
            )

            mixed = dict(
                scopes=['events:publish', 'events:emit'],
                sources=[source, native_source],
            )
            assert (await put(key, mixed)).status_code == 200
            # Both CLI and Studio retain the native producer kind on a mixed grant.
            with psycopg.connect(dsn) as conn:
                set_grant(conn, principal, key, org, **mixed)
            for occurrence, expected_status in ((source, 200), (native_source, 403)):
                published = await publish(occurrence, 'once')
                assert published.status_code == expected_status, published.text
            assert (await resolve_event_grant(pool, token, 'events:emit')).allows(
                native_source
            )

            async def submit_workflow() -> httpx.Response:
                return await client.post(
                    f'workflows/{workflow_id}/submit',
                    headers={'Authorization': 'Bearer ' + token},
                    json={'ref_id': 'doc-7', 'ref_type': 'invoice'},
                )

            assert (
                await client.post(f'access/{principal}/revoke', headers=headers)
            ).status_code == 200
            async with pool.acquire() as conn:
                assert await set_source_enabled(
                    conn, workflow_id, False, organization_id=org
                )
            assert (await put(replacement, native_policy)).status_code == 403
            assert (await put(key, mixed)).status_code == 200
            assert (await submit_workflow()).status_code == 404
            async with pool.acquire() as conn:
                assert await set_source_enabled(
                    conn, workflow_id, True, organization_id=org
                )
            submitted = await submit_workflow()
            assert submitted.status_code == 200, submitted.text
            assert submitted.json()['registration']['credential_id'] == str(key)
            assert submitted.json()['registration']['registration_id'] == str(
                workflow_id
            )

            exact = 'https://example.test/verified/scanner'
            delegated = {'scopes': ['events:publish'], 'sources': [exact, source]}
            async with pool.acquire() as conn:
                await provision_source(
                    conn,
                    'scanner',
                    'external',
                    {'source': exact},
                    organization_id=org_b,
                )
            assert (await put(key, delegated)).status_code == 403
            async with pool.acquire() as conn:
                registration_id = await provision_source(
                    conn, 'scanner', 'external', {'source': exact}, organization_id=org
                )
            with psycopg.connect(dsn) as conn:
                bind_key(conn, principal, replacement)
            edited = (await put(replacement, delegated)).json()
            assert edited['id'] == str(principal)
            assert set(edited['key_ids']) == {str(key), str(replacement)}
            assert (
                await put(key, dict(delegated, sources=[exact + '/one']))
            ).status_code == 403
            for bearer in (token, replacement_token):
                grant = await resolve_event_grant(pool, bearer, 'events:publish')
                assert grant.principal_id == principal and grant.allows(exact)
                assert not grant.allows(exact + '/one')
            assert (
                await client.post(f'access/{principal}/revoke', headers=headers)
            ).json() == {'id': str(principal), 'enabled': False}
            assert await resolve_event_grant(pool, token) is None
            assert await resolve_event_grant(pool, replacement_token) is None

            async with pool.acquire() as conn:
                assert await set_source_enabled(
                    conn, registration_id, False, organization_id=org
                )
            # An organization loses the policy only through an explicit edit after restoration.
            assert (
                await put(replacement, {'scopes': ['events:read']})
            ).status_code == 409
            assert (await put(replacement, delegated)).status_code == 200
            assert (await publish(exact, 'restored')).status_code == 403
            assert (await publish(source, 'still-enabled')).status_code == 200
            async with pool.acquire() as conn:
                assert await set_source_enabled(
                    conn, registration_id, True, organization_id=org
                )
            assert (await publish(exact, 'restored')).status_code == 200

            with psycopg.connect(dsn) as conn:
                _, supervisor, _ = seed_runtime_key(conn, org)
                set_grant(conn, uuid4(), supervisor, org, **delegated)
            grant_list = (await client.get('access', headers=headers)).json()['grants']
            supervisor_grant = next(
                g for g in grant_list if str(supervisor) in g['key_ids']
            )
            supervisor_id = supervisor_grant['id']
            assert (
                await client.post(f'access/{supervisor_id}/revoke', headers=headers)
            ).status_code == 200
            restored = await put(supervisor, delegated)
            assert restored.status_code == 200, restored.text
            assert restored.json() == supervisor_grant
            with psycopg.connect(dsn) as conn:
                revoke_grant(conn, UUID(supervisor_id))
            assert (await put(supervisor, delegated)).status_code == 403
            # Organization revocation cannot downgrade an operator lock.
            assert (
                await client.post(f'access/{supervisor_id}/revoke', headers=headers)
            ).status_code == 200
            assert (
                await put(supervisor, {'scopes': ['events:read']})
            ).status_code == 403
            disabled = (await client.get('access', headers=headers)).json()['grants']
            assert (
                next(g for g in disabled if g['id'] == supervisor_id)[
                    'operator_disabled'
                ]
                is True
            )
            with psycopg.connect(dsn) as conn:
                set_grant(conn, UUID(supervisor_id), supervisor, org, **delegated)
            assert (await put(supervisor, delegated)).status_code == 200
    finally:
        await pool.close()
