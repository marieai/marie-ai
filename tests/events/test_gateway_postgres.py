"""Exercise the HTTP contract through a real scheduler pool and its LISTEN service."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.events.envelope import BATCH_TYPE, SINGLE_TYPE
from marie.events.gateway import register_event_routes
from marie.events.manage_access import set_grant
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher
from marie.scheduler.services.notification_service import NotificationService
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.runtime_identity import seed_runtime_key


@pytest.mark.parametrize(
    ('prefix', 'scope_field'),
    [
        ('mau_', None),
        ('mas_', 'organization_id'),
        ('mas_', 'tenant_id'),
        ('mas_', 'workspace_id'),
    ],
)
def test_studio_delegation_requires_a_deployment_service_key(
    monkeypatch, prefix, scope_field
):
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    credential = {
        'name': 'studio',
        'api_key': KeyGenerator.generate_key(prefix),
        'scopes': ['event-management'],
    }
    if scope_field:
        credential[scope_field] = str(uuid4())
    with pytest.raises(ValueError, match='deployment service key'):
        APIKeyManager.add_key(credential)
    assert not APIKeyManager.can_delegate_event_management(credential['api_key'])


@pytest.mark.asyncio
async def test_publish_route_archive_replay_and_organization_isolation(
    event_database, monkeypatch
):
    dsn, org = event_database
    cfg = conninfo_to_dict(dsn)
    config = dict(
        hostname=cfg['host'],
        port=cfg['port'],
        database=cfg['dbname'],
        username=cfg['user'],
        password='',
    )
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    source = 'https://claims.example/acme/dag'
    with psycopg.connect(dsn) as conn:
        key, key_id, actor = seed_runtime_key(conn, org)
        set_grant(
            conn,
            uuid4(),
            key_id,
            org,
            scopes=[
                'events:read',
                'events:publish',
                'events:rules:write',
                'events:deliveries:write',
            ],
            sources=[source],
        )
    pool = AsyncPostgresConnectionPool()
    async with AsyncExitStack() as ends:
        await pool.initialize(config, row_factory=tuple_row, autocommit=True)
        ends.push_async_callback(pool.close)
        dispatch = SchedulerTargetDispatcher(None, pool)
        await dispatch.provision('audit', {'type': 'log'}, organization_id=org)
        router = EventRouter(pool, dispatch, poll_seconds=30)
        listener = NotificationService(config)
        listener.register_handler('event_bus', router.wake)
        listener.register_handler('event_delivery', router.wake)
        await listener.start()
        ends.push_async_callback(listener.stop)
        app = FastAPI()
        register_event_routes(app, lambda: router)
        client = await ends.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url='http://gateway.test'
            )
        )
        client.headers['Authorization'] = 'Bearer ' + key
        rule_body = dict(
            name='audit',
            pattern={'type': ['ai.marie.ready.v1']},
            targets=[{'id': 'audit', 'binding': 'audit', 'type': 'log'}],
        )
        rule = await client.post('/api/events/rules', json=rule_body)
        assert rule.status_code == 200, rule.text
        rid = rule.json()['id']
        event = dict(
            specversion='1.0',
            source=source,
            type='ai.marie.ready.v1',
            id='doc.7',
            data={'revision': 7},
        )

        async def put(body, batch=False):
            return await client.post(
                '/api/events/put',
                content=json.dumps(body),
                headers={
                    'Content-Type': (BATCH_TYPE if batch else SINGLE_TYPE)
                    + '; charset=utf-8'
                },
            )

        denied = await put([event, dict(event, source=source + '-sibling')], True)
        assert denied.status_code == 403
        assert (
            await pool.fetchval('SELECT count(*) FROM marie_scheduler.event_log') == 0
        )
        descendant = source + '/new-scanner'
        assert (await put(dict(event, source=descendant))).status_code == 403
        long_source = source + '/' + 'a' * 2048
        long_id = 'é' * 256 + 'a'
        for oversized in (dict(event, source=long_source), dict(event, id=long_id)):
            assert (await put(oversized)).status_code == 400
        reply = await put(
            [
                event,
                event,
                dict(event, data={'revision': 8}),
                dict(event, source=long_source),
                dict(event, id=long_id),
                dict(event, id=None),
            ],
            True,
        )
        assert reply.status_code == 200, reply.text
        receipts = reply.json()['results']
        assert [r['status'] for r in receipts] == [
            'accepted',
            'duplicate',
            'conflict',
            'invalid',
            'invalid',
            'invalid',
        ]
        assert not await pool.fetchval(
            'SELECT EXISTS (SELECT FROM marie_scheduler.event_bus_source WHERE source=$1)',
            descendant,
        )
        assert receipts[0]['event_id'] == receipts[1]['event_id']
        assert (await put(dict(event, data={'revision': 9}))).status_code == 409
        eid, pos = receipts[0]['event_id'], receipts[0]['event_log_id']
        assert (await client.post('/api/events/put', json=event)).status_code == 415
        worker = asyncio.create_task(router.run())
        try:

            async def completions(n, rule_id=rid):
                async with asyncio.timeout(6):
                    while True:
                        result = await client.get(
                            f'/api/events/rules/{rule_id}/deliveries'
                        )
                        assert result.status_code == 200, result.text
                        rows = result.json()
                        if len(rows) == n and all(
                            r['status'] == 'succeeded' for r in rows
                        ):
                            return rows
                        await asyncio.sleep(0.025)

            await completions(1)
            # Now the worker is already listening with a 30-second fallback.
            next_reply = await put(dict(event, id='doc.8'))
            assert next_reply.json()['status'] == 'accepted'
            await completions(2)
            assert (
                await pool.fetchval(
                    "SELECT marie_scheduler.event_bus_archive(now() + interval '1 second',200)"
                )
                >= 1
            )
            trace = await client.get('/api/events/events/' + eid)
            assert trace.status_code == 200, trace.text
            assert trace.json()['payload'] == event and trace.json()['archived'] is True
            assert (await put(event)).json()['event_id'] == eid
            replay = dict(request_id='recover-7', **{'from': pos, 'to': pos})
            a = await client.post(f'/api/events/rules/{rid}/replay', json=replay)
            b = await client.post(f'/api/events/rules/{rid}/replay', json=replay)
            assert a.status_code == 200, a.text
            assert a.json()['id'] == b.json()['id']
            rows = await completions(3)
            assert len({r['id'] for r in rows if r['event_id'] == eid}) == 2
            # A previously authorized target can be revoked between match and dispatch.
            await dispatch.set_enabled('audit', False, organization_id=org)
            bounced = await put(dict(event, id='doc.failed'))
            assert bounced.json()['status'] == 'accepted'
            async with asyncio.timeout(6):
                while not (
                    dead := (await client.get('/api/events/dead-letters')).json()
                ):
                    await asyncio.sleep(0.025)
            failed_id = dead[0]['id']
            await dispatch.set_enabled('audit', True, organization_id=org)
            recovery = {'delivery_id': failed_id, 'request_id': 'operator-repair-1'}
            redrive = await client.post(
                '/api/events/dead-letters/redrive', json=recovery
            )
            assert redrive.status_code == 200, redrive.text
            await completions(4)
            repeated = await client.post(
                '/api/events/dead-letters/redrive', json=recovery
            )
            assert repeated.status_code == 200, repeated.text
            assert len(await completions(4)) == 4
            await pool.execute(
                "UPDATE marie_scheduler.event_bus_quota SET tokens=1, refilled_at=now()+interval '1 hour' WHERE organization_id=$1",
                org,
            )
            limited = await put(
                [dict(event, id='quota-1'), dict(event, id='quota-2')], True
            )
            assert limited.status_code == 429, limited.text
            assert limited.headers['retry-after'] == '1'
            assert (
                await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE ce_id LIKE 'quota-%'"
                )
                == 0
            )
            other = uuid4()
            await pool.execute(
                "INSERT INTO marie_runtime.organization(id,owner_id,name,slug) VALUES ($1,$2,'Other','other')",
                other,
                uuid4(),
            )
            other_principal = uuid4()
            with psycopg.connect(dsn) as conn:
                other_key, other_id, _ = seed_runtime_key(conn, other)
                set_grant(
                    conn, other_principal, other_id, other, scopes=['events:read']
                )
            client.headers['Authorization'] = 'Bearer ' + other_key
            assert (await client.get('/api/events/events/' + eid)).status_code == 404
            assert (await client.get(f'/api/events/rules/{rid}')).status_code == 404
            assert (await put(event)).status_code == 403
            with psycopg.connect(dsn) as conn:
                set_grant(
                    conn,
                    other_principal,
                    other_id,
                    other,
                    scopes=[
                        'events:read',
                        'events:publish',
                        'events:rules:write',
                        'events:deliveries:write',
                    ],
                    sources=[source],
                )
            await dispatch.provision('audit', {'type': 'log'}, organization_id=other)
            other_rule = await client.post('/api/events/rules', json=rule_body)
            assert other_rule.status_code == 200, other_rule.text
            other_rid = other_rule.json()['id']
            assert other_rid != rid
            other_event = dict(event, data={'revision': 101})
            received = await put(other_event)
            assert received.status_code == 200, received.text
            receipt = received.json()
            assert receipt['status'] == 'accepted' and receipt['event_id'] != eid
            assert (await put(other_event)).json()['status'] == 'duplicate'
            other_deliveries = await completions(1, other_rid)
            assert other_deliveries[0]['event_id'] == receipt['event_id']
            await pool.fetchval(
                "SELECT marie_scheduler.event_bus_archive(now() + interval '1 second',200)"
            )
            preview = await client.post(
                f'/api/events/rules/{other_rid}/replay',
                json={'from': pos, 'to': receipt['event_log_id'], 'dry_run': True},
            )
            assert preview.status_code == 200, preview.text
            assert preview.json() == {
                'dry_run': True,
                'matched': 1,
                'sample': [other_event],
            }
            client.headers['Authorization'] = 'Bearer ' + key
            assert (
                await client.get('/api/events/events/' + receipt['event_id'])
            ).status_code == 404
            del client.headers['Authorization']
            assert (await put(event)).status_code == 401
        finally:
            router.stop()
            await asyncio.wait_for(worker, 5)


@pytest.mark.asyncio
async def test_signed_provider_source_publishes_once(event_database, webhook_key):
    import hashlib
    import hmac
    import secrets

    from marie.events.webhook_sources import provision_source

    dsn, org = event_database
    address = conninfo_to_dict(dsn)
    pool = AsyncPostgresConnectionPool()
    secret = secrets.token_hex(32)
    await pool.initialize(
        dict(
            hostname=address['host'],
            port=address['port'],
            username=address['user'],
            password='',
            database=address['dbname'],
        ),
        row_factory=tuple_row,
        autocommit=True,
    )
    try:
        app = FastAPI()
        router = EventRouter(pool, SchedulerTargetDispatcher(None, pool))
        register_event_routes(app, lambda: router)
        async with pool.acquire() as conn, conn.transaction():
            source_id = await provision_source(
                conn,
                'records',
                'webhook',
                dict(
                    source='https://provider.example/records',
                    type='vendor.record.v1',
                    id_path='$.notification_id',
                    data_path='$.record',
                ),
                organization_id=org,
                signing_secret=secret,
            )
        raw = (
            b'{"notification_id":"vendor-9","record":{"balance":945.00000000000000009}}'
        )
        signature = (
            'sha256=' + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
        )
        headers = {'Webhook-Signature': signature, 'Content-Type': 'application/json'}
        path = f'/api/events/webhooks/{source_id}'
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://gateway.test'
        ) as client:
            assert (await client.post(path, content=raw)).status_code == 401
            assert (
                await client.post(
                    path, content=raw, headers={'X-Provider-Signature': signature}
                )
            ).status_code == 401
            assert (
                await client.post(path, content=raw + b' ', headers=headers)
            ).status_code == 401
            accepted = await client.post(path, content=raw, headers=headers)
            assert accepted.status_code == 200, accepted.text
            eid = accepted.json()['event_id']
            duplicate = await client.post(path, content=raw, headers=headers)
            assert (
                duplicate.json()['event_id'] == eid
                and duplicate.json()['status'] == 'duplicate'
            )
            await pool.execute(
                """UPDATE marie_runtime.event_source_registration
                   SET spec=spec || '{"signature_header":"X-Provider-Signature"}'::jsonb
                   WHERE id=$1""",
                source_id,
            )
            assert (
                await client.post(path, content=raw, headers=headers)
            ).status_code == 401
            custom = await client.post(
                path, content=raw, headers={'x-provider-signature': signature}
            )
            assert custom.status_code == 200 and custom.json()['event_id'] == eid
        record = await pool.fetchval(
            'SELECT payload::text FROM marie_scheduler.event_bus_lookup($1,$2)',
            org,
            eid,
        )
        assert '945.00000000000000009' in record
        assert json.loads(record)['id'] == 'vendor-9'
        assert 'notification_id' not in record and 'Signature' not in record
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_studio_manages_subscriptions_on_running_gateways(
    event_database, monkeypatch, webhook_key
):
    import secrets

    dsn, org = event_database
    address = conninfo_to_dict(dsn)
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(
            hostname=address['host'],
            port=address['port'],
            username=address['user'],
            password='',
            database=address['dbname'],
        ),
        row_factory=tuple_row,
        autocommit=True,
    )
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    service = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key(
        dict(name='studio-server', api_key=service, scopes=['event-management'])
    )
    ordinary_service = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key(dict(name='gateway-client', api_key=ordinary_service))
    async with AsyncExitStack() as stack:
        stack.push_async_callback(pool.close)
        clients = []
        for _ in range(2):
            app = FastAPI()
            router = EventRouter(pool, SchedulerTargetDispatcher(None, pool))
            register_event_routes(app, lambda instance=router: instance)
            clients.append(
                await stack.enter_async_context(
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url='http://gateway.test',
                    )
                )
            )
        with psycopg.connect(dsn) as conn:
            token, key_id, user = seed_runtime_key(conn, org)
            set_grant(conn, uuid4(), key_id, org, scopes=['events:read'])

        admin = {
            'Authorization': 'Bearer ' + service,
            'X-Marie-Actor-ID': str(user),
            'X-Marie-Organization-ID': str(org),
        }
        first, second = clients
        assert (
            await first.get('/api/events/targets', headers=admin)
        ).status_code == 403
        await pool.execute(
            "UPDATE marie_runtime.organization_membership SET role='admin' WHERE user_id=$1",
            user,
        )
        for unauthorized in (token, ordinary_service):
            assert (
                await first.get(
                    '/api/events/targets',
                    headers={**admin, 'Authorization': 'Bearer ' + unauthorized},
                )
            ).status_code == 403
        assert (
            await first.get(
                '/api/events/targets',
                headers={**admin, 'X-Marie-Organization-ID': str(uuid4())},
            )
        ).status_code == 403
        assert (await first.post('/api/events/put', headers=admin)).status_code == 403
        assert (
            await first.put(
                '/api/events/targets/new-audit', headers=admin, json={'type': 'log'}
            )
        ).status_code == 200
        for stale_header in (
            'X-Marie-Studio-Tenant',
            'X-Marie-Studio-Workspace',
            'X-Marie-Studio-User',
            'X-Marie-Studio-Organization',
            'X-Marie-Tenant-ID',
            'X-Marie-Workspace-ID',
        ):
            assert (
                await first.put(
                    '/api/events/targets/new-audit',
                    headers={**admin, stale_header: str(uuid4())},
                    json={'type': 'log'},
                )
            ).status_code == 400
        for invalid_headers in (
            [('X-Marie-Actor-ID', str(user))],
            [('X-Marie-Actor-ID', 'invalid'), ('X-Marie-Organization-ID', str(org))],
            [
                ('X-Marie-Actor-ID', str(user)),
                ('X-Marie-Actor-ID', str(uuid4())),
                ('X-Marie-Organization-ID', str(org)),
            ],
        ):
            assert (
                await first.get(
                    '/api/events/targets',
                    headers=[('Authorization', 'Bearer ' + service), *invalid_headers],
                )
            ).status_code == 403
        for selector in ('tenant_id', 'workspace_id', 'tenant_filter'):
            assert (
                await second.get(
                    '/api/events/targets',
                    params={selector: str(uuid4())},
                    headers={'Authorization': 'Bearer ' + token},
                )
            ).status_code == 400
            assert (
                await first.put(
                    '/api/events/targets/new-audit',
                    headers=admin,
                    json={'type': 'log', selector: None},
                )
            ).status_code == 400
        assert (
            await second.get(
                '/api/events/targets',
                headers={
                    'Authorization': 'Bearer ' + token,
                    'X-Marie-Organization-ID': str(uuid4()),
                },
            )
        ).status_code == 400
        a = (await first.get('/api/events/targets', headers=admin)).json()
        b = (await second.get('/api/events/targets', headers=admin)).json()
        assert next(r['id'] for r in a if r['alias'] == 'new-audit') == next(
            r['id'] for r in b if r['alias'] == 'new-audit'
        )
        rule = await first.post(
            '/api/events/rules',
            headers=admin,
            json=dict(
                name='Ops audit',
                pattern={'type': ['test.v1']},
                targets=[dict(type='log', id='ops', binding='new-audit')],
            ),
        )
        assert rule.status_code == 200, rule.text
        path = '/api/events/rules/' + rule.json()['id']
        assert (await second.get(path, headers=admin)).json()['name'] == 'Ops audit'
        assert (
            await second.get(
                path, headers={**admin, 'X-Marie-Studio-Tenant': str(uuid4())}
            )
        ).status_code == 400
        secret = secrets.token_hex(24)
        reply = await first.put(
            '/api/events/sources/webhook/scanner',
            headers=admin,
            json=dict(
                type='scan.v1',
                id_path='$.id',
                data_path='$.data',
                signing_secret=secret,
            ),
        )
        assert reply.status_code == 200, reply.text
        assert (
            await pool.fetchval(
                "SELECT actor_id FROM marie_runtime.event_webhook_secret_history WHERE registration_id=$1",
                UUID(reply.json()['id']),
            )
            == user
        )
        assert (
            await first.put(
                '/api/events/sources/webhook/scanner',
                headers=admin,
                json=dict(
                    type='scan.v1',
                    id_path='$.id',
                    data_path='$.data',
                    signing_secret=secrets.token_hex(24),
                ),
            )
        ).status_code == 403
        listed = await second.get('/api/events/sources', headers=admin)
        assert secret not in listed.text and any(
            entry['id'] == reply.json()['id'] for entry in listed.json()
        )
        assert (await first.post(path + '/disable', headers=admin)).json()[
            'enabled'
        ] is False
        assert (await first.delete(path, headers=admin)).status_code == 200
        await pool.execute(
            "UPDATE marie_runtime.organization_membership SET status='suspended' WHERE user_id=$1",
            user,
        )
        assert (
            await second.get('/api/events/targets', headers=admin)
        ).status_code == 403
