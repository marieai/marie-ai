import asyncio
from contextlib import AsyncExitStack
from types import SimpleNamespace
from uuid import uuid4

import grpc
import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row

from marie.auth.api_key_manager import APIKeyManager
from marie.events.manage_access import set_grant
from marie.events.publish import publish_organization, publish_tenant
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher
from marie.messaging.grpc_event_broker import GrpcEventBroker
from marie.messaging.grpc_event_service import EventStreamServicer
from marie.messaging.worker_targets import WorkerMessagingTargets
from marie.proto import event_stream_pb2 as pb2
from marie.proto import event_stream_pb2_grpc as rpc
from marie.scheduler.services.notification_service import NotificationService
from marie.serve.runtimes.gateway.marie import llm_dispatch_runtime  # noqa: F401
from marie.serve.runtimes.servers.marie_gateway import MarieServerGateway
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.studio_identity import install_studio_identity, seed_studio_key


@pytest.mark.parametrize('organization_subscription', [False, True])
async def test_committed_notifications_reach_only_authorized_streams(
    event_database, monkeypatch, organization_subscription
):
    dsn, _, _ = event_database
    cfg = conninfo_to_dict(dsn)
    config = dict(
        hostname=cfg['host'],
        port=cfg['port'],
        database=cfg['dbname'],
        username=cfg['user'],
        password='',
    )
    org, tenant = uuid4(), uuid4()
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org',%s,%s)",
            (org, str(org), org),
        )
        conn.execute(
            "INSERT INTO marie_runtime.tenant(id,name,slug,organization_id) VALUES (%s,'Tenant',%s,%s)",
            (tenant, str(tenant), org),
        )
        install_studio_identity(conn)
        token, key_id, _ = seed_studio_key(conn, org)
        set_grant(conn, uuid4(), key_id, tenant, scopes=['events:read'])
    monkeypatch.setattr(
        APIKeyManager,
        '_keys',
        {
            name: {
                'enabled': True,
                'scopes': ['runtime-observability'],
                'allowed_fabrics': [name],
            }
            for name in ['east', 'west']
        },
    )
    pool = AsyncPostgresConnectionPool()
    async with AsyncExitStack() as ends:
        await pool.initialize(config, row_factory=tuple_row, autocommit=True)
        ends.push_async_callback(pool.close)
        targets = WorkerMessagingTargets(pool, {'grpc_stream': None})
        dispatch = SchedulerTargetDispatcher(
            None, pool, fabric_group_id='east', messaging_targets=targets
        )
        router = EventRouter(pool, dispatch)
        gateway = object.__new__(MarieServerGateway)
        gateway.messaging_targets = targets
        gateway.llm_dispatch_runtime = SimpleNamespace(
            config=SimpleNamespace(fabric_group_id='east')
        )
        gateway.event_router = router
        gateway.gateway_instance_id = 'gateway-east'
        await gateway._configure_platform_subscriptions()
        owner_tenant = None if organization_subscription else tenant
        await dispatch.provision(
            'stream',
            {'type': 'messaging', 'transport': 'grpc_stream'},
            organization_id=org,
            tenant_id=owner_tenant,
        )
        await router.save_rule(
            org,
            owner_tenant,
            {
                'name': 'tenant-stream',
                'pattern': {},
                'targets': [{'id': 'stream', 'type': 'messaging', 'binding': 'stream'}],
            },
        )
        broker = GrpcEventBroker()
        broker.scope_database = pool
        listener = NotificationService(config)
        listener.register_handler('event_stream_delivery', broker.receive_delivery)
        await listener.start()
        ends.push_async_callback(listener.stop)
        queues = {}
        for name, bearer in [('east', 'east'), ('west', 'west'), ('tenant', token)]:
            queues[name] = await broker.register_connection(name, api_key=bearer)
            await broker.subscribe(name, name, {'*'})
        with pytest.raises(ValueError, match='scope'):
            await broker.subscribe('tenant', 'forbidden', {'platform:east'})
        with pytest.raises(ValueError, match='scope'):
            await broker.subscribe('east', 'other', {f'tenant:{tenant}'})
        await gateway._publish_platform_event(
            'gateway.capacity.exhausted', {'available': 0}
        )
        async with pool.acquire() as conn:
            await publish_tenant(
                conn,
                organization_id=org,
                tenant_id=tenant,
                source=f'/scheduler/{org}',
                id='job-1',
                type='job.completed',
                data={'job_id': 'job-1'},
            )
            if organization_subscription:
                await publish_organization(
                    conn,
                    organization_id=org,
                    source=f'/scheduler/{org}',
                    id='administrative',
                    type='organization.activity',
                    data={'tenant_id': str(tenant)},
                )
        assert all(queue.empty() for queue in queues.values())
        while await router.match_pending():
            pass
        for _ in range(3 if organization_subscription else 2):
            row = await router.claim()
            assert row
            await router.deliver(row)
        platform_msg = await asyncio.wait_for(queues['east'].get(), 3)
        tenant_msg = await asyncio.wait_for(queues['tenant'].get(), 3)
        assert tenant_msg.event.timestamp == await pool.fetchval(
            "SELECT floor(extract(epoch from created_at)*1000)::bigint FROM marie_scheduler.event_delivery WHERE scope='TENANT' AND organization_id=$1",
            org,
        )
        assert (platform_msg.event.event, platform_msg.topic) == (
            'gateway.capacity.exhausted',
            'platform:east',
        )
        assert (tenant_msg.event.event, tenant_msg.topic) == (
            'job.completed',
            f'tenant:{tenant}',
        )
        assert all(queue.empty() for queue in queues.values())
        server = grpc.aio.server()
        rpc.add_EventStreamServiceServicer_to_server(
            EventStreamServicer(broker), server
        )
        port = server.add_insecure_port('127.0.0.1:0')
        await server.start()
        ends.push_async_callback(server.stop, None)
        channel = await ends.enter_async_context(
            grpc.aio.insecure_channel(f'127.0.0.1:{port}')
        )
        stub = rpc.EventStreamServiceStub(channel)
        replay = pb2.ReplayRequest(topic=f'tenant:{tenant}', max_events=10)
        response = await stub.GetReplayBuffer(
            replay, metadata=[('authorization', f'Bearer {token}')]
        )
        assert [item.event.payload['data']['job_id'] for item in response.events] == [
            'job-1'
        ]
        assert response.events[0].event.api_key == f'tenant:{tenant}'
        denied = await stub.GetReplayBuffer(
            replay, metadata=[('authorization', 'Bearer east')]
        )
        assert not denied.events and denied.topic_head == 0
        assert await broker.authorize_stream_write('tenant', tenant_msg)
        with psycopg.connect(dsn) as conn:
            conn.execute(
                'UPDATE marie_studio.api_key SET enabled=false WHERE id=%s', (key_id,)
            )
        assert not await broker.authorize_stream_write('tenant', tenant_msg)
        assert await broker.get_replay_buffer(
            f'tenant:{tenant}', 0, 10, api_key=token
        ) == ([], 0, False)
        assert await broker.get_replay_buffer(
            'platform:east', 0, 10, api_key='west'
        ) == ([], 0, False)
