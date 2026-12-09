import asyncio
from dataclasses import replace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from marie.auth.api_key_manager import APIKeyManager
from marie.auth.auth_bearer import TokenBearer
from marie.messaging.events import EventMessage
from marie.messaging.grpc_event_broker import GrpcEventBroker
from marie.messaging.grpc_event_service import EventStreamServicer


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr(APIKeyManager, '_keys', {})


def key(name='operator', **policy):
    value = 'mas_' + name[0] * 54
    APIKeyManager.add_key(dict(name=name, api_key=value, **policy))
    return value


def test_runtime_key_policy_is_explicit_and_fabric_scoped():
    token = key(scopes=['runtime-observability'], allowed_fabrics=['fabric-a'])
    assert APIKeyManager.can_observe_runtime(token, 'fabric-a')
    assert not APIKeyManager.can_observe_runtime(token, 'fabric-b')
    assert not APIKeyManager.can_observe_runtime(token, 'fabric-a', tenant_id='org')
    assert not APIKeyManager.can_observe_runtime(key('inference'), 'fabric-a')


def test_duplicate_key_does_not_disclose_token():
    token = key()
    with pytest.raises(ValueError) as caught:
        APIKeyManager.add_key(dict(name='other', api_key=token))
    assert token not in str(caught.value)


@pytest.mark.asyncio
async def test_missing_token_is_401():
    with pytest.raises(HTTPException) as caught:
        await TokenBearer()(Request({'type': 'http', 'headers': []}))
    assert caught.value.status_code == 401


@pytest.mark.asyncio
async def test_runtime_event_policy_covers_live_replay_and_revocation():
    token = key(scopes=['runtime-observability'], allowed_fabrics=['fabric-a'])
    broker = GrpcEventBroker(ack_timeout_s=0.001, redelivery_check_interval_s=0.01)
    allowed = await broker.register_connection('allowed', api_key=token)
    denied = await broker.register_connection('denied')
    event = EventMessage(
        id='e',
        jobid='gateway',
        jobtag='',
        status='',
        timestamp=1,
        api_key='internal-topic',
        event='llm.dispatch.runtime.snapshot',
        payload={'fabric_group_id': 'fabric-a'},
        source='gateway://control-plane',
    )
    await broker.publish_event_message(event)
    for connection in ['allowed', 'denied']:
        await broker.subscribe(
            connection, connection, {'internal-topic'}, set(), {}, last_sequence_num=0
        )
    assert denied.empty()
    assert not allowed.empty()
    envelope = allowed.get_nowait()
    assert (
        EventStreamServicer(broker)._build_event_message(envelope).event.event.api_key
        == ''
    )
    replay, _, _ = await broker.get_replay_buffer('internal-topic', 0, 10)
    assert replay == []
    replay, _, _ = await broker.get_replay_buffer(
        'internal-topic', 0, 10, api_key=token
    )
    assert len(replay) == 1
    await broker.publish_event_message(
        replace(event, payload={'fabric_group_id': 'fabric-b'})
    )
    assert allowed.empty() and denied.empty()
    APIKeyManager._keys[token]['enabled'] = False
    await broker.start()
    await asyncio.sleep(0.04)
    await broker.stop()
    assert allowed.empty()


@pytest.mark.asyncio
async def test_heartbeat_does_not_emit_credential_topics():
    broker = GrpcEventBroker()
    token = key()
    event = EventMessage(
        id='e',
        jobid='',
        jobtag='',
        status='',
        timestamp=1,
        api_key=token,
        event='ordinary',
        payload={},
        source='gateway://control-plane',
    )
    await broker.publish_event_message(event)
    queue = asyncio.Queue()
    service = EventStreamServicer(broker, heartbeat_interval_s=0.001)
    task = asyncio.create_task(service._heartbeat_loop('fixture', queue))
    _, message = await asyncio.wait_for(queue.get(), 0.1)
    task.cancel()
    await task
    assert token not in str(message)


@pytest.mark.asyncio
async def test_grpc_standalone_replay_auth_and_subscription_event_filters():
    from marie.proto import event_stream_pb2 as pb2

    token = key(scopes=['runtime-observability'], allowed_fabrics=['fabric-a'])
    broker = GrpcEventBroker()
    event = EventMessage(
        id='e',
        jobid='',
        jobtag='',
        status='',
        timestamp=1,
        api_key='system:gateway',
        event='engine.event',
        payload={
            'event_type': 'llm.dispatch.runtime.snapshot',
            'fabric_group_id': 'fabric-a',
        },
        source='gateway://control-plane',
    )
    await broker.publish_event_message(event)
    service = EventStreamServicer(broker)
    for credential, count in [(token, 1), ('', 0)]:
        context = type(
            'Context',
            (),
            {
                'invocation_metadata': lambda self: [
                    ('authorization', 'Bearer ' + credential)
                ]
            },
        )()
        result = await service.GetReplayBuffer(
            pb2.ReplayRequest(
                topic='system:gateway', from_sequence_num=0, max_events=10
            ),
            context,
        )
        assert len(result.events) == count
        assert token not in str(result)
    queue = await broker.register_connection('filtered', api_key=token)
    await broker.subscribe(
        'filtered',
        'filtered',
        {'system:gateway'},
        {'different.event'},
        {},
        last_sequence_num=0,
    )
    assert queue.empty()
    await broker.subscribe('filtered', 'filtered2', {'*'}, set(), {})
    await broker.publish_event_message(
        replace(
            event,
            payload={
                'event_type': 'llm.dispatch.runtime.snapshot',
                'fabric_group_id': 'fabric-b',
            },
        )
    )
    assert queue.empty()


@pytest.mark.asyncio
async def test_queued_envelope_is_reauthorized_before_serialization():
    token = key(scopes=['runtime-observability'], allowed_fabrics=['fabric-a'])
    broker = GrpcEventBroker()
    queue = await broker.register_connection('connection', api_key=token)
    await broker.subscribe('connection', 'subscription', {'*'}, set(), {})
    event = EventMessage(
        id='e',
        jobid='',
        jobtag='',
        status='',
        timestamp=1,
        api_key='system:gateway',
        event='engine.event',
        payload={
            'event_type': 'llm.dispatch.runtime.snapshot',
            'fabric_group_id': 'fabric-a',
        },
        source='gateway://control-plane',
    )
    await broker.publish_event_message(event)
    envelope = queue.get_nowait()
    assert await broker.authorize_stream_write('connection', envelope)
    APIKeyManager._keys[token]['enabled'] = False
    assert not await broker.authorize_stream_write('connection', envelope)


@pytest.mark.asyncio
async def test_tenant_fanout_and_redelivery_poll_without_grant_queries():
    from uuid import uuid4

    org, tenant, workspace = (str(uuid4()) for _ in range(3))
    token = 'mas_' + 'a' * 54
    topic = f'tenant:{tenant}'
    grant = dict(
        principal_id=org,
        credential_id=org,
        user_id=org,
        organization_id=org,
        tenant_id=tenant,
        workspace_id=workspace,
        scopes=['events:read'],
        sources=[],
        source_subtrees=[],
    )

    class GrantDatabase:
        calls = 0
        active = True
        blocked = False
        lookup_started = asyncio.Event()
        release_lookup = asyncio.Event()

        async def fetchval(self, sql, *args):
            self.calls += 1
            if self.blocked:
                self.lookup_started.set()
                await self.release_lookup.wait()
            assert not broker._lock.locked()
            return grant if self.active else None

    db = GrantDatabase()
    broker = GrpcEventBroker(ack_timeout_s=10, redelivery_check_interval_s=0.001)
    broker.scope_database = db
    queue = await broker.register_connection('connection', api_key=token)
    await broker.subscribe('connection', 'one', {topic})
    await broker.subscribe('connection', 'two', {topic})
    before_fanout = db.calls
    event = EventMessage(
        id='one',
        source='urn:test',
        api_key=topic,
        jobid='',
        event='test',
        jobtag='',
        status='',
        timestamp=1,
        payload={},
        scope='TENANT',
        organization_id=org,
        tenant_id=tenant,
        workspace_id=workspace,
    )
    for _ in range(5):
        await broker.publish_event_message(event)
    await broker.publish_event_message(replace(event, workspace_id=str(uuid4())))
    await broker.start()
    try:
        await asyncio.sleep(0.015)
    finally:
        await broker.stop()
    assert queue.qsize() == 10
    assert db.calls == before_fanout

    replay, head, more = await broker.get_replay_buffer(topic, 0, 2, api_key=token)
    assert [entry.sequence_num for entry in replay] == [1, 2]
    assert head == 5 and more
    assert db.calls == before_fanout + 1
    assert await broker.subscribe(
        'connection', 'three', {topic}, last_sequence_num=5
    ) == (5, 5)
    broker._max_in_flight = 1
    await broker.publish_event_message(event)
    controls = []
    envelopes = []
    while not queue.empty():
        frame = queue.get_nowait()
        if isinstance(frame, tuple):
            kind, pressure = frame
            assert kind == 'backpressure'
            controls.append(pressure)
        else:
            envelopes.append(frame)
    assert controls
    assert (
        await broker.stream_backpressure('connection', controls[0])
    ).pending_events >= 5

    db.blocked = True
    replay_task = asyncio.create_task(
        broker.get_replay_buffer(topic, 0, 2, api_key=token)
    )
    await asyncio.wait_for(db.lookup_started.wait(), 1)
    try:
        await asyncio.wait_for(broker.register_connection('another'), 1)
        db.active = False
    finally:
        db.release_lookup.set()
    assert await replay_task == ([], 0, False)
    assert await broker.stream_replay_head('connection', 'three', 5) == 0
    assert await broker.stream_backpressure('connection', controls[1]) is None
    assert not await broker.authorize_stream_write('connection', envelopes[0])
