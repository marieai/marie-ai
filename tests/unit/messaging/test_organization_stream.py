"""Organization ownership of live streams and worker messaging deliveries."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from marie.auth.api_key_manager import APIKeyManager
from marie.messaging import grpc_event_broker as broker_module
from marie.messaging.events import EventMessage
from marie.messaging.grpc_event_broker import EventEnvelope, GrpcEventBroker
from marie.messaging.grpc_event_service import EventStreamServicer
from marie.messaging.rabbit_handler import RabbitMQToastHandler
from marie.messaging.worker_targets import WorkerMessagingTargets

TOKEN = 'mas_' + 'a' * 54
EVENT = {
    'id': 'occurrence',
    'source': 'urn:test:invoices',
    'type': 'invoice.approved',
    'subject': 'invoice-7',
    'fabricgroupid': 'fabric-a',
    'time': '2026-12-09T10:00:00+00:00',
}


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr(APIKeyManager, '_keys', {})


@pytest.fixture
def grants(monkeypatch):
    """Map bearer tokens to the organization their current grant reads."""
    held: dict[str, str] = {}

    async def resolve(db, token, scope=None):
        assert scope == 'events:read'
        org = held.get(token)
        return SimpleNamespace(organization_id=org) if org else None

    monkeypatch.setattr(broker_module, 'resolve_event_grant', resolve)
    return held


def message(org: str, **changes) -> EventMessage:
    return replace(
        EventMessage(
            id='e',
            source='urn:test:invoices',
            api_key=f'organization:{org}',
            jobid='',
            event='invoice.approved',
            jobtag='',
            status='INFO',
            timestamp=1,
            payload={},
            scope='ORGANIZATION',
            organization_id=org,
        ),
        **changes,
    )


def scoped_broker() -> GrpcEventBroker:
    broker = GrpcEventBroker()
    broker.scope_database = object()
    return broker


def test_event_message_carries_organization_ownership_only():
    names = {field.name for field in fields(EventMessage)}
    assert {'scope', 'organization_id', 'fabric_group_id'} <= names
    assert not {'tenant_id', 'workspace_id'} & names


async def test_stream_topic_requires_a_grant_for_that_organization(grants):
    org, other = str(uuid4()), str(uuid4())
    grants[TOKEN] = org
    broker = scoped_broker()
    await broker.register_connection('reader', api_key=TOKEN)
    await broker.register_connection('stranger', api_key='mas_' + 'b' * 54)
    await broker.subscribe('reader', 'own', {f'organization:{org}'})
    for connection, topic in (
        ('reader', f'organization:{other}'),
        ('reader', f'tenant:{org}'),
        ('reader', 'unscoped'),
        ('stranger', f'organization:{org}'),
        ('stranger', '*'),
    ):
        with pytest.raises(ValueError, match='scope is unavailable'):
            await broker.subscribe(connection, f'{connection}-{topic}', {topic})


async def test_organization_event_reaches_only_its_organization(grants):
    org, other = str(uuid4()), str(uuid4())
    grants[TOKEN] = org
    broker = scoped_broker()
    queue = await broker.register_connection('reader', api_key=TOKEN)
    await broker.subscribe('reader', 'topic', {f'organization:{org}'})
    await broker.subscribe('reader', 'wildcard', {'*'})
    await broker.publish_event_message(message(org))
    await broker.publish_event_message(message(other))
    # A mislabelled owner on the granted topic is still withheld.
    await broker.publish_event_message(message(org, organization_id=other))
    assert queue.qsize() == 2
    delivered = [queue.get_nowait() for _ in range(2)]
    assert {e.subscription_id for e in delivered} == {'topic', 'wildcard'}
    assert all(e.event.organization_id == org for e in delivered)

    replay, _, _ = await broker.get_replay_buffer(
        f'organization:{org}', 0, 10, api_key=TOKEN
    )
    assert [stored.event.organization_id for stored in replay] == [org]
    assert await broker.get_replay_buffer(
        f'organization:{other}', 0, 10, api_key=TOKEN
    ) == ([], 0, False)


async def test_revoked_grant_stops_a_queued_organization_event(grants):
    org = str(uuid4())
    grants[TOKEN] = org
    broker = scoped_broker()
    queue = await broker.register_connection('reader', api_key=TOKEN)
    await broker.subscribe('reader', 'topic', {f'organization:{org}'})
    await broker.publish_event_message(message(org))
    await broker.publish_event_message(message(org))
    first, second = queue.get_nowait(), queue.get_nowait()
    assert await broker.authorize_stream_write('reader', first)
    grants[TOKEN] = str(uuid4())
    assert not await broker.authorize_stream_write('reader', second)


async def test_scoped_broker_rejects_unowned_and_retired_scopes():
    broker = scoped_broker()
    org = str(uuid4())
    for scope in (None, 'TENANT'):
        with pytest.raises(ValueError, match='explicit ownership'):
            await broker.publish_event_message(message(org, scope=scope))


async def test_unscoped_broker_keeps_owner_namespaces_reserved():
    broker = GrpcEventBroker()
    await broker.register_connection('legacy', api_key=None)
    await broker.subscribe('legacy', 'addressed', {'project-1'})
    for topic in (f'organization:{uuid4()}', f'tenant:{uuid4()}', 'platform:fabric-a'):
        with pytest.raises(ValueError, match='scope is unavailable'):
            await broker.subscribe('legacy', topic, {topic})


async def test_platform_stream_still_requires_fabric_observability():
    token = 'mas_' + 'o' * 54
    APIKeyManager.add_key(
        dict(
            name='operator',
            api_key=token,
            scopes=['runtime-observability'],
            allowed_fabrics=['fabric-a'],
        )
    )
    broker = GrpcEventBroker()
    queue = await broker.register_connection('operator', api_key=token)
    await broker.subscribe('operator', 'fabric', {'platform:fabric-a'})
    with pytest.raises(ValueError, match='scope is unavailable'):
        await broker.subscribe('operator', 'other', {'platform:fabric-b'})
    platform = message(
        '',
        api_key='platform:fabric-a',
        scope='PLATFORM',
        organization_id=None,
        fabric_group_id='fabric-a',
    )
    await broker.publish_event_message(platform)
    assert queue.get_nowait().event.fabric_group_id == 'fabric-a'


@pytest.mark.parametrize('org', [None, str(uuid4())])
async def test_committed_delivery_is_published_to_its_owner_topic(org):
    broker = scoped_broker()
    record = {'event': EVENT, 'input': {'total': 4}, 'org': org, 'time': 1700000000000}
    database = SimpleNamespace(fetchval=AsyncMock(return_value=json.dumps(record)))
    broker.scope_database = database
    published = AsyncMock()
    broker.publish_event_message = published
    await broker.receive_delivery({'delivery_id': str(uuid4())})
    sql = database.fetchval.await_args.args[0]
    assert "d.scope='ORGANIZATION'" in sql and "d.scope='PLATFORM'" in sql
    assert not {'tenant', 'workspace', 'TENANT'} & set(
        sql.replace(',', ' ').replace('.', ' ').replace("'", ' ').split()
    )
    sent = published.await_args.args[0]
    assert (sent.scope, sent.api_key, sent.organization_id) == (
        ('ORGANIZATION', f'organization:{org}', org)
        if org
        else ('PLATFORM', 'platform:fabric-a', None)
    )
    assert sent.payload == {'total': 4}

    database.fetchval.return_value = None
    published.reset_mock()
    await broker.receive_delivery({'delivery_id': str(uuid4())})
    published.assert_not_awaited()


def test_wire_topic_is_disclosed_for_owned_events_only():
    servicer = EventStreamServicer(GrpcEventBroker())
    org = str(uuid4())

    def wire(event: EventMessage) -> str:
        envelope = EventEnvelope('ack', 'sub', event.api_key, 1, event)
        return servicer._build_event_message(envelope).event.event.api_key

    assert wire(message(org)) == f'organization:{org}'
    assert wire(message(org, scope=None, api_key='project-1')) == ''


async def test_worker_delivery_selects_topology_from_the_organization(monkeypatch):
    factory = Mock()
    monkeypatch.setattr('marie.messaging.rabbit_handler.BlockingPikaClient', factory)
    targets = WorkerMessagingTargets(
        None, {'rabbitmq': RabbitMQToastHandler({'enabled': True})}
    )
    org = uuid4()
    await targets.deliver('rabbitmq', 'delivery', EVENT, [4], organization_id=org)
    exchange, routing_key, sent = factory.return_value.publish_message.call_args.args
    assert exchange == f'organization.{org}.events'
    assert routing_key == EVENT['type']
    assert (sent['scope'], sent['organization_id'], sent['api_key']) == (
        'ORGANIZATION',
        str(org),
        f'organization.{org}',
    )
    assert sent['fabric_group_id'] is None
    assert not {'tenant_id', 'workspace_id'} & set(sent)

    await targets.deliver('rabbitmq', 'delivery', EVENT, [4], organization_id=None)
    exchange, _, sent = factory.return_value.publish_message.call_args.args
    assert exchange == 'platform.fabric-a.events'
    assert (sent['scope'], sent['organization_id'], sent['fabric_group_id']) == (
        'PLATFORM',
        None,
        'fabric-a',
    )


@pytest.mark.parametrize('retired', ['tenant_id', 'workspace_id'])
async def test_worker_delivery_refuses_a_narrower_owner(retired):
    targets = WorkerMessagingTargets(AsyncMock(), {'grpc_stream': None})
    with pytest.raises(TypeError):
        await targets.deliver(
            'grpc_stream',
            'delivery',
            EVENT,
            EVENT,
            organization_id=uuid4(),
            **{retired: uuid4()},
        )
