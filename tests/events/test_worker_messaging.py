import json
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import grpc
import pytest
from opentelemetry.proto.collector.logs.v1 import (
    logs_service_pb2,
    logs_service_pb2_grpc,
)

from marie.events.target_registry import TargetRejected, validate_registration
from marie.events.targets import SchedulerTargetDispatcher
from marie.messaging.events import EventMessage
from marie.messaging.native_handler import NativeToastHandler
from marie.messaging.otel_toast_handler import OTELToastHandler
from marie.messaging.rabbit_handler import RabbitMQToastHandler
from marie.messaging.worker_targets import WorkerMessagingTargets

EVENT = {
    'id': 'e1',
    'source': '/scheduler',
    'type': 'checks.completed',
    'subject': 'job-1',
    'fabricgroupid': 'east',
    'time': '2026-01-01T00:00:00Z',
    'data': {'job_id': 'job-1', 'status': 'completed', 'api_key': 'impersonated'},
}
PLATFORM = dict(organization_id=None, tenant_id=None, workspace_id=None)
TARGET = {'id': 'audit', 'type': 'messaging', 'binding': 'native'}


async def test_platform_journal_rejects_partial_scope_and_unpinned_tenant(tmp_path):
    journal = tmp_path / 'new-directory' / 'journal'
    dispatch = SchedulerTargetDispatcher(
        None,
        None,
        messaging_targets=WorkerMessagingTargets(
            None, {'native': NativeToastHandler(str(journal))}
        ),
    )
    dispatch.fabric = 'east'
    pinned = await dispatch.validate_platform_target(TARGET)
    assert pinned['delivery_fabric'] == 'east'
    delivery = str(uuid4())
    receipt = await dispatch(delivery, pinned, EVENT, {'amount': 2}, **PLATFORM)
    assert receipt == {'delivery_id': delivery, 'transport': 'native'}
    logged = json.loads(json.loads(journal.read_text())['event'])
    assert (logged['payload'], logged['api_key'], logged['jobid'], logged['scope']) == (
        {'amount': 2},
        'platform.east',
        'job-1',
        'PLATFORM',
    )
    with pytest.raises(TargetRejected, match='another fabric'):
        await dispatch(delivery, pinned, {**EVENT, 'fabricgroupid': 'west'}, {}, **PLATFORM)
    for target, scope in (
        (TARGET, PLATFORM),
        ({**pinned, 'delivery_fabric': 'west'}, PLATFORM),
        ({**pinned, 'binding': 'psql'}, PLATFORM),
        ({**pinned, 'type': 'log'}, PLATFORM),
        ({**pinned, 'binding_digest': 'x'}, PLATFORM),
        (TARGET, {**PLATFORM, 'tenant_id': uuid4()}),
        (TARGET, dict(organization_id=uuid4(), tenant_id=uuid4())),
    ):
        with pytest.raises(TargetRejected):
            await dispatch(delivery, target, EVENT, EVENT, **scope)
    assert len(journal.read_text().splitlines()) == 1
    unwritable = NativeToastHandler(str(journal / 'events'))
    with pytest.raises(FileExistsError):
        await unwritable.deliver_once(EventMessage(**logged))


async def test_live_handoff_only_sends_delivery_identity():
    pool = AsyncMock()
    registry = WorkerMessagingTargets(pool, {'grpc_stream': None})
    receipt = await registry.deliver(
        'grpc_stream', 'delivery', EVENT, EVENT, **PLATFORM
    )
    assert json.loads(pool.execute.await_args.args[1]) == {'delivery_id': 'delivery'}
    assert receipt['handoff'] == 'live'
    pool.execute.side_effect = ConnectionError
    with pytest.raises(ConnectionError):
        await registry.deliver('grpc_stream', 'delivery', EVENT, EVENT, **PLATFORM)


async def test_operator_binding_uses_trusted_scope_and_propagates_rejection(
    monkeypatch,
):
    scope = dict(organization_id=uuid4(), tenant_id=uuid4(), workspace_id=uuid4())
    domain = '.'.join(map(str, scope.values()))
    factory = Mock()
    monkeypatch.setattr('marie.messaging.rabbit_handler.BlockingPikaClient', factory)
    registry = WorkerMessagingTargets(
        None, {'rabbitmq': RabbitMQToastHandler({'enabled': True})}
    )
    delivery = str(uuid4())
    await registry.deliver('rabbitmq', delivery, EVENT, [4], **scope)
    client = factory.return_value
    exchange, routing_key, message = client.publish_message.call_args.args
    assert exchange == domain + '.events'
    assert (routing_key, message['api_key'], message['id'], message['payload']) == (
        EVENT['type'],
        domain,
        delivery,
        [4],
    )
    assert client.publish_message.call_args.kwargs == {
        'max_retries': 1,
        'persistent': True,
    }
    client.publish_message.side_effect = ConnectionError
    with pytest.raises(ConnectionError):
        await registry.deliver('rabbitmq', delivery, EVENT, [4], **scope)
    assert client.publish_message.call_count == client.close.call_count == 2
    with pytest.raises(PermissionError):
        validate_registration(
            {'type': 'messaging', 'transport': 'rabbitmq'}, self_service=True
        )
    with pytest.raises(ValueError):
        validate_registration({'type': 'messaging', 'transport': 'unregistered'})


def test_retired_postgres_tracking_is_not_a_destination():
    with pytest.raises(ValueError):
        validate_registration({'type': 'messaging', 'transport': 'psql'})


def test_https_otlp_endpoint_uses_tls(monkeypatch):
    exporter = Mock()
    monkeypatch.setattr('marie.messaging.otel_toast_handler._DeliveryLogExporter', exporter)
    OTELToastHandler({'endpoint': 'https://collector.example:4317'})
    assert exporter.call_args.kwargs['insecure'] is False
    with pytest.raises(ValueError, match='TLS'):
        OTELToastHandler({'endpoint': 'https://collector.example:4317', 'insecure': True})


async def test_otlp_waits_for_collector_and_propagates_partial_rejection():
    calls = []

    class Collector(logs_service_pb2_grpc.LogsServiceServicer):
        async def Export(self, request, context):
            calls.append(request.resource_logs[0].scope_logs[0].log_records[0])
            return logs_service_pb2.ExportLogsServiceResponse(
                partial_success={'rejected_log_records': int(len(calls) > 1)}
            )

    server = grpc.aio.server()
    logs_service_pb2_grpc.add_LogsServiceServicer_to_server(Collector(), server)
    port = server.add_insecure_port('127.0.0.1:0')
    await server.start()
    handler = OTELToastHandler({'endpoint': f'127.0.0.1:{port}'})
    registry = WorkerMessagingTargets(None, {'otel': handler})
    try:
        delivery = str(uuid4())
        await registry.deliver('otel', delivery, EVENT, EVENT, **PLATFORM)
        with pytest.raises(RuntimeError, match='rejected'):
            await registry.deliver('otel', delivery, EVENT, EVENT, **PLATFORM)
        assert len(calls) == 2
        assert (
            dict((kv.key, kv.value.string_value) for kv in calls[0].attributes)[
                'event.id'
            ]
            == delivery
        )
    finally:
        await registry.close()
        await server.stop(None)


async def test_organization_occurrence_journal_records_trusted_scope(tmp_path):
    path = tmp_path / 'journal'
    targets = WorkerMessagingTargets(None, {'native': NativeToastHandler(str(path))})
    org = uuid4()
    await targets.deliver(
        'native', str(uuid4()), EVENT, {'tenant_id': 'body-tenant'},
        organization_id=org, tenant_id=None, workspace_id=None,
    )
    logged = json.loads(json.loads(path.read_text())['event'])
    assert logged['scope'] == 'ORGANIZATION'
    assert logged['organization_id'] == str(org) and logged['tenant_id'] is None
    assert logged['api_key'] == f'organization.{org}'
