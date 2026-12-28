from __future__ import annotations

import asyncio
import hashlib
import hmac
import socket
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import grpc
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from marie.events.targets import SchedulerTargetDispatcher, TargetRejected
from marie.events.transports import PublicResolver, send_grpc, send_webhook


@pytest.mark.asyncio
async def test_admission_records_trigger_from_envelope_not_workflow_input() -> None:
    scheduler = MagicMock()
    conn = scheduler.repository._pool.acquire.return_value.__aenter__.return_value
    conn.fetchval = AsyncMock(return_value=None)
    scheduler.submit_sensor_job = AsyncMock(side_effect=lambda work: work.id)
    dispatcher = SchedulerTargetDispatcher(scheduler, None, fabric_group_id='main')
    event = {
        'id': str(uuid4()),
        'source': 'urn:marie:review',
        'type': 'ai.marie.review.completed.v1',
        'data': {'unrelated': 'do not copy'},
    }
    delivery = str(uuid4())
    receipt = await dispatcher._admit(
        delivery,
        {'binding_digest': 'digest', 'binding': 'processor'},
        {
            'type': 'job',
            'queue': 'review',
            'planner': 'review',
            'organization_id': str(uuid4()),
            'fabric_group_id': 'main',
        },
        event,
        {'type': 'untrusted', 'event_origin': {'id': 'untrusted'}},
    )
    work = scheduler.submit_sensor_job.await_args.args[0]
    assert work.data['event_origin'] == {
        'id': event['id'],
        'source': event['source'],
        'type': event['type'],
        'correlationid': delivery,
        'depth': 0,
    }
    assert work.data['metadata']['ref_id'] == delivery
    assert receipt == {'execution_id': work.id, 'delivery_id': delivery}


def test_public_registration_rejects_executable_fields():
    from marie.events.target_registry import validate_registration

    assert validate_registration({'type': 'log'}, self_service=True) == {'type': 'log'}
    with pytest.raises(PermissionError):
        validate_registration(
            {'type': 'grpc', 'proto_module': 'arbitrary'}, self_service=True
        )
    with pytest.raises(ValueError):
        validate_registration(
            {'type': 'http', 'url': 'https://example.test', 'signing_key_env': 'ANY'},
            self_service=True,
        )


@pytest.mark.asyncio
async def test_webhook_signs_exact_bytes_and_rejects_private_resolution(monkeypatch):
    class Response:
        status = 204

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    transmitted = {}

    class Session(Response):
        def __init__(self, *, connector, timeout, trust_env):
            self.connector = connector
            assert trust_env is False

        def post(self, url, **kwargs):
            transmitted.update(kwargs)
            return Response()

        async def __aexit__(self, *args):
            await self.connector.close()

    monkeypatch.setattr('aiohttp.ClientSession', Session)
    result = await send_webhook(
        {
            'url': 'https://receiver.example/notify',
        },
        'occurrence',
        {'message': 'é'},
        True,
        signing_secret='shared-key',
        next_secret='new-key',
    )
    assert result['status'] == 204 and transmitted['allow_redirects'] is False
    assert transmitted['headers']['X-Marie-Delivery-Id'] == 'occurrence'
    assert transmitted['headers']['Webhook-Signature-Next'] == (
        'sha256='
        + hmac.new(b'new-key', transmitted['data'], hashlib.sha256).hexdigest()
    )
    assert (
        transmitted['headers']['Webhook-Signature']
        == 'sha256='
        + hmac.new(b'shared-key', transmitted['data'], hashlib.sha256).hexdigest()
    )
    monkeypatch.setattr(
        asyncio.get_running_loop(),
        'getaddrinfo',
        AsyncMock(
            return_value=[
                (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 443))
            ]
        ),
    )
    with pytest.raises(TargetRejected):
        await PublicResolver().resolve('receiver.example', 443)


@pytest.mark.asyncio
async def test_typed_grpc_over_tls_returns_receivers_durable_receipt(monkeypatch):
    # A test-only generated descriptor exercises the same wire codec as a deployed pb2 module.
    descriptor = descriptor_pb2.FileDescriptorProto(
        name='event_test_receiver.proto', package='marie.test', syntax='proto3'
    )
    for name, field in [('Input', 'document'), ('Accepted', 'receipt')]:
        descriptor.message_type.add(name=name).field.add(
            name=field,
            number=1,
            type=descriptor_pb2.FieldDescriptorProto.TYPE_STRING,
            label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        )
    descriptor.service.add(name='Receiver').method.add(
        name='Admit', input_type='.marie.test.Input', output_type='.marie.test.Accepted'
    )
    definitions = descriptor_pool.Default().Add(descriptor)
    request = message_factory.GetMessageClass(
        definitions.message_types_by_name['Input']
    )
    reply = message_factory.GetMessageClass(
        definitions.message_types_by_name['Accepted']
    )
    receipts = {}

    async def admit(message, context):
        key = dict(context.invocation_metadata())['x-marie-delivery-id']
        assert message.document == 'rev4'
        return reply(receipt=receipts.setdefault(key, str(uuid4())))

    handler = grpc.method_handlers_generic_handler(
        'marie.test.Receiver',
        {
            'Admit': grpc.unary_unary_rpc_method_handler(
                admit,
                request_deserializer=request.FromString,
                response_serializer=reply.SerializeToString,
            )
        },
    )
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    identity = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'localhost')])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(identity)
        .issuer_name(identity)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName('localhost')]), False)
        .sign(private, hashes.SHA256())
        .public_bytes(serialization.Encoding.PEM)
    )
    key = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    client = grpc.ssl_channel_credentials(cert)
    monkeypatch.setattr(grpc, 'ssl_channel_credentials', lambda: client)
    server = grpc.aio.server()
    server.add_generic_rpc_handlers((handler,))
    port = server.add_secure_port(
        'localhost:0', grpc.ssl_server_credentials(((key, cert),))
    )
    await server.start()
    try:
        binding = {
            'service': 'marie.test.Receiver',
            'method': 'Admit',
            'proto_module': 'google.protobuf.descriptor_pb2',
            'address': f'localhost:{port}',
            'receipt_field': 'receipt',
        }
        receipt = await send_grpc(binding, 'occurrence', {'document': 'rev4'})
        assert receipt == await send_grpc(binding, 'occurrence', {'document': 'rev4'})
        assert list(receipts) == ['occurrence']
        with pytest.raises(TargetRejected):
            await send_grpc(binding, 'other', {'unknown': True})
    finally:
        await server.stop(0)


def test_workflow_and_protobuf_numeric_limits():
    from marie.events.targets import native_json
    from marie.events.transports import _verify_numeric_fields

    assert native_json({'amount': Decimal('12.25')}) == {'amount': 12.25}
    with pytest.raises(TargetRejected):
        native_json({'amount': Decimal('12.1234567890123456789')})
    with pytest.raises(TargetRejected):
        _verify_numeric_fields(
            {'values': [Decimal('1.00000006')]}, {'values': [1.0000001]}
        )
