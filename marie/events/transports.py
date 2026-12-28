"""Deliver to TLS endpoints selected by deployment-owned registrations."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib
import ipaddress
import re
import socket
from decimal import Decimal
from urllib.parse import urlsplit

import aiohttp
import grpc
from google.protobuf import descriptor_pool, json_format, message_factory
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from marie.events.json_codec import dumps
from marie.events.signing_keys import (
    WEBHOOK_NEXT_SIGNATURE_HEADER,
    WEBHOOK_SIGNATURE_HEADER,
)
from marie.events.targets import TargetRejected, native_json


def _public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped or ip.sixtofour or ip.teredo:
            return False
    return ip.is_global and not ip.is_multicast


def validate_endpoint(binding: dict) -> None:
    timeout = float(binding.get('timeout_seconds', 10))
    if not 0 < timeout <= 30:
        raise ValueError('Event target timeout must be between zero and 30 seconds')
    if binding['type'] == 'http':
        url = urlsplit(binding['url'])
        if (
            url.scheme != 'https'
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.fragment
            or url.port not in (None, 443)
        ):
            raise ValueError('Invalid HTTPS event target registration')
        try:
            ipaddress.ip_address(url.hostname)
        except ValueError:
            if not any(c.isalpha() for c in url.hostname) or ':' in url.hostname:
                raise ValueError('Ambiguous webhook address')
            return
        if not _public_address(url.hostname):
            raise ValueError('Webhook address must be public')
    else:
        if not re.fullmatch(r'[A-Za-z0-9.-]+:[0-9]+', binding['address']):
            raise ValueError('gRPC registration requires a DNS host and port')
        _method(binding)


class PublicResolver(aiohttp.abc.AbstractResolver):
    async def resolve(self, host, port=0, family=socket.AF_INET):
        records = await asyncio.get_running_loop().getaddrinfo(
            host, port, family=family, type=socket.SOCK_STREAM
        )
        if not records or any(not _public_address(record[4][0]) for record in records):
            raise TargetRejected(
                'Webhook DNS did not resolve exclusively to public addresses'
            )
        return [
            {
                'hostname': host,
                'host': address[0],
                'port': address[1],
                'family': af,
                'proto': proto,
                'flags': socket.AI_NUMERICHOST,
            }
            for af, _, proto, _, address in records
        ]

    async def close(self):
        pass


async def send_webhook(
    binding,
    delivery_id,
    payload,
    transformed,
    *,
    signing_secret: str,
    next_secret: str | None = None,
):
    if not signing_secret:
        raise RuntimeError('Webhook signing credential unavailable')
    body = dumps(
        payload, allow_nan=False, separators=(',', ':'), ensure_ascii=False
    ).encode()
    headers = {
        'X-Marie-Delivery-Id': delivery_id,
        WEBHOOK_SIGNATURE_HEADER: 'sha256='
        + hmac.new(signing_secret.encode(), body, hashlib.sha256).hexdigest(),
        'Content-Type': (
            'application/json' if transformed else 'application/cloudevents+json'
        ),
    }
    if next_secret:
        headers[WEBHOOK_NEXT_SIGNATURE_HEADER] = (
            'sha256=' + hmac.new(next_secret.encode(), body, hashlib.sha256).hexdigest()
        )
    TraceContextTextMapPropagator().inject(headers)
    timeout = aiohttp.ClientTimeout(total=binding.get('timeout_seconds', 10))
    connector = aiohttp.TCPConnector(resolver=PublicResolver(), use_dns_cache=False)
    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout, trust_env=False
    ) as session:
        async with session.post(
            binding['url'], data=body, headers=headers, allow_redirects=False
        ) as response:
            if 200 <= response.status < 300:
                return {'delivery_id': delivery_id, 'status': response.status}
            failure = (
                RuntimeError
                if response.status in {408, 425, 429} or response.status >= 500
                else TargetRejected
            )(f'Webhook returned HTTP {response.status}')
            failure.status_code = response.status
            raise failure


def _method(binding):
    # The configured generated module registers the message and service descriptors.
    importlib.import_module(binding['proto_module'])
    service = descriptor_pool.Default().FindServiceByName(binding['service'])
    method = service.methods_by_name[binding['method']]
    field = method.output_type.fields_by_name.get(binding['receipt_field'])
    if (
        method.client_streaming
        or method.server_streaming
        or not field
        or field.type != field.TYPE_STRING
        or field.label == field.LABEL_REPEATED
    ):
        raise ValueError(
            'gRPC target requires a unary method returning a string receipt'
        )
    return method


def _verify_numeric_fields(original, serialized):
    """Check the protobuf JSON projection for rounded float and double fields."""
    if isinstance(original, dict) and isinstance(serialized, dict):
        for key, value in original.items():
            field = (
                key
                if key in serialized
                else re.sub(r'_([a-z])', lambda m: m[1].upper(), key)
            )
            if field in serialized:
                _verify_numeric_fields(value, serialized[field])
    elif isinstance(original, list) and isinstance(serialized, list):
        for value, output in zip(original, serialized):
            _verify_numeric_fields(value, output)
    elif type(original) in (int, float, Decimal) and type(serialized) in (
        int,
        float,
        str,
    ):
        try:
            stored = Decimal(str(serialized))
        except ArithmeticError:
            return  # Protobuf enums can be specified by their integer or symbolic name.
        if stored != Decimal(str(original)):
            raise TargetRejected(
                'The registered protobuf field cannot represent this JSON number exactly'
            )


async def send_grpc(binding, delivery_id, payload):
    method = _method(binding)
    request_type = message_factory.GetMessageClass(method.input_type)
    response_type = message_factory.GetMessageClass(method.output_type)
    try:
        message = json_format.ParseDict(
            native_json(payload), request_type(), ignore_unknown_fields=False
        )
    except (json_format.ParseError, TypeError, ValueError) as error:
        raise TargetRejected(
            'Input does not match the registered protobuf request'
        ) from error
    _verify_numeric_fields(
        payload,
        json_format.MessageToDict(message, always_print_fields_with_no_presence=True),
    )
    async with grpc.aio.secure_channel(
        binding['address'], grpc.ssl_channel_credentials()
    ) as channel:
        call = channel.unary_unary(
            f'/{binding["service"]}/{method.name}',
            request_serializer=request_type.SerializeToString,
            response_deserializer=response_type.FromString,
        )
        metadata = {'x-marie-delivery-id': delivery_id}
        TraceContextTextMapPropagator().inject(metadata)
        try:
            response = await call(
                message,
                metadata=tuple(metadata.items()),
                timeout=binding.get('timeout_seconds', 10),
            )
        except grpc.aio.AioRpcError as error:
            permanent = error.code() in {
                grpc.StatusCode.INVALID_ARGUMENT,
                grpc.StatusCode.UNAUTHENTICATED,
                grpc.StatusCode.PERMISSION_DENIED,
                grpc.StatusCode.NOT_FOUND,
                grpc.StatusCode.UNIMPLEMENTED,
            }
            failure = (TargetRejected if permanent else RuntimeError)(
                f'gRPC returned {error.code().name}'
            )
            failure.target_code = error.code().name
            raise failure from None
    receipt = getattr(response, binding['receipt_field'])
    if not receipt or len(receipt) > 512:
        raise RuntimeError('gRPC receiver did not return a durable acceptance ID')
    return {'delivery_id': delivery_id, 'receipt_id': receipt}
