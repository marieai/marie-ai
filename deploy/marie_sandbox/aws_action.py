"""Verify the signed worker envelope before any scoped S3 transfer."""

from __future__ import annotations

import base64
import hashlib
import os
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from cryptography.exceptions import InvalidSignature

from .plugin_handler import (
    _canonical,
    _public_key,
    decode_object,
    invoke_plugin,
    verify_request,
    wire_limit,
)
from .protocol import MAX_WIRE_BYTES, check_plugin_deadline

DOMAIN = b'marie-s3-v1\0'


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: object) -> None:
        raise ValueError('Unexpected storage redirect')


def _transfer(url: str, grant: dict, data: bytes | None = None) -> tuple[bytes, str]:
    remaining = grant['expiresAt'] / 1000 - time.time()
    if remaining <= 0 or not url.startswith('https://'):
        raise ValueError('Invalid object capability')
    headers = {} if data is None else {'If-None-Match': '*'}
    req = Request(
        url, data=data, headers=headers, method='GET' if data is None else 'PUT'
    )
    with build_opener(ProxyHandler({}), _NoRedirect()).open(
        req, timeout=min(remaining, 15)
    ) as reply:
        version = reply.headers.get('x-amz-version-id')
        if reply.status != 200 or not version or version == 'null':
            raise ValueError('Expected a versioned object')
        return (
            reply.read(grant['maxInputBytes'] + 1) if data is None else b''
        ), version


def invoke_action(attempt: str, payload: bytes) -> dict:
    """Accept only worker-signed binding, version, grant and object capabilities."""
    envelope = decode_object(payload, MAX_WIRE_BYTES)
    if envelope.keys() != {'action_v1', 'signature'}:
        raise ValueError('Invalid action')
    action = envelope['action_v1']
    try:
        _public_key().verify(
            base64.b64decode(envelope['signature'], validate=True),
            DOMAIN + _canonical(action),
        )
    except InvalidSignature as exc:
        raise ValueError('Invalid action signature') from exc
    if not isinstance(action, dict) or action.keys() != {
        'binding',
        'request',
        'inputVersion',
        'download',
        'upload',
    }:
        raise ValueError('Invalid action fields')
    binding = action['binding']
    if (
        binding['image_digest'] != os.environ['MARIE_SANDBOX_RELEASE_DIGEST']
        or binding['runtime']['provider'] != 'agentcore'
    ):
        raise ValueError('Invalid release')
    request = action['request']
    grant = verify_request(binding, attempt, _canonical(request))
    check_plugin_deadline()
    doc, version = _transfer(action['download'], grant)
    if (
        version != action['inputVersion']
        or hashlib.sha256(doc).hexdigest() != grant['inputDigest']
    ):
        raise ValueError('Input version mismatch')
    request['document'] = base64.b64encode(doc).decode()
    check_plugin_deadline()
    result = decode_object(
        invoke_plugin(binding, attempt, _canonical(request)),
        wire_limit(binding['max_output_bytes']),
    )
    data = base64.b64decode(result['data'], validate=True)
    if (
        len(data) > binding['max_output_bytes']
        or result['receipt']['outputId'] != grant['outputId']
        or hashlib.sha256(data).hexdigest() != result['receipt']['digest']
    ):
        raise ValueError('Invalid output artifact')
    check_plugin_deadline()
    _, version = _transfer(action['upload'], grant, data)
    return {'receipt': result['receipt'], 'outputVersion': version}
