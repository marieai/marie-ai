from __future__ import annotations

import json
import time
from io import BytesIO
from uuid import uuid4

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI

import marie.helper
from tests.unit.serve.runtimes.gateway.test_invoke_trace_input import invoke_app

ISSUER = 'https://identity.example.test/people'
AUDIENCE = 'invoice-review'
REVIEW_ID = str(uuid4())
ROUTE = f'/api/agent-reviews/{REVIEW_ID}'
DIGEST = '9' * 64
CONFIG = {
    'enabled': True,
    'issuer': ISSUER,
    'audience': AUDIENCE,
    'jwks_url': 'https://identity.example.test/people/keys',
    'max_grant_lag_seconds': 120,
}


@pytest.fixture(scope='module')
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def bearer(key, **claims) -> dict[str, str]:
    payload = {
        'iss': ISSUER,
        'aud': AUDIENCE,
        'sub': 'reviewer-1',
        'exp': int(time.time()) + 300,
        **claims,
    }
    token = jwt.encode(payload, key, algorithm='RS256', headers={'kid': 'signer'})
    return {'Authorization': f'Bearer {token}'}


@pytest.fixture
def trusted_keys(signing_key, monkeypatch) -> list[str]:
    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key()))
    requests = []

    def serve_jwks(request, **kwargs):
        requests.append(request.full_url)
        keys = {'keys': [{**public, 'kid': 'signer', 'alg': 'RS256'}]}
        return BytesIO(json.dumps(keys).encode())

    monkeypatch.setattr('urllib.request.urlopen', serve_jwks)
    return requests


@pytest.fixture
async def client(invoke_app, trusted_keys):
    _, gateway, _ = invoke_app
    gateway.args['agent_reviews'] = CONFIG
    app = marie.helper.extend_rest_interface(FastAPI())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='https://gateway.test'
    ) as client:
        yield client


async def test_disabled_gateway_does_not_mount_reviews(invoke_app) -> None:
    app, *_ = invoke_app
    assert ROUTE.rsplit('/', 1)[0] + '/{review_id}' not in app.openapi()['paths']


async def test_mounted_gateway_requires_human_token(client, signing_key) -> None:
    # The fixture enables this API key for other Marie gateway routes.
    for headers in (
        {},
        {'Authorization': 'Bearer test-auth'},
        {'Cookie': f'token={bearer(signing_key)["Authorization"][7:]}'},
        bearer(signing_key, iss='https://other.example.test'),
        bearer(signing_key, aud='worker'),
        bearer(signing_key, exp=int(time.time()) - 1),
        bearer(signing_key, sub=''),
        bearer(rsa.generate_private_key(public_exponent=65537, key_size=2048)),
    ):
        response = await client.get(ROUTE, headers=headers)
        assert response.status_code == 401
        assert response.headers['WWW-Authenticate'] == 'Bearer'


def test_cli_renders_control_characters_and_submits_displayed_digest(
    monkeypatch, capsys
) -> None:
    from examples.agents import review_invoice

    key = str(uuid4())
    calls = []

    def respond(request):
        calls.append(request)
        if request.method == 'GET':
            return httpx.Response(
                200,
                json={
                    'review_id': REVIEW_ID,
                    'tenant_id': 'tenant',
                    'document_id': 'invoice',
                    'input_version': '1',
                    'input_digest': DIGEST,
                    'note': 'Bill\x1b[2J\u202eUSD',
                    'destination': 'invoice-note',
                    'proposal_digest': DIGEST,
                    'expires_at': '2030-01-01',
                    'decision': None,
                },
            )
        return httpx.Response(200, json={'decision': 'deny', 'review_id': REVIEW_ID})

    monkeypatch.setattr('builtins.input', lambda _: 'deny')
    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url='https://gateway.test'
    ) as client:
        review_invoice.review(client, REVIEW_ID, key)
    output = capsys.readouterr().out
    assert 'Bill\\u001b[2J\\u202eUSD' in output
    assert '\x1b' not in output
    assert calls[0].url.path == ROUTE
    assert calls[1].url.path == ROUTE + '/decision'
    assert json.loads(calls[1].content) == {
        'decision': 'deny',
        'proposal_digest': DIGEST,
        'idempotency_key': key,
    }


def test_dedicated_service_requires_identity_configuration(monkeypatch) -> None:
    from marie.api.invoice_review_service import create_app

    monkeypatch.delenv('MARIE_REVIEWER_ISSUER', raising=False)
    monkeypatch.setenv('MARIE_INVOICE_DSN', 'dbname=postgres')
    with pytest.raises(ValueError, match='MARIE_REVIEWER_ISSUER'):
        create_app()


async def test_unknown_signer_cannot_force_repeated_requests_to_identity_service(
    client, signing_key, trusted_keys
) -> None:
    for kid in ('unknown-one', 'unknown-two'):
        token = jwt.encode(
            {'exp': int(time.time()) + 300},
            signing_key,
            algorithm='RS256',
            headers={'kid': kid},
        )
        response = await client.get(ROUTE, headers={'Authorization': f'Bearer {token}'})
        assert response.status_code == 401
    assert trusted_keys == [CONFIG['jwks_url']]
