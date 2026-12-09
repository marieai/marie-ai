"""Boundaries specific to running the example on a reviewer's machine."""

import json
from uuid import uuid4

import httpx
import pytest

pytest.importorskip('marie_workflow_examples')
pytest.importorskip('fastapi')
pytest.importorskip('uvicorn')

from marie_workflow_examples.invoice.reviewer.app import create_app
from marie_workflow_examples.invoice.reviewer.client import ReviewerClient, service_url


@pytest.mark.parametrize(
    'url',
    ['http://remote.example', 'https://api.example/path', 'https://user@api.example'],
)
def test_upstream_credentials_require_a_service_origin(url: str) -> None:
    with pytest.raises(ValueError):
        service_url(url)


@pytest.mark.asyncio
async def test_local_decisions_require_same_origin_json() -> None:
    def unexpected(request: httpx.Request) -> httpx.Response:
        pytest.fail(f'Unexpected upstream call to {request.url.path}')

    transport = httpx.MockTransport(unexpected)
    async with (
        httpx.AsyncClient(
            transport=transport, base_url='https://gateway.example'
        ) as gateway,
        httpx.AsyncClient(
            transport=transport, base_url='https://studio.example'
        ) as studio,
    ):
        app = create_app(
            ReviewerClient(gateway, studio, uuid4(), 'example', uuid4()), 'test-session'
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://localhost'
        ) as browser:
            assert (await browser.get('/api/reviews')).status_code == 401
            path = f'/api/reviews/{uuid4()}/decision'
            assert (
                await browser.post(path, json={'decision': 'approve'})
            ).status_code == 401
            browser.headers['Authorization'] = 'Bearer test-session'
            assert (
                await browser.post(
                    path,
                    json={'decision': 'approve'},
                    headers={'Origin': 'https://other.example'},
                )
            ).status_code == 403
            assert (
                await browser.post(path, data={'decision': 'approve'})
            ).status_code == 415
            assert (
                await browser.post(path, json={'decision': 'unknown'})
            ).status_code == 400
            assert (
                await browser.get('/', headers={'Host': 'other.example'})
            ).status_code == 400
            for asset in ('/', '/app.js', '/app.css'):
                response = await browser.get(asset)
                assert response.status_code == 200 and response.content
                assert response.headers['cache-control'] == 'no-store'


@pytest.mark.asyncio
async def test_older_pending_invoice_is_visible_when_recent_assignments_are_unrelated() -> (
    None
):
    organization, review, results = uuid4(), str(uuid4()), uuid4()
    assigned_invoice = {
        'id': review,
        'title': 'Invoice 17',
        'requestType': 'approval',
        'status': 'pending',
        'requestPayload': {
            'note': 'Invoice 17',
            'document_id': '17',
            'document_revision': 2,
        },
        'contextData': {
            'organization_id': str(organization),
            'delivery_id': review,
            'source': f'urn:example:invoice:{organization}:proposed',
        },
    }

    def studio_query(request: httpx.Request) -> httpx.Response:
        params = json.loads(request.url.params['input'])['json']
        if params['status'] == 'all':
            rows = [
                {'id': str(uuid4()), 'requestType': 'correction'} for _ in range(100)
            ]
            page = {'requests': rows, 'total': 101}
        else:
            rows = [assigned_invoice] if params['status'] == 'pending' else []
            page = {'requests': rows, 'total': len(rows)}
        return httpx.Response(200, json={'result': {'data': {'json': page}}})

    def delivery(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f'/api/events/rules/{results}/deliveries'
        return httpx.Response(
            200,
            json=[
                {
                    'event': {
                        'source': f'urn:marie:review:{organization}',
                        'type': 'ai.marie.review.completed.v1',
                        'data': None,
                    }
                }
            ],
        )

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(delivery), base_url='https://gateway.example'
        ) as gateway,
        httpx.AsyncClient(
            transport=httpx.MockTransport(studio_query),
            base_url='https://studio.example',
        ) as studio,
    ):
        client = ReviewerClient(gateway, studio, organization, 'example', results)
        [invoice] = await client.list_reviews()
        assert (invoice['id'], invoice['document_revision'], invoice['status']) == (
            review,
            2,
            'pending',
        )
