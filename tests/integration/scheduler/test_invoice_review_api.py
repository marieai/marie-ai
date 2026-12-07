from __future__ import annotations

import os
from uuid import uuid4

import httpx
from fastapi import FastAPI

import marie.helper
from tests.integration.scheduler.test_invoice_review_repository import lane, parked
from tests.unit.api.test_agent_reviews import (
    CONFIG,
    ISSUER,
    bearer,
    signing_key,
    trusted_keys,
)
from tests.unit.serve.runtimes.gateway.test_invoke_trace_input import invoke_app


async def test_authorized_invoice_vote_survives_fresh_gateway_and_grant_changes(
    lane,
    invoke_app,
    signing_key,
    trusted_keys,
    monkeypatch,
) -> None:
    from marie.api.invoice_review_service import create_app

    repo, pool, schema, ids = lane
    rid, _ = await parked(repo, ids)
    _, gateway, _ = invoke_app
    gateway.job_scheduler.repository._pool = pool
    gateway.args['agent_reviews'] = {**CONFIG, 'schema': schema}
    grant_table = f'{schema}.invoice_reviewer_grant'
    await pool.execute(
        f"INSERT INTO {grant_table}(tenant_id,document_id,issuer,subject) VALUES ('tenant','doc',%s,'reviewer-1')",
        ISSUER,
    )

    def gateway_client() -> httpx.AsyncClient:
        app = marie.helper.extend_rest_interface(FastAPI())
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='https://gateway.test'
        )

    path = f'/api/agent-reviews/{rid}'
    headers = bearer(signing_key)
    async with gateway_client() as client:
        unknown = await client.get(
            '/api/agent-reviews/' + str(uuid4()), headers=headers
        )
        outside = await client.get(
            path,
            headers=bearer(signing_key, sub='other', role='admin', tenant_id='tenant'),
        )
        assert (outside.status_code, outside.json()) == (404, unknown.json())
        assert unknown.status_code == 404
        offer = await client.get(path, headers=headers)
        assert offer.status_code == 200
        assert offer.json()['note'] == 'Total $45'
        assert offer.headers['Cache-Control'] == 'no-store'
        assert 'checkpoint' not in offer.json()
        body = {
            'decision': 'approve',
            'proposal_digest': offer.json()['proposal_digest'],
            'idempotency_key': str(uuid4()),
        }
        assert (
            await client.post(
                path + '/decision', headers={'Cookie': 'session=old'}, json=body
            )
        ).status_code == 401
        invalid = await client.post(
            path + '/decision', headers=headers, json={**body, 'subject': 'spoofed'}
        )
        assert invalid.status_code == 422
        changed = await client.post(
            path + '/decision',
            headers=headers,
            json={**body, 'proposal_digest': 'e' * 64},
        )
        assert changed.status_code == 409
        vote = await client.post(path + '/decision', headers=headers, json=body)
        assert vote.status_code == 200
        assert vote.json()['decision'] == 'approve'
        assert vote.json()['review_id'] == str(rid)
        assert set(vote.json()) == {
            'review_id',
            'proposal_digest',
            'decision',
            'decided_at',
        }

    monkeypatch.setenv(
        'MARIE_INVOICE_DSN',
        f"host=127.0.0.1 port={os.environ['MARIE_INVOICE_TEST_PORT']} user=postgres dbname=postgres",
    )
    monkeypatch.setenv('MARIE_INVOICE_SCHEMA', schema)
    monkeypatch.setenv('MARIE_REVIEWER_ISSUER', ISSUER)
    monkeypatch.setenv('MARIE_REVIEWER_AUDIENCE', CONFIG['audience'])
    monkeypatch.setenv('MARIE_REVIEWER_JWKS_URL', CONFIG['jwks_url'])
    monkeypatch.setenv('MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS', '120')
    fresh_app = create_app()
    async with (
        fresh_app.router.lifespan_context(fresh_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fresh_app), base_url='https://review.test'
        ) as client,
    ):
        replay = await client.post(path + '/decision', headers=headers, json=body)
        assert replay.status_code == 200
        assert replay.json() == vote.json()
        assert (await client.get(path, headers=headers)).json()['decision'] == 'approve'
        await pool.execute(
            f"UPDATE {grant_table} SET synced_at=clock_timestamp() - interval '121 seconds' WHERE issuer=%s",
            ISSUER,
        )
        assert (await client.get(path, headers=headers)).status_code == 404
        await pool.execute(
            f"UPDATE {grant_table} SET enabled=false, synced_at=clock_timestamp() WHERE issuer=%s",
            ISSUER,
        )
        assert (
            await client.post(path + '/decision', headers=headers, json=body)
        ).status_code == 404
