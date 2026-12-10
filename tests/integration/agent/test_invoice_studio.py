"""Exercise invoice submission, human decisions and publication through the reviewer HTTP app."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from psycopg.conninfo import conninfo_to_dict

pytest.importorskip('marie_workflow_examples')

from marie_workflow_examples.invoice.executor import InvoiceProposalExecutor
from marie_workflow_examples.invoice.registrations import manifest
from marie_workflow_examples.invoice.reviewer.app import create_app
from marie_workflow_examples.invoice.reviewer.client import ReviewerClient

from marie.auth.api_key_manager import APIKeyManager
from marie.events.gateway import register_event_routes
from marie.events.manage_access import set_grant
from marie.events.routing import EventRouter
from marie.events.webhook_sources import provision_source
from tests.events.conftest import ORG
from tests.events.conftest import event_database as event_database
from tests.events.runtime_identity import seed_runtime_key
from tests.events.test_targets_postgres import runtime as runtime
from tests.integration.agent.test_invoice_approval import (
    execute_job,
    finish,
)
from tests.integration.agent.test_invoice_approval import (
    publication_executor as publication_executor,
)


@pytest.fixture(scope='module')
def studio_checkout() -> Path:
    checkout = os.getenv('MARIE_STUDIO_TEST_CHECKOUT')
    if not checkout:
        pytest.skip('Set MARIE_STUDIO_TEST_CHECKOUT to a built Studio checkout')
    return Path(checkout).resolve()


@asynccontextmanager
async def serve_app(app: FastAPI) -> AsyncIterator[str]:
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, log_level='warning', access_log=False)
        )
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if serving.done():
                        await serving
                        pytest.fail('HTTP server stopped during startup')
                    await asyncio.sleep(0.01)
            yield f'http://127.0.0.1:{port}'
        finally:
            server.should_exit = True
            await serving


@asynccontextmanager
async def studio_http(
    checkout: Path, db_url: str, reviewer: UUID
) -> AsyncIterator[httpx.AsyncClient]:
    process = await asyncio.create_subprocess_exec(
        str(checkout / 'packages/api/node_modules/.bin/tsx'),
        '--tsconfig',
        str(checkout / 'packages/api/tsconfig.json'),
        str(Path(__file__).with_name('studio_reviewer_http.mts')),
        str(checkout),
        str(reviewer),
        str(ORG),
        env={**os.environ, 'DATABASE_URL': db_url, 'DOTENV_CONFIG_PATH': '/dev/null'},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert process.stdout and process.stdin
    try:
        async with asyncio.timeout(30):
            while line := await process.stdout.readline():
                if line.startswith(b'{"origin":'):
                    session = json.loads(line)
                    break
            else:
                pytest.fail('Studio HTTP fixture stopped before listening')
        async with httpx.AsyncClient(
            base_url=session['origin'],
            headers={'Authorization': 'Bearer ' + session['accessToken']},
        ) as client:
            yield client
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_cloud_events_invoice_uses_studio_http_decision(
    studio_checkout, runtime, event_database, publication_executor, monkeypatch
) -> None:
    scheduler, pool, dispatch, _ = runtime
    dsn = event_database[0]
    config = conninfo_to_dict(dsn)
    database_url = (
        f"postgresql://postgres@127.0.0.1:{config['port']}/{config['dbname']}"
    )
    source = f'urn:marie:organization:{ORG}:invoice-submitted'
    with psycopg.connect(dsn) as conn:
        token, key_id, reviewer = seed_runtime_key(conn, ORG)
        set_grant(
            conn,
            uuid4(),
            key_id,
            ORG,
            scopes=['events:publish', 'events:read', 'events:rules:write'],
            sources=[source],
        )
    registrations = manifest(ORG, reviewer, 'checks', 'test')
    for name, spec in registrations['targets'].items():
        await dispatch.provision(name, spec, organization_id=ORG)
    async with pool.acquire() as conn:
        for alias, kind, spec in (
            ('invoice-submitted', 'external', registrations['publisher']),
            ('invoice-proposed', 'workflow', registrations['source']),
            ('invoice-published', 'workflow', registrations['publication_source']),
        ):
            await provision_source(conn, alias, kind, spec, organization_id=ORG)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    router = EventRouter(pool, dispatch, poll_seconds=0.05)
    app = FastAPI()
    register_event_routes(app, lambda: router)

    async def wait_for(query: str, *args: object) -> tuple:
        async with asyncio.timeout(20):
            while True:
                value = await pool.fetchrow(query, *args)
                if value:
                    return value
                await asyncio.sleep(0.025)

    async with AsyncExitStack() as stack:
        gateway_url = await stack.enter_async_context(serve_app(app))
        gateway = await stack.enter_async_context(
            httpx.AsyncClient(base_url=gateway_url)
        )
        studio = await stack.enter_async_context(
            studio_http(studio_checkout, database_url, reviewer)
        )
        rule_ids = {}
        for rule in registrations['rules']:
            response = await gateway.post(
                '/api/events/rules',
                json=rule,
                headers={'Authorization': 'Bearer ' + token},
            )
            assert response.status_code == 200, response.text
            rule_ids[rule['name']] = UUID(response.json()['id'])
        client = ReviewerClient(
            gateway, studio, ORG, token, rule_ids['invoice-results']
        )
        local_token = uuid4().hex
        reviewer_url = await stack.enter_async_context(
            serve_app(create_app(client, local_token))
        )
        browser = await stack.enter_async_context(
            httpx.AsyncClient(
                base_url=reviewer_url,
                headers={'Authorization': f'Bearer {local_token}'},
            )
        )

        async def reviews() -> list[dict]:
            response = await browser.get('/api/reviews')
            assert response.status_code == 200, response.text
            return response.json()['reviews']

        assert await reviews() == []
        running = asyncio.create_task(router.run())
        try:
            for revision, decision in enumerate(('reject', 'approve'), start=1):
                invoice = {
                    'document_id': 'doc-17',
                    'document_revision': revision,
                    'invoice_number': 'INV-17',
                    'currency': 'USD',
                    'total_minor_units': 11925,
                }
                for expected in ('accepted', 'duplicate'):
                    response = await browser.post('/api/invoices', json=invoice)
                    assert response.status_code == 200, response.text
                    assert response.json()['status'] == expected
                job, dag = await wait_for(
                    "SELECT id,dag_id FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-producer' AND data#>>'{run_config,document_revision}'=%s",
                    str(revision),
                )
                with InvoiceProposalExecutor() as producer:
                    attempt, proposed = await execute_job(pool, job, dag, producer)
                assert await finish(scheduler.repository, job, dag, attempt, proposed)
                review, snapshot = await wait_for(
                    "SELECT r.id,r.request_payload FROM marie_runtime.hitl_request r JOIN marie_scheduler.event_delivery d ON d.id=r.id WHERE r.job_id=%s AND d.status='succeeded'",
                    job,
                )
                assert snapshot['note'] == 'Invoice INV-17 totals USD 119.25.'
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-producer' AND data#>>'{run_config,document_revision}'=%s",
                        str(revision),
                    )
                    == 1
                )
                assert (
                    await pool.fetchval(
                        'SELECT count(*) FROM marie_runtime.hitl_request WHERE job_id=%s',
                        job,
                    )
                    == 1
                )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job WHERE state='active'"
                    )
                    == 0
                )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-publish'"
                    )
                    == 0
                )
                router.stop()
                await running
                router = EventRouter(pool, dispatch, poll_seconds=0.05)
                # The decision commits while event delivery is stopped; a fresh router catches up.
                [pending] = [row for row in await reviews() if row['id'] == str(review)]
                assert pending['status'] == 'pending'
                assert (
                    pending['document_id'] == 'doc-17'
                    and pending['document_revision'] == revision
                )
                assert pending['note'] == snapshot['note'] and not pending.get(
                    'publication_id'
                )

                # The normal waitpoint endpoint requires its own signed credential and a valid vote.
                manifest_response = await studio.get(
                    '/api/trpc/hitl.getWaitpoint',
                    params={
                        'input': json.dumps(
                            {
                                'json': {
                                    'organizationId': str(ORG),
                                    'requestId': str(review),
                                }
                            }
                        )
                    },
                )
                manifest_response.raise_for_status()
                signed = manifest_response.json()['result']['data']['json']
                vote_path = signed['completePath']
                vote_headers = {
                    'Authorization': 'Bearer ' + signed['publicAccessToken']
                }
                missing = await studio.post(
                    vote_path,
                    headers={'Authorization': ''},
                    json={'decision': decision},
                )
                assert missing.status_code == 401
                assert (
                    await studio.post(vote_path, json={'decision': decision})
                ).status_code == 401
                assert (
                    await studio.post(
                        vote_path, headers=vote_headers, json={'decision': 'invalid'}
                    )
                ).status_code == 400
                assert (
                    await pool.fetchval(
                        'SELECT count(*) FROM marie_runtime.hitl_response WHERE request_id=%s',
                        review,
                    )
                    == 0
                )

                response = await browser.post(
                    f'/api/reviews/{review}/decision', json={'decision': decision}
                )
                assert response.status_code == 200, response.text
                assert response.json()['status'] == 'completed'
                assert (
                    await studio.post(
                        vote_path, headers=vote_headers, json={'decision': decision}
                    )
                ).status_code == 409
                assert (reviewer, decision) == tuple(
                    await pool.fetchrow(
                        'SELECT user_id, decision FROM marie_runtime.hitl_response WHERE request_id=%s',
                        review,
                    )
                )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.review.completed.v1' AND payload->>'id'=%s",
                        str(review),
                    )
                    == 1
                )
                running = asyncio.create_task(router.run())
                await wait_for(
                    "SELECT 1 FROM marie_scheduler.event_delivery_readable WHERE event->>'id'=%s AND target->>'binding'='invoice-results' AND status='succeeded'",
                    str(review),
                )
                [completed] = [
                    row for row in await reviews() if row['id'] == str(review)
                ]
                assert (
                    completed['status'] == 'completed'
                    and completed['decision'] == decision
                )
                assert not completed.get('publication_id')
                if decision == 'reject':
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.event_delivery_readable WHERE event->>'id'=%s AND target->>'binding'='invoice-publish'",
                            str(review),
                        )
                        == 0
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-publish'"
                        )
                        == 0
                    )
                    continue
                publish_job, publish_dag = await wait_for(
                    "SELECT id,dag_id FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-publish'"
                )
                attempt, receipt = await execute_job(
                    pool, publish_job, publish_dag, publication_executor
                )
                assert receipt['source_job_id'] == str(job)
                assert receipt['note'] == snapshot['note']
                assert receipt['proposal_sha256'] == snapshot['proposal_sha256']
                assert await finish(
                    scheduler.repository, publish_job, publish_dag, attempt, receipt
                )
                assert not await finish(
                    scheduler.repository, publish_job, publish_dag, attempt, receipt
                )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-publish'"
                    )
                    == 1
                )
                async with asyncio.timeout(20):
                    while True:
                        history = await reviews()
                        [approved] = [
                            row for row in history if row['id'] == str(review)
                        ]
                        if approved.get('publication_id'):
                            break
                        await asyncio.sleep(0.05)
                assert approved['publication_id'] == receipt['publication_id']
                [rejected] = [row for row in history if row['decision'] == 'reject']
                assert rejected['status'] == 'completed' and not rejected.get(
                    'publication_id'
                )
        finally:
            router.stop()
            await running
