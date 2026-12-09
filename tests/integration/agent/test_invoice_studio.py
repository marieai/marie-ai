"""Opt-in cross-service qualification using Studio's schema and signed HTTP vote."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from psycopg.conninfo import conninfo_to_dict

pytest.importorskip('marie_workflow_examples')

from marie_workflow_examples.invoice.executor import InvoiceProposalExecutor
from marie_workflow_examples.invoice.registrations import manifest

from marie.auth.api_key_manager import APIKeyManager
from marie.events.gateway import register_event_routes
from marie.events.manage_access import set_grant
from marie.events.routing import EventRouter
from marie.events.webhook_sources import provision_source
from tests.events.conftest import ORG, SCHEMA, TENANT
from tests.events.conftest import event_database as event_database
from tests.events.studio_identity import install_studio_identity, seed_studio_key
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
    environment = {
        **os.environ,
        'DATABASE_URL': database_url,
        'DOTENV_CONFIG_PATH': '/dev/null',
    }
    ddl = subprocess.run(
        [
            'pnpm',
            'exec',
            'prisma',
            'migrate',
            'diff',
            '--from-empty',
            '--to-schema',
            'prisma/schema.prisma',
            '--script',
        ],
        cwd=studio_checkout / 'packages/@marie/db',
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    statements = re.findall(
        r'CREATE (?:TYPE|TABLE) "marie_studio"\."(?:hitl_(?:request_status|request_type|priority|request|response|notification)|organization_membership(?:_role|_status)?)" [\s\S]*?;',
        ddl,
    )
    assert len(statements) == 9, 'Studio HITL schema changed; inspect the generated DDL'
    source = f'urn:marie:tenant:{TENANT}:invoice-submitted'
    with psycopg.connect(dsn) as conn:
        conn.execute('CREATE SCHEMA IF NOT EXISTS marie_studio')
        for statement in statements:
            conn.execute(statement)
        install_studio_identity(conn)
        token, key_id, reviewer = seed_studio_key(conn, ORG)
        set_grant(
            conn,
            uuid4(),
            key_id,
            TENANT,
            scopes=['events:publish', 'events:read', 'events:rules:write'],
            sources=[source],
        )
    await pool.execute(
        (SCHEMA / '108_event_review_completion.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    await pool.execute('SELECT marie_scheduler.install_event_review_completion()')
    registrations = manifest(ORG, TENANT, reviewer, 'checks', 'test')
    for name, spec in registrations['targets'].items():
        await dispatch.provision(name, spec, organization_id=ORG, tenant_id=TENANT)
    async with pool.acquire() as conn:
        await provision_source(
            conn,
            'invoice-proposed',
            'workflow',
            registrations['source'],
            organization_id=ORG,
            tenant_id=TENANT,
        )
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

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url='http://gateway.test',
        headers={'Authorization': 'Bearer ' + token},
    ) as client:
        for rule in registrations['rules']:
            response = await client.post('/api/events/rules', json=rule)
            assert response.status_code == 200, response.text
        running = asyncio.create_task(router.run())
        try:
            for revision, decision in enumerate(('reject', 'approve'), start=1):
                event = {
                    'specversion': '1.0',
                    'id': f'invoice-17-revision-{revision}',
                    'source': source,
                    'type': 'example.invoice.submitted.v1',
                    'datacontenttype': 'application/json',
                    'data': {
                        'document_id': 'doc-17',
                        'document_revision': revision,
                        'invoice_number': 'INV-17',
                        'currency': 'USD',
                        'total_minor_units': 11925,
                    },
                }
                for expected in ('accepted', 'duplicate'):
                    response = await client.post(
                        '/api/events/put',
                        content=json.dumps(event),
                        headers={'Content-Type': 'application/cloudevents+json'},
                    )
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
                    "SELECT r.id,r.request_payload FROM marie_studio.hitl_request r JOIN marie_scheduler.event_delivery d ON d.id=r.id WHERE r.job_id=%s AND d.status='succeeded'",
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
                        'SELECT count(*) FROM marie_studio.hitl_request WHERE job_id=%s',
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
                process = await asyncio.create_subprocess_exec(
                    str(studio_checkout / 'packages/api/node_modules/.bin/tsx'),
                    '--tsconfig',
                    str(studio_checkout / 'packages/api/tsconfig.json'),
                    str(Path(__file__).with_name('studio_review.mts')),
                    str(studio_checkout),
                    str(review),
                    str(reviewer),
                    decision,
                    env=environment,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(process.communicate(), 45)
                except (TimeoutError, asyncio.CancelledError):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await asyncio.wait_for(process.communicate(), 5)
                    raise
                assert process.returncode == 0, (stdout + stderr).decode()
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.review.completed.v1' AND payload->>'id'=%s",
                        str(review),
                    )
                    == 1
                )
                running = asyncio.create_task(router.run())
                await wait_for(
                    'SELECT 1 WHERE NOT EXISTS(SELECT 1 FROM marie_scheduler.event_bus_pending)'
                )
                if decision == 'reject':
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.event_delivery WHERE event->>'id'=%s AND target->>'binding'='invoice-publish'",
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
        finally:
            router.stop()
            await running
