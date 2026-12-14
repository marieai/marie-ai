"""Run the installed scheduler activation and terminal SQL against a real sandbox job."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.events.manage_access import set_grant
from marie.events.webhook_sources import provision_source
from marie.executor.agent.sandbox_allocation import SandboxStore, sandbox_pin, snapshot
from marie.executor.agent.sandbox_contracts import (
    Binding,
    Claim,
    ClaimInput,
)
from marie.executor.agent.sandbox_recovery import Lifecycle
from marie.scheduler.repository import JobRepository
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)
from tests.events.runtime_identity import seed_runtime_key
from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag
from tests.integration.scheduler.test_durable_suspension import activate
from tests.integration.scheduler.test_sandbox_allocations import DATA, ROUTE
from tests.integration.scheduler.test_sandbox_allocations import db as db
from tests.integration.scheduler.test_sandbox_recovery import FixtureProvider


@dataclass
class Running:
    repo: JobRepository
    tx: AsyncPostgresConnection
    competing: JobRepository
    store: SandboxStore
    winner: Claim
    lifecycle: Lifecycle
    provider: FixtureProvider
    params: dict[str, Any]
    config: dict[str, Any]


@asynccontextmanager
async def _running() -> AsyncIterator[Running]:
    async with owned_database() as (repo, tx, config):
        store = SandboxStore('marie_scheduler')
        org, worker = uuid4(), uuid4()
        b = Binding(
            organization_id=org,
            route=ROUTE,
            runtime={
                'provider': 'self_hosted',
                'profile': 'demo',
                'profile_digest': '1' * 64,
            },
            image_digest='2' * 64,
            timeout_seconds=60,
            max_input_bytes=2048,
            max_output_bytes=2048,
            target={
                'contract': 'application',
                'workload': 'python',
                'profile_digest': '3' * 64,
                'policy': 'box',
            },
        )
        dag, [job] = await seed_dag(repo, tx, 'sandbox', entrypoint=ROUTE)
        _, identity = snapshot(DATA)
        async with tx.transaction():
            await tx.execute(
                'UPDATE marie_scheduler.job SET data=%s, organization_id=%s, sandbox=%s WHERE id=%s',
                Jsonb(DATA),
                org,
                Jsonb(sandbox_pin(identity, b.digest)),
                job,
            )
        attempt = await activate(tx, job)
        async with tx.transaction():
            assert await store.target(tx, job, attempt, 'owner', 0, worker)
            c = ClaimInput(
                job_id=job,
                run_attempt_id=attempt,
                run_owner='owner',
                organization_id=org,
                route=ROUTE,
                worker_incarnation=worker,
                dispatch_epoch=1,
                host_id='host',
                input_digest=identity,
            )
            winner, row = await store.claim_and_record(tx, c, b)

        pool = AsyncPostgresConnectionPool()
        await pool.initialize(config, row_factory=tuple_row)
        try:
            lifecycle = Lifecycle(pool, store.schema)
            provider = FixtureProvider()
            await lifecycle.run_claimed(lifecycle.restore(row, winner), provider, b'{}')
            yield Running(
                repo,
                tx,
                type(repo)(config=config, pool=pool),
                store,
                winner,
                lifecycle,
                provider,
                dict(
                    job_id=job,
                    queue_name='sandbox',
                    dag_id=dag,
                    run_owner='owner',
                    run_attempt_id=str(attempt),
                    scheduler_lease_owner='owner',
                    gateway_instance_id='gw',
                    source='worker',
                ),
                config,
            )
        finally:
            await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['STOPPED', 'FAILED', 'cancel', 'bulk', 'attempt'])
async def test_terminal_cannot_supersede_publication(action: str) -> None:
    async with _running() as case:
        tx, competing, params = case.tx, case.competing, case.params
        async with tx.transaction():
            assert await case.store.commit_result(
                tx, case.winner, {'on_complete': 'done', 'text': '42'}
            )
            job = params['job_id']
            if action == 'cancel':
                call = competing.cancel_job(job, 'sandbox')
            elif action == 'bulk':
                call = competing.cancel_jobs([job])
            elif action == 'attempt':
                call = competing.cancel_job_attempt(
                    job, 'sandbox', 'owner', params['run_attempt_id']
                )
            else:
                call = competing.transition_job_attempt_terminal(
                    terminal_status=action, **params
                )
            run = asyncio.create_task(call)
            async with asyncio.timeout(5):
                while not await tx.fetchval(
                    "SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND wait_event_type='Lock'"
                ):
                    if run.done():
                        pytest.fail(f'Expected lock wait, got {run.result()}')
                    await asyncio.sleep(0.01)
        accepted = await asyncio.wait_for(run, 5)
        if isinstance(accepted, tuple):
            accepted, _ = accepted
        state = await tx.fetchrow(
            "SELECT state::text, output->>'text' FROM marie_scheduler.job WHERE id=%s",
            params['job_id'],
        )
        assert not accepted
        assert tuple(state) == ('active', '42')


async def test_cancellation_before_publication_blocks_result() -> None:
    async with _running() as case:
        repo, tx, params = case.repo, case.tx, case.params
        assert await repo.cancel_job(params['job_id'], 'sandbox') == 1
        async with tx.transaction():
            assert not await case.store.commit_result(tx, case.winner, {'text': '42'})


async def _register_emitter(case: Running) -> None:
    org = case.winner.claim_input.organization_id
    principal = uuid4()
    source = '/native/sandbox'
    with psycopg.connect(
        host=case.config['hostname'],
        port=case.config['port'],
        user=case.config['username'],
        dbname=case.config['database'],
    ) as conn:
        conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Test','sandbox',%s)",
            (org, uuid4()),
        )
        _, credential, _ = seed_runtime_key(conn, org)
        set_grant(
            conn, principal, credential, org, scopes={'events:emit'}, sources={source}
        )
    registration = await provision_source(
        case.tx,
        'sandbox',
        'workflow',
        dict(
            source=source,
            queue='sandbox',
            planner='test',
            node='run',
            type='completed',
            input_path='$.output',
            publisher_principal_id=str(principal),
        ),
        organization_id=org,
    )
    data = dict(
        metadata=dict(
            DATA['metadata'], planner='test', name='run', organization_id=str(org)
        ),
        event_credential_id=str(credential),
        event_source_registration_id=str(registration),
    )
    await case.tx.execute(
        'UPDATE marie_scheduler.job SET data=%s WHERE id=%s',
        Jsonb(data),
        case.params['job_id'],
    )


@pytest.mark.parametrize('lost', [False, True])
async def test_event_handoff_uses_winner(lost: bool) -> None:
    async with _running() as case:
        repo, tx, params = case.repo, case.tx, case.params
        job = params['job_id']
        repo.event_bus_enabled = True
        await _register_emitter(case)
        output = {'on_complete': 'done', 'text': '42'}
        async with tx.transaction():
            with pytest.raises(ValueError, match='result'):
                await case.store.commit_result(tx, case.winner, None)  # type: ignore[arg-type]
            assert await case.store.commit_result(tx, case.winner, output)
        if lost:
            await tx.execute(
                'UPDATE marie_scheduler.job SET run_lease_expires_at=now() WHERE id=%s',
                job,
            )
            recovered = await repo.recover_expired_run_leases(subscribed_queues=None)
            assert [r.recovered_state for r in recovered] == ['completed']
        else:
            ok, state = await repo.transition_job_attempt_terminal(
                **params,
                terminal_status='SUCCEEDED',
                output_metadata={'text': 'different'},
            )
            assert ok and state == 'completed'
        assert not await repo.recover_expired_run_leases(subscribed_queues=None)
        assert not (
            await repo.transition_job_attempt_terminal(
                **params, terminal_status='SUCCEEDED'
            )
        )[0]
        assert (
            await tx.fetchval(
                "SELECT output FROM marie_scheduler.job WHERE state='completed' AND id=%s",
                job,
            )
            == output
        )
        events = await tx.fetch(
            "SELECT payload->'data' FROM marie_scheduler.event_log WHERE payload->>'producerjobid'=%s",
            str(job),
        )
        assert [row[0] for row in events] == [output]
        assert await case.lifecycle.cleanup(
            case.winner.claim_input.run_attempt_id, provider=case.provider
        )


def test_organization_spoof_in_op_params() -> None:
    data = {
        'metadata': {
            'on': ROUTE,
            'op_params': {
                'workload': 'python',
                'task': 'answer',
                'organization_id': str(uuid4()),
            },
        }
    }
    with pytest.raises(ValueError):
        snapshot(data)
    data['metadata'].update(
        on='extract_t://document/extract',
        asset_sha256='a' * 64,
        uri='s3://test/input.pdf',
    )
    with pytest.raises(ValueError):
        snapshot(data)


async def test_expiry_cannot_publish_after_recovery_claim() -> None:
    async with _running() as case:
        job = case.params['job_id']
        await case.tx.execute(
            'UPDATE marie_scheduler.job SET run_lease_expires_at=now() WHERE id=%s',
            job,
        )
        async with case.tx.transaction():
            assert (
                await case.tx.fetchval(
                    'SELECT id::text FROM marie_scheduler.claim_expired_run_leases(NULL, 1)'
                )
                == job
            )
            async with (
                case.lifecycle.pool.acquire() as contender,
                contender.transaction(),
            ):
                assert not await case.store.commit_result(
                    contender, case.winner, {'text': 'late'}
                )
        assert not await case.tx.fetchval(
            'SELECT output FROM marie_scheduler.job WHERE id=%s', job
        )


@pytest.mark.parametrize('other', ['complete', 'batch', 'failure'])
async def test_other_scheduler_paths_cannot_replace_a_published_result(
    other: str,
) -> None:
    async with _running() as case:
        job = case.params['job_id']
        async with case.tx.transaction():
            assert await case.store.commit_result(case.tx, case.winner, {'text': '42'})
        if other == 'complete':
            assert not await case.repo.complete_job(job, 'sandbox', force=True)
        elif other == 'batch':
            assert not await case.repo.complete_job_attempts(
                {job: ('sandbox', case.params['run_attempt_id'])}, run_owner='owner'
            )
        else:
            count, _ = await case.repo.fail_job(job, 'sandbox')
            assert not count
        assert (
            await case.tx.fetchval(
                "SELECT output->>'text' FROM marie_scheduler.job WHERE id=%s", job
            )
            == '42'
        )


async def test_retention_keeps_pending_resources_until_cleanup() -> None:
    async with _running() as case:
        tx = case.tx
        await tx.execute(
            "UPDATE marie_scheduler.job SET state='cancelled', completed_on=now()"
        )
        await tx.execute(
            "UPDATE marie_scheduler.dag SET state='cancelled', completed_on=now()-interval '2 days'"
        )
        purge = 'SELECT * FROM marie_scheduler.purge_dags_older_than(24)'
        assert await tx.fetchrow(purge) == (1, 1)
        resources = 'SELECT cleanup FROM marie_scheduler.execution_resource'
        assert await tx.fetchval(resources) == 'pending'
        assert await case.lifecycle.cleanup(
            case.winner.handle.attempt_id, provider=case.provider
        )
        await tx.fetchrow(purge)
        assert await tx.fetchval(resources) is None


async def test_retention_waits_for_extraction_write_confirmation() -> None:
    async with _running() as case:
        tx = case.tx
        async with tx.transaction():
            assert await case.store.commit_result(tx, case.winner, {'text': '42'})
            assert await case.store.reserve_materialization(tx, case.winner)
        assert (
            await case.repo.transition_job_attempt_terminal(
                **case.params, terminal_status='SUCCEEDED'
            )
        )[0]
        await tx.execute(
            "UPDATE marie_scheduler.dag SET state='completed', completed_on=now()-interval '2 days'"
        )
        purge = 'SELECT * FROM marie_scheduler.purge_dags_older_than(24)'
        assert await tx.fetchrow(purge) == (0, 0)
        await tx.execute(
            """UPDATE marie_scheduler.job
               SET sandbox=jsonb_set(sandbox,'{materialization}','"confirmed"')"""
        )
        assert await tx.fetchrow(purge) == (1, 1)
