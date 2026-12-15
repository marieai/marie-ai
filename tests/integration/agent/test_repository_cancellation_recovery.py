"""Recover sandbox resources independently of a cancelled job."""

import asyncio
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from marie.executor.agent.sandbox_allocation import SandboxStore, snapshot
from marie.executor.agent.sandbox_contracts import Binding, ClaimInput
from marie.executor.agent.sandbox_provider import Observation
from marie.executor.agent.sandbox_recovery import Lifecycle
from marie.job.common import JobInfo, JobInfoStorageClient, JobStatus
from marie.serve.runtimes.gateway.marie.agent_run_commands import (
    request_agent_cancellation,
)
from marie.storage.kv.psql import PostgreSQLKV
from tests.integration.scheduler._queue_consumer_harness import production_database
from tests.integration.scheduler.test_durable_suspension import seed_active
from tests.integration.scheduler.test_sandbox_allocations import ROUTE, claim
from tests.integration.scheduler.test_sandbox_recovery import FixtureProvider


async def test_restarted_supervisor_settles_cancellation_before_lease_expiry() -> None:
    async with production_database() as (repo, conn, config):
        pool = repo._pool
        store = SandboxStore('marie_scheduler')
        db = pool, store
        job, _, _, attempt, scope = await seed_active(repo, conn)
        org, agent = UUID(scope['organization_id']), uuid4()
        digest = 'd' * 64
        envelope = {
            'metadata': {
                'on': ROUTE,
                'agent_package_digest': digest,
                'op_params': {
                    'agent_id': str(agent),
                    'workload': 'repository-agent',
                    'task': 'Summarize',
                },
            }
        }
        c = ClaimInput(
            job_id=job,
            run_attempt_id=attempt,
            organization_id=org,
            route=ROUTE,
            run_owner='owner',
            dispatch_epoch=1,
            worker_incarnation=uuid4(),
            host_id='host',
            input_digest=snapshot(envelope)[1],
        )
        binding = Binding(
            organization_id=org,
            route=ROUTE,
            image_digest='a' * 64,
            runtime={
                'provider': 'self_hosted',
                'profile': 'canary',
                'profile_digest': 'b' * 64,
            },
            target={
                'contract': 'repository_agent',
                'workload': 'repository-agent',
                'policy': 'box',
                'profile_digest': 'c' * 64,
                'agent_id': agent,
                'manifest_digest': digest,
            },
            timeout_seconds=60,
            max_input_bytes=1024,
            max_output_bytes=1024,
        )
        await pool.execute(
            'UPDATE marie_scheduler.job SET data=%s WHERE id=%s',
            Jsonb(envelope),
            c.job_id,
        )
        await pool.execute(
            "UPDATE marie_scheduler.job_attempt SET executor='agent_executor' WHERE run_attempt_id=%s",
            attempt,
        )
        assert await store.reserve(
            pool, job, attempt, c.run_owner, 0, c.worker_incarnation, 'proof'
        )
        claimed = await claim(db, c, binding)
        original = Lifecycle(pool, store.schema)
        provider = FixtureProvider()
        await original.run_claimed(await original.load(claimed), provider, b'{}')

        receipt = await request_agent_cancellation(
            repo,
            job_id=job,
            organization_id=org,
            requested_by=uuid4(),
            reason='Stop the package',
            run_attempt_id=attempt,
        )
        assert receipt['state'] == 'cancelled'
        assert await pool.fetchval(
            """SELECT j.state='cancelled' AND j.run_attempt_id IS NULL AND r.cleanup='pending'
               FROM marie_scheduler.job j JOIN marie_scheduler.execution_resource r ON r.job_id=j.id
               WHERE j.id=%s""",
            job,
        )
        async with pool.acquire() as tx, tx.transaction():
            assert not await store.commit_result(tx, claimed, {'text': 'late result'})
        restarted = Lifecycle(pool, store.schema)
        provider.outcome = Observation.UNKNOWN
        reaper = asyncio.create_task(
            restarted.recover(node=c.host_id, provider=provider)
        )
        try:
            async with asyncio.timeout(10):
                while not await pool.fetchval(
                    'SELECT cleanup_failures FROM marie_scheduler.execution_resource WHERE run_attempt_id=%s',
                    attempt,
                ):
                    await asyncio.sleep(0.05)
                provider.outcome = Observation.DISPOSED
                while not await pool.fetchval(
                    "SELECT cleanup='confirmed' FROM marie_scheduler.execution_resource WHERE run_attempt_id=%s",
                    attempt,
                ):
                    await asyncio.sleep(0.05)
        finally:
            reaper.cancel()
            await asyncio.gather(reaper, return_exceptions=True)
        assert provider.stopped == 2
        assert await pool.fetchval(
            """SELECT j.state='cancelled' AND j.output IS NULL AND a.terminal_status='STOPPED'
               FROM marie_scheduler.job j JOIN marie_scheduler.job_attempt a ON a.job_id=j.id
               WHERE j.id=%s""",
            job,
        )


async def test_cancel_queued_retry_preserves_worker_failure() -> None:
    async with production_database() as (repo, conn, config):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        metadata = {
            'metadata': {
                'on': ROUTE,
                'agent_package_digest': 'a' * 64,
                'op_params': {
                    'workload': 'repository-agent',
                    'task': 'Summarize',
                    'agent_id': str(uuid4()),
                },
            }
        }
        await conn.execute(
            """UPDATE marie_scheduler.job SET state='retry',data=%s WHERE id=%s""",
            Jsonb(metadata),
            job,
        )
        await conn.execute(
            """UPDATE marie_scheduler.job_attempt SET terminal_at=clock_timestamp(),
               terminal_status='FAILED',terminal_source='executor' WHERE run_attempt_id=%s""",
            attempt,
        )
        client = JobInfoStorageClient(
            PostgreSQLKV({**config, 'default_table': 'worker_status'})
        )
        try:
            failed = JobInfo(
                JobStatus.FAILED,
                ROUTE,
                metadata=metadata,
                run_owner='owner',
                run_attempt_id=str(attempt),
                end_time=12345,
                message='Package failed',
            )
            await client.put_info(job, failed)
            receipt = await request_agent_cancellation(
                repo,
                job_id=job,
                organization_id=scope['organization_id'],
                requested_by=uuid4(),
                reason='Skip the retry',
            )
            assert receipt['state'] == 'cancelled'
            assert await client.get_info(job) == failed
        finally:
            await client.close()
