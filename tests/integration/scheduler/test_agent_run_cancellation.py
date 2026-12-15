"""Exercise package-run cancellation through the installed scheduler schema."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.executor.agent.sandbox_allocation import SandboxStore, snapshot
from marie.executor.agent.sandbox_contracts import Binding, ClaimInput
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.repository import JobRepository
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.suspension import SuspensionStore
from marie.serve.runtimes.gateway.marie.agent_run_commands import (
    request_agent_cancellation,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.runtime_identity import SEED_MEMBER
from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag
from tests.integration.scheduler.test_durable_suspension import (
    activate,
    request,
    seed_active,
)

SCHEMA = 'marie_scheduler'
ROUTE = 'agent_executor://agent/execute'


def package_data() -> dict:
    return {
        'metadata': {
            'on': ROUTE,
            'op_params': {
                'agent_id': str(uuid4()),
                'workload': 'repository-agent',
                'task': 'answer',
            },
            'agent_package_digest': 'a' * 64,
        }
    }


async def test_queued_cancel_uses_normal_dag_failure_and_keeps_audit_separate() -> None:
    async with owned_database() as (repo, tx, _):
        org, member = uuid4(), uuid4()
        dag, (selected, sibling, dependent) = await seed_dag(
            repo, tx, 'agent', children=3
        )
        await tx.execute(
            'UPDATE marie_scheduler.job SET organization_id=%s,data=%s WHERE id=%s',
            org,
            Jsonb(package_data()),
            selected,
        )
        await tx.execute(
            "INSERT INTO marie_scheduler.job_dependencies VALUES ('agent',%s,'agent',%s)",
            dependent,
            selected,
        )
        assert await repo.lease_jobs([selected], 'owner', 60, 'agent') == {selected}
        params = dict(
            job_id=selected,
            organization_id=org,
            requested_by=member,
            reason='Wrong input',
        )
        params['run_created_at'] = await tx.fetchval(
            'SELECT created_on FROM marie_scheduler.job WHERE id=%s', selected
        )
        for overrides, error in (
            ({'organization_id': uuid4()}, LookupError),
            ({'job_id': sibling}, LookupError),
            ({'run_attempt_id': uuid4()}, ValueError),
        ):
            with pytest.raises(error):
                await request_agent_cancellation(repo, **(params | overrides))
        assert (await request_agent_cancellation(repo, **params))[
            'state'
        ] == 'cancelled'
        assert (
            await request_agent_cancellation(repo, **(params | {'reason': 'second'}))
        )['state'] == 'cancelled'
        assert not await repo.activate_from_lease([selected], 'owner', 60, 'gateway')
        assert await repo.resolve_dag_state(dag) == 'failed'
        assert (
            await tx.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s AND state='created'",
                dag,
            )
            == 2
        )
        assert (
            await repo.cancel_pending_jobs_for_dag(
                dag, {'terminal_dag_state': 'failed'}
            )
            == 2
        )
        assert (
            await tx.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s AND state='cancelled' AND sandbox IS NULL",
                dag,
            )
            == 3
        )
        await tx.execute('SELECT marie_scheduler.reset_dag(%s)', dag)
        with pytest.raises(ValueError, match='run has changed'):
            await request_agent_cancellation(repo, **params)
        assert await tx.fetchrow(
            """SELECT requested_by, reason, run_attempt_id FROM marie_runtime.agent_run_cancellation
               WHERE job_id=%s""",
            selected,
        ) == (member, 'Wrong input', None)
        assert (
            await tx.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s AND state='created'",
                dag,
            )
            == 3
        )


async def test_suspended_run_uses_native_wait_invalidation() -> None:
    async with owned_database() as (repo, tx, _):
        job, dag, sibling, attempt, scope = await seed_active(repo, tx)
        repo.dag_owner = 'gateway'
        await tx.execute(
            "UPDATE marie_scheduler.job SET state='completed' WHERE id=%s", sibling
        )
        await tx.execute(
            'UPDATE marie_scheduler.job SET data=%s WHERE id=%s',
            Jsonb(package_data()),
            job,
        )
        wait = await SuspensionStore(repo._pool).suspend(
            **(request(job, attempt) | {'proposal': {'kind': 'agent_tool'}})
        )
        await tx.execute(
            """INSERT INTO marie_runtime.hitl_request(job_id,dag_id,node_task_id,request_type,title,context_data)
               VALUES (%s,%s,'tool','approval','Review',%s)""",
            job,
            dag,
            Jsonb({**scope, 'suspension_id': str(wait['id'])}),
        )
        assert (
            await tx.fetchval('SELECT state FROM marie_scheduler.dag WHERE id=%s', dag)
            == 'suspended'
        )
        result = await request_agent_cancellation(
            repo, job_id=job, requested_by=uuid4(), reason='Stop', **scope
        )
        assert result['state'] == 'cancelled'
        assert (
            await tx.fetchval('SELECT state FROM marie_scheduler.dag WHERE id=%s', dag)
            == 'failed'
        )
        assert (
            await tx.fetchval(
                'SELECT state FROM marie_scheduler.job_suspension WHERE id=%s',
                wait['id'],
            )
            == 'cancelled'
        )
        assert (
            await tx.fetchval(
                'SELECT status FROM marie_runtime.hitl_request WHERE job_id=%s', job
            )
            == 'cancelled'
        )


async def test_live_dag_owner_settles_last_queued_cancel_without_a_terminal_rpc() -> (
    None
):
    async with owned_database() as (repo, tx, config):
        org, member = uuid4(), uuid4()
        dag, (job,) = await seed_dag(repo, tx, 'agent', entrypoint=ROUTE)
        await tx.execute(
            'UPDATE marie_scheduler.job SET data=%s,organization_id=%s WHERE id=%s',
            Jsonb(package_data()),
            org,
            job,
        )
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(config, row_factory=tuple_row, autocommit=True)
        owner = JobRepository(config, pool=pool, dag_owner='live-owner')
        service = DAGManagementService(
            owner,
            MemoryFrontier(),
            {},
            subscribed_queues=frozenset({'agent'}),
            owned_admission=True,
            slot_snapshot_provider=lambda: {'agent_executor': 1},
        )
        try:
            assert await service.hydrate_single_dag(dag)
            assert service.is_admitted(dag)
            await service.start_sync(sync_interval=0.05)
            cancelled = await request_agent_cancellation(
                repo,
                job_id=job,
                organization_id=org,
                requested_by=member,
                reason='Changed input',
            )
            assert cancelled['state'] == 'cancelled'
            async with asyncio.timeout(5):
                while dag in service.active_dags:
                    await asyncio.sleep(0.05)
            assert await tx.fetchrow(
                'SELECT state,run_owner,run_lease_expires_at>now() FROM marie_scheduler.dag WHERE id=%s',
                dag,
            ) == ('failed', 'live-owner', True)
        finally:
            await service.stop_sync()
            await pool.close()


async def test_unclaimed_session_cancellation_clears_only_the_matching_turn() -> None:
    async with owned_database() as (repo, tx, _):
        org, member, turn, thread = (uuid4() for _ in range(4))
        dag, (job,) = await seed_dag(repo, tx, 'agent')
        data = package_data()
        data['metadata'].update(ref_type='agent_turn', ref_id=str(turn))
        await tx.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Agent','agent',%s)",
            org,
            member,
        )
        await tx.execute(SEED_MEMBER, org, member, 'member')
        await tx.execute(
            'INSERT INTO marie_runtime.agent_thread(id,organization_id,user_id,pending_turn_id,pending_job_id) VALUES (%s,%s,%s,%s,%s)',
            thread,
            org,
            member,
            turn,
            job,
        )
        await tx.execute(
            'UPDATE marie_scheduler.job SET data=%s,organization_id=%s WHERE id=%s',
            Jsonb(data),
            org,
            job,
        )
        attempt = await activate(tx, job)
        result = await request_agent_cancellation(
            repo,
            job_id=job,
            organization_id=org,
            requested_by=member,
            reason='Cancel',
            run_attempt_id=attempt,
        )
        assert result['state'] == 'cancelled'
        assert await tx.fetchrow(
            'SELECT pending_turn_id,pending_job_id FROM marie_runtime.agent_thread WHERE id=%s',
            thread,
        ) == (None, None)
        assert not await SandboxStore(SCHEMA).target(
            tx, job, attempt, 'owner', 0, uuid4()
        )
        assert await repo.resolve_dag_state(dag) == 'failed'


@pytest.mark.parametrize('outcome', ['publish', 'cancel', 'queued_retry'])
async def test_locked_publication_cancellation_and_restart_recovery(
    outcome: str,
) -> None:
    async with owned_database() as (repo, tx, config):
        org, member, worker = uuid4(), uuid4(), uuid4()
        dag, (job,) = await seed_dag(repo, tx, 'agent')
        data = package_data()
        await tx.execute(
            'UPDATE marie_scheduler.job SET data=%s,organization_id=%s WHERE id=%s',
            Jsonb(data),
            org,
            job,
        )
        attempt = await activate(tx, job)
        store = SandboxStore(SCHEMA)
        binding = Binding(
            organization_id=org,
            route=ROUTE,
            runtime={
                'provider': 'self_hosted',
                'profile': 'box',
                'profile_digest': 'a' * 64,
            },
            image_digest='b' * 64,
            timeout_seconds=60,
            max_input_bytes=2048,
            max_output_bytes=2048,
            target={
                'contract': 'repository_agent',
                'workload': 'repository-agent',
                'profile_digest': 'c' * 64,
                'policy': 'box',
                'agent_id': data['metadata']['op_params']['agent_id'],
                'manifest_digest': 'a' * 64,
            },
        )
        async with tx.transaction():
            assert await store.target(tx, job, attempt, 'owner', 0, worker)
            claim, _ = await store.claim_and_record(
                tx,
                ClaimInput(
                    job_id=job,
                    run_attempt_id=attempt,
                    run_owner='owner',
                    organization_id=org,
                    route=ROUTE,
                    dispatch_epoch=1,
                    worker_incarnation=worker,
                    host_id='node',
                    input_digest=snapshot(data)[1],
                ),
                binding,
            )
            for phase in ('launching', 'ready', 'running'):
                version, _ = await store.revalidate(tx, claim)
                assert await store.advance(tx, attempt, version, phase)
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(config, row_factory=tuple_row, autocommit=True)
        competing = JobRepository(config, pool=pool)
        args = dict(
            job_id=job,
            organization_id=org,
            requested_by=member,
            reason='Original',
            run_attempt_id=attempt,
        )
        try:

            async def publish() -> bool:
                async with pool.acquire() as other, other.transaction():
                    return await store.commit_result(other, claim, {'answer': 'winner'})

            if outcome == 'queued_retry':
                accepted, retry = await competing.transition_job_attempt_terminal(
                    job_id=job,
                    queue_name='agent',
                    dag_id=dag,
                    run_owner='owner',
                    run_attempt_id=str(attempt),
                    scheduler_lease_owner='owner',
                    gateway_instance_id='gw',
                    terminal_status='FAILED',
                    source='worker',
                )
                assert accepted and retry == 'retry'
                assert (
                    await request_agent_cancellation(
                        competing, **(args | {'run_attempt_id': None})
                    )
                )['state'] == 'cancelled'
                assert not await competing.lease_jobs([job], 'owner', 60, 'agent')
                assert await tx.fetchrow(
                    """SELECT j.state,a.terminal_status FROM marie_scheduler.job j JOIN marie_scheduler.job_attempt a
                       ON a.job_id=j.id WHERE j.id=%s""",
                    job,
                ) == ('cancelled', 'FAILED')
                return
            if outcome == 'publish':
                async with tx.transaction():
                    assert await store.commit_result(tx, claim, {'answer': 'winner'})
                    raced = asyncio.create_task(
                        request_agent_cancellation(competing, **args)
                    )
                    await asyncio.sleep(0.05)
                    assert not raced.done()
                assert (await raced)['state'] == 'completed'
                assert await tx.fetchrow(
                    'SELECT output,(SELECT count(*) FROM marie_runtime.agent_run_cancellation) FROM marie_scheduler.job WHERE id=%s',
                    job,
                ) == ({'answer': 'winner'}, 0)
                return
            async with tx.transaction():
                assert (await request_agent_cancellation(repo, **args))[
                    'state'
                ] == 'cancelled'
                raced = asyncio.create_task(publish())
                await asyncio.sleep(0.05)
                assert not raced.done()
            assert not await raced
            assert (
                await request_agent_cancellation(
                    competing, **(args | {'reason': 'again'})
                )
            )['state'] == 'cancelled'
            for status in ('FAILED', 'SUCCEEDED', 'STOPPED'):
                accepted, _ = await competing.transition_job_attempt_terminal(
                    job_id=job,
                    queue_name='agent',
                    dag_id=dag,
                    run_owner='owner',
                    run_attempt_id=str(attempt),
                    scheduler_lease_owner='owner',
                    gateway_instance_id='gw',
                    terminal_status=status,
                    source='late',
                )
                assert not accepted
            await tx.execute(
                'UPDATE marie_scheduler.job SET run_lease_expires_at=now() WHERE id=%s',
                job,
            )
            assert not await competing.recover_expired_run_leases(
                subscribed_queues=None
            )
            assert await tx.fetchrow(
                'SELECT state,output,retry_count FROM marie_scheduler.job WHERE id=%s',
                job,
            ) == ('cancelled', None, 0)
            assert await tx.fetchrow(
                """SELECT a.terminal_status,a.terminal_accepted,r.reason FROM marie_scheduler.job_attempt a
                   JOIN marie_runtime.agent_run_cancellation r USING(run_attempt_id) WHERE a.run_attempt_id=%s""",
                attempt,
            ) == ('STOPPED', True, 'Original')
            assert (await request_agent_cancellation(competing, **args))[
                'state'
            ] == 'cancelled'
        finally:
            await pool.close()


async def test_ordinary_dag_ignores_opaque_sandbox_metadata() -> None:
    async with owned_database() as (repo, tx, _):
        assert not await tx.fetchval(
            """SELECT EXISTS (
                  SELECT FROM information_schema.columns
                  WHERE table_schema='marie_scheduler' AND table_name IN ('job','job_history','dag')
                    AND column_name='cancel_request'
               )"""
        )
        dag, (job, dependent) = await seed_dag(repo, tx, 'ordinary', children=2)
        await tx.execute(
            "INSERT INTO marie_scheduler.job_dependencies VALUES ('ordinary',%s,'ordinary',%s)",
            dependent,
            job,
        )
        await tx.execute(
            'UPDATE marie_scheduler.job SET sandbox=%s WHERE id=%s',
            Jsonb({'cancel_request': {'reason': 'unrelated'}}),
            job,
        )
        assert await repo.lease_jobs([job], 'owner', 60, 'ordinary') == {job}
        assert await repo.cancel_job(job, 'ordinary') == 1
        rows = await repo.load_hydratable_jobs(
            [dag], subscribed_queues=frozenset({'ordinary'})
        )
        assert {r['id']: r['dependencies'] for _, r in rows} == {dependent: []}
        assert await repo.resolve_dag_state(dag) == 'failed'
        assert (
            await tx.fetchval(
                'SELECT state FROM marie_scheduler.job WHERE id=%s', dependent
            )
            == 'created'
        )
        await tx.execute('SELECT marie_scheduler.reset_dag(%s)', dag)
        assert (
            await tx.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s AND state='created'",
                dag,
            )
            == 2
        )
