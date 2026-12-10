import asyncio
import json

import psycopg
import pytest
from psycopg import sql

from marie.constants import JOB_STATUS_NOTIFICATION_CHANNEL
from marie.job.common import JobInfo, JobInfoStorageClient, JobStatus
from marie.storage.kv.psql import PostgreSQLKV
from tests.integration.scheduler._queue_consumer_harness import owned_database


async def test_only_current_attempt_commits_one_terminal_record_and_notification(
    monkeypatch,
):
    async with owned_database(install_schema=False) as (_, db, config):
        storage = PostgreSQLKV({**config, 'default_table': 'runtime_info'})
        client = JobInfoStorageClient(storage)
        try:
            async with await psycopg.AsyncConnection.connect(
                host=config['hostname'],
                port=config['port'],
                user=config['username'],
                dbname=config['database'],
                autocommit=True,
            ) as listener:
                await listener.execute(
                    sql.SQL("LISTEN {}").format(
                        sql.Identifier(JOB_STATUS_NOTIFICATION_CHANNEL)
                    )
                )
                first = JobInfo(
                    JobStatus.RUNNING,
                    'executor://run',
                    run_owner='owner',
                    run_attempt_id='A',
                )
                second = JobInfo(
                    JobStatus.PENDING,
                    'executor://run',
                    run_owner='owner',
                    run_attempt_id='B',
                )
                await client.put_info('job', first)

                put = storage.internal_kv_put

                async def replace_before_update(*args, **kwargs):
                    monkeypatch.setattr(storage, 'internal_kv_put', put)
                    await client.put_info('job', second)
                    return await put(*args, **kwargs)

                monkeypatch.setattr(storage, 'internal_kv_put', replace_before_update)
                assert (
                    await client.put_status(
                        'job', JobStatus.FAILED, expected_attempt=('owner', 'A')
                    )
                    is None
                )
                assert await client.get_info('job') == second

                # Both writers read B before either attempts its conditional UPDATE.
                barrier = asyncio.Barrier(2)

                async def race_updates(*args, **kwargs):
                    await barrier.wait()
                    return await put(*args, **kwargs)

                monkeypatch.setattr(storage, 'internal_kv_put', race_updates)
                winners = await asyncio.gather(
                    *[
                        client.put_status(
                            'job',
                            JobStatus.SUCCEEDED,
                            expected_attempt=('owner', 'B'),
                            jobinfo_replace_kwargs={
                                'runtime_env': {'job_output': {'winner': writer}}
                            },
                        )
                        for writer in ['worker', 'supervisor']
                    ]
                )
                saved = await client.get_info('job')
                assert [info for info in winners if info is not None] == [saved]
                assert saved.run_attempt_id == 'B'
                assert saved.runtime_env['job_output']['winner'] in {
                    'worker',
                    'supervisor',
                }
                assert (
                    await client.put_status(
                        'job',
                        JobStatus.FAILED,
                        force=True,
                        expected_attempt=('owner', 'B'),
                    )
                    is None
                )
                assert (
                    await db.fetchval(
                        "SELECT count(*) FROM runtime_info_history WHERE value->>'status' IN ('FAILED','SUCCEEDED')"
                    )
                    == 1
                )
                notices = [
                    json.loads(n.payload) async for n in listener.notifies(timeout=0.15)
                ]
                assert notices == [
                    {
                        'job_id': 'job',
                        'run_owner': 'owner',
                        'run_attempt_id': 'B',
                        'status': 'SUCCEEDED',
                        'has_job_output': True,
                    }
                ]
        finally:
            await storage.close()


@pytest.mark.parametrize(
    "disposition", ["active", "already_running", "expired", "recovered", "replaced"]
)
async def test_worker_admission_checks_current_lease_with_stale_ticket_and_runtime_record(
    disposition,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
    from tests.integration.scheduler.test_durable_suspension import seed_active

    async with owned_database() as (repo, conn, config):
        job, _, _, attempt, _ = await seed_active(repo, conn)
        client = JobInfoStorageClient(
            PostgreSQLKV({**config, 'default_table': 'worker_info'})
        )
        try:
            await client.put_info(
                job,
                JobInfo(
                    entrypoint='worker://run',
                    status=JobStatus.PENDING,
                    run_owner='owner',
                    run_attempt_id=str(attempt),
                ),
            )
            if disposition in ("expired", "recovered"):
                await conn.execute(
                    "UPDATE marie_scheduler.job SET run_lease_expires_at=now()-interval '2 hours' WHERE id=%s",
                    job,
                )
            if disposition == "recovered":
                recovered = await repo.recover_expired_run_leases(
                    subscribed_queues=None
                )
                assert [row.id for row in recovered] == [job]
            elif disposition == "replaced":
                await conn.execute(
                    "UPDATE marie_scheduler.job SET run_owner='new-owner',run_attempt_id=gen_random_uuid() WHERE id=%s",
                    job,
                )
            worker = object.__new__(WorkerRequestHandler)
            worker.logger = MagicMock()
            worker.args = SimpleNamespace(name='worker')
            worker._deployment = 'worker'
            worker._executor = MagicMock()
            worker._batchqueue_config = {}
            worker._executor.requests = {'/run': object()}
            worker._executor.__acall__ = AsyncMock()
            worker._job_info_client = client
            worker._set_deployment_status = MagicMock()
            worker._sem_default_ttl = 30
            worker._sem_track = MagicMock(return_value=True)
            worker._sem_untrack = MagicMock()
            worker._schedule_deployment_ready_after_terminal = MagicMock()
            worker._request_attributes = MagicMock(return_value={})
            request = SimpleNamespace(
                header=SimpleNamespace(exec_endpoint='/run'), docs=[]
            )
            params = {
                'job_id': job,
                'run_owner': 'owner',
                'run_attempt_id': str(attempt),
            }
            worker._setup_requests = lambda *_args: ([request], params)
            if disposition == "already_running":
                await client.put_status(
                    job, JobStatus.RUNNING, expected_attempt=('owner', str(attempt))
                )
                with pytest.raises(RuntimeError, match='already started'):
                    await worker.handle([request])
                worker._sem_untrack.assert_called_once_with(
                    job, release=False, expected_attempt=('owner', str(attempt))
                )
                worker._executor.__acall__.assert_not_awaited()
                return
            if disposition == "active":
                await worker._record_started_job(job, [request], params)
                assert (await client.get_info(job)).status == JobStatus.RUNNING
                worker._sem_untrack.assert_not_called()
                return
            with pytest.raises(RuntimeError, match='no longer active'):
                await worker.handle([request])
            worker._executor.__acall__.assert_not_awaited()
            worker._sem_untrack.assert_called_once_with(
                job, release=True, expected_attempt=('owner', str(attempt))
            )
            assert (await client.get_info(job)).status == JobStatus.PENDING
        finally:
            await client.close()
