import asyncio
import json

import psycopg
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
