"""Exercise the Studio job command through the HTTP bearer boundary and PostgreSQL."""

from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from psycopg.types.json import Jsonb

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.job.common import JobInfo, JobInfoStorageClient, JobStatus
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.storage.kv.psql import PostgreSQLKV
from tests.integration.scheduler._queue_consumer_harness import (
    owned_database,
    seed_dag,
)
from tests.integration.scheduler.test_durable_suspension import activate
from tests.unit.serve.runtimes.gateway.test_invoke_trace_input import (
    invoke_app as invoke_app,
)


@pytest.mark.parametrize('stage', ['queued', 'active', 'unclaimed'])
async def test_cancel_job_over_http(
    invoke_app, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    app, gateway, _ = invoke_app
    monkeypatch.delattr(gateway, 'decode_request')
    org, agent, user = (uuid4() for _ in range(3))
    scoped, unscoped = (KeyGenerator.generate_key('mas_') for _ in range(2))
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(
        dict(
            name='studio',
            api_key=scoped,
            organization_id=str(org),
            scopes=['job:cancel'],
        )
    )
    APIKeyManager.add_key(
        dict(name='submit', api_key=unscoped, organization_id=str(org))
    )
    async with (
        owned_database() as (repo, conn, config),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url='http://gateway',
        ) as client,
    ):
        monkeypatch.setattr(gateway.job_scheduler, 'repository', repo)
        gateway.job_scheduler.dag_service = DAGManagementService(
            repo, MemoryFrontier(), {}, subscribed_queues=None
        )
        route = 'agent_executor://agent/execute'
        dag, jobs = await seed_dag(repo, conn, 'test', children=2, entrypoint=route)
        await conn.execute(
            'UPDATE marie_scheduler.job SET organization_id=%s, data=%s WHERE dag_id=%s',
            org,
            Jsonb(
                {
                    'metadata': {
                        'on': route,
                        'op_params': {
                            'workload': 'repository-agent',
                            'agent_id': str(agent),
                        },
                        'agent_package_digest': '1' * 64,
                    }
                }
            ),
            dag,
        )
        if stage == 'unclaimed':
            repo.dag_owner = 'gateway'
        if stage == 'active':
            attempt = str(await activate(conn, jobs[0]))
            worker = JobInfoStorageClient(
                PostgreSQLKV({**config, 'default_table': 'worker_status'})
            )
            gateway.job_scheduler.job_manager = SimpleNamespace(
                job_info_client=lambda: worker
            )
            await worker.put_info(
                jobs[0],
                JobInfo(
                    JobStatus.RUNNING, route, run_owner='owner', run_attempt_id=attempt
                ),
            )
        command = dict(
            command='agent_run',
            action='cancel',
            job_id=jobs[0],
            organization_id=str(org),
            requested_by=str(user),
            reason='Superseded request',
            run_created_at=await conn.fetchval(
                "SELECT to_jsonb(created_on) #>> '{}' FROM marie_scheduler.job WHERE id=%s",
                jobs[0],
            ),
        )

        async def send(token: str, body: dict) -> dict:
            response = await client.post(
                '/api/v1/invoke',
                headers={'Authorization': f'Bearer {token}'},
                json={'parameters': {'invoke_action': body}},
            )
            response.raise_for_status()
            return response.json()['parameters']

        # A token in the JSON must never replace the authenticated service identity.
        assert (await send(unscoped, {**command, 'api_key': scoped}))[
            'code'
        ] == 'forbidden'
        assert (await send(scoped, {**command, 'organization_id': str(uuid4())}))[
            'code'
        ] == 'forbidden'
        for _ in range(2):
            reply = await send(scoped, command)
            assert reply['status'] == 'ok'
            assert reply['state'] == 'cancelled'
            assert reply['job_id'] == jobs[0]
        if stage == 'active':
            try:
                assert (await worker.get_info(jobs[0])).status == JobStatus.STOPPED
                assert (
                    await worker.put_status(
                        jobs[0],
                        JobStatus.SUCCEEDED,
                        expected_attempt=('owner', attempt),
                    )
                    is None
                )
            finally:
                await worker.close()
        assert (
            await conn.fetchval(
                'SELECT state FROM marie_scheduler.dag WHERE id=%s', dag
            )
            == 'failed'
        )
        state, actor, reason = await conn.fetchrow(
            """SELECT j.state::text, r.requested_by::text, r.reason FROM marie_scheduler.job j
               JOIN marie_runtime.agent_run_cancellation r ON r.job_id=j.id WHERE j.id=%s""",
            jobs[0],
        )
        assert (state, actor, reason) == ('cancelled', str(user), command['reason'])
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', jobs[1]
            )
            == 'cancelled'
        )

        # Studio's explicit rerun reuses the job UUID. A delayed retry belongs
        # to the generation the user saw when they opened the confirmation.
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='created',created_on=clock_timestamp() WHERE id=%s",
            jobs[0],
        )
        assert (await send(scoped, command))['code'] == 'conflict'
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', jobs[0]
            )
            == 'created'
        )
