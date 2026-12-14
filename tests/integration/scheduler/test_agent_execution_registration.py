from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from marie.query_planner.base import ExecutorEndpointQueryDefinition, Query, QueryPlan
from marie.scheduler.models import WorkInfo
from marie.scheduler.state import WorkState
from tests.integration.scheduler._queue_consumer_harness import owned_database


@pytest.mark.parametrize('isolated', [False, True])
async def test_core_agent_dag_uses_the_shared_scheduler_schema(
    isolated: bool, sandbox_releases: Path
) -> None:
    endpoint = "agent_executor://agent/execute"
    task = {"task": "Return the delivery date."}
    dag_id, job_id, second_job = (str(uuid4()) for _ in range(3))
    now = datetime.now(timezone.utc)
    first = WorkInfo(
        id=job_id,
        dag_id=dag_id,
        name="agent",
        data={"metadata": {"on": endpoint, "op_params": task}},
        state=WorkState.CREATED,
        retry_limit=1,
        retry_delay=0,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=60,
        keep_until=now + timedelta(days=1),
    )
    second = first.model_copy(update={"id": second_job, "dependencies": [job_id]})
    plan = QueryPlan(
        nodes=[
            Query(
                task_id=job.id,
                query_str=task["task"],
                dependencies=job.dependencies or [],
                definition=ExecutorEndpointQueryDefinition(
                    endpoint=endpoint, params=task
                ),
            )
            for job in (first, second)
        ]
    )
    async with owned_database() as (repo, conn, config):
        org = uuid4()
        if isolated:
            first.data['metadata']['organization_id'] = str(org)
            assert repo._job_payload(first, first)['organization_id'] is None
            second.data = {"metadata": {"on": "legacy://run"}}
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM pg_tables WHERE schemaname='marie_scheduler' "
                "AND starts_with(tablename, 'invoice_')"
            )
            == 0
        )
        first._organization_id = org
        await repo.create_queue("agent")
        assert await repo.create_dag_with_jobs(
            dag_id, plan, [first, second], first
        ) == (True, dag_id)
        assert await conn.fetchval(
            "SELECT sandbox IS NULL FROM marie_scheduler.job WHERE id=%s", second_job
        )
        assert await repo.lease_jobs([job_id], "scheduler", 60, "agent") == {job_id}
        attempts = await repo.activate_from_lease([job_id], "scheduler", 60, "gateway")
        reloaded = await repo.get_job_by_id(job_id)
        assert reloaded.data == first.data
        assert reloaded._organization_id == org
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE organization_id=%s AND NOT coalesce(sandbox ? 'organization_id', false)",
                org,
            )
            == 2
        )
        assert (
            await conn.fetchval(
                "SELECT count(DISTINCT id) FROM marie_scheduler.job_history WHERE organization_id=%s",
                org,
            )
            == 2
        )
        assert (
            await conn.fetchval(
                "SELECT executor FROM marie_scheduler.job_attempt WHERE run_attempt_id=%s",
                attempts[job_id],
            )
            == "agent_executor"
        )
        if isolated:
            from marie.executor.agent.sandbox_allocation import SandboxStore, snapshot
            from marie.executor.agent.sandbox_contracts import (
                AttemptDeployment,
                ClaimInput,
                resolve_binding,
            )

            store = SandboxStore('marie_scheduler')
            worker = uuid4()
            selector, identity = snapshot(reloaded.data)
            binding = resolve_binding(
                AttemptDeployment.from_config(
                    {
                        'release': 'sandbox-canary',
                        'workloads': ['default'],
                    }
                ),
                endpoint,
                selector,
                organization_id=org,
            )
            attempt = attempts[job_id]
            claim = ClaimInput(
                job_id=job_id,
                run_attempt_id=attempt,
                run_owner='scheduler',
                organization_id=org,
                route=endpoint,
                worker_incarnation=worker,
                dispatch_epoch=1,
                host_id='test',
                input_digest=identity,
            )
            async with conn.transaction():
                assert await store.target(conn, job_id, attempt, 'scheduler', 0, worker)
                await store.claim_and_record(conn, claim, binding)
        assert await repo.complete_job(
            job_id,
            "agent",
            run_owner="scheduler",
            run_attempt_id=attempts[job_id],
        ) == int(not isolated)
        assert await repo.cancel_jobs([second_job]) == 1
        assert (await repo.get_job_by_id(second_job)).state == WorkState.CANCELLED
