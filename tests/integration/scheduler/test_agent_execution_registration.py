from datetime import datetime, timedelta, timezone
from uuid import uuid4

from marie.query_planner.base import ExecutorEndpointQueryDefinition, Query, QueryPlan
from marie.scheduler.models import WorkInfo
from marie.scheduler.state import WorkState
from tests.integration.scheduler._queue_consumer_harness import owned_database


async def test_core_agent_dag_uses_the_shared_scheduler_schema() -> None:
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
    async with owned_database() as (repo, conn, _):
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM pg_tables WHERE schemaname='marie_scheduler' "
                "AND starts_with(tablename, 'invoice_')"
            )
            == 0
        )
        await repo.create_queue("agent")
        assert await repo.create_dag_with_jobs(
            dag_id, plan, [first, second], first
        ) == (True, dag_id)
        assert await repo.lease_jobs([job_id], "scheduler", 60, "agent") == {job_id}
        attempts = await repo.activate_from_lease([job_id], "scheduler", 60, "gateway")
        reloaded = await repo.get_job_by_id(job_id)
        assert reloaded.data == first.data
        assert (
            await conn.fetchval(
                "SELECT executor FROM marie_scheduler.job_attempt WHERE run_attempt_id=%s",
                attempts[job_id],
            )
            == "agent_executor"
        )
        assert (
            await repo.complete_job(
                job_id,
                "agent",
                run_owner="scheduler",
                run_attempt_id=attempts[job_id],
            )
            == 1
        )
        assert await repo.cancel_jobs([second_job]) == 1
        assert (await repo.get_job_by_id(second_job)).state == WorkState.CANCELLED
