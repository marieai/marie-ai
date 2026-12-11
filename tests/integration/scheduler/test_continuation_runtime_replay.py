import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from marie.job.common import JobInfo, JobStatus
from marie.job.job_manager import JobManager
from marie.scheduler.repository import JobRepository
from marie.scheduler.suspension import SuspensionStore
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_durable_suspension import (
    request,
    seed_active,
    wake,
)
from tests.unit.job.test_job_suspension import client_with_storage
from tests.unit.scheduler.test_dispatch_confirmation_race import (
    build_scheduler_for_enqueue,
)


@pytest.mark.parametrize(
    "case", ["valid", "same_attempt", "foreign_origin", "stale_dispatch", "raced"]
)
async def test_admitted_continuation_replaces_only_proven_closed_runtime(
    case, monkeypatch
):
    async with owned_database() as (seed, conn, config):
        job, dag, _, origin, scope = await seed_active(seed, conn)
        repo = JobRepository(config, pool=seed._pool, dag_owner="owner")
        await conn.execute(
            "UPDATE marie_scheduler.job SET retry_limit=0 WHERE id=%s", job
        )
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, origin))
        await store.confirm_cleanup(wait["id"], run_attempt_id=str(origin))
        await store.resume(wait["id"], event=wake(), **scope)
        assert await repo.mark_dag_as_active(dag, subscribed_queues=frozenset({"agent"}))
        assert await repo.lease_jobs([job], "owner", 60, "agent") == {job}
        attempt = (await repo.activate_from_lease([job], "owner", 60, "gw"))[job]
        client = client_with_storage()
        old_attempt = (
            attempt
            if case == "same_attempt"
            else str(uuid4()) if case == "foreign_origin" else str(origin)
        )
        runtime = JobInfo(
            status=JobStatus.RUNNING,
            entrypoint="extract://default",
            run_owner="owner",
            run_attempt_id=old_attempt,
        )
        await client.put_info(job, runtime)
        newer = str(uuid4())
        if case == "raced":
            put = client.storage.internal_kv_put

            async def race(*args, **kwargs):
                if kwargs.get("expected_value"):
                    successor = JobInfo(
                        status=JobStatus.RUNNING,
                        entrypoint="extract://default",
                        run_owner="owner",
                        run_attempt_id=newer,
                    )
                    await put(
                        args[0],
                        json.dumps(successor.to_json()).encode(),
                        True,
                        namespace=kwargs["namespace"],
                    )
                return await put(*args, **kwargs)

            monkeypatch.setattr(client.storage, "internal_kv_put", race)

        starts, tasks = [], []

        class Supervisor:
            def __init__(self, **kwargs):
                self.confirmation = kwargs["confirmation_event"]

            async def run(self, **kwargs):
                starts.append(kwargs["initial_job_info"].run_attempt_id)
                self.confirmation.set()

        monkeypatch.setattr("marie.job.job_manager.JobSupervisor", Supervisor)
        monkeypatch.setattr(
            "marie.job.job_manager.run_background_task",
            lambda coro: tasks.append(asyncio.create_task(coro)),
        )
        manager = object.__new__(JobManager)
        manager.logger = Mock()
        manager._job_info_client = client
        manager._recover_running_jobs_event = SimpleNamespace(wait=AsyncMock())
        manager._published_terminal_events = {}
        manager._committed_terminal_events = {}
        manager._terminal_notifications = {}
        manager._active_run_attempts = {}
        manager._active_tasks = set()
        manager.event_logger = None
        manager._get_scheduling_strategy = AsyncMock()
        manager._job_distributor = None
        manager.event_publisher = Mock()
        manager._etcd_client = None
        manager._desired_state_executor = None
        manager._monitor_job = AsyncMock()
        scheduler = build_scheduler_for_enqueue(manager)
        scheduler.repository = repo
        requested_attempt = str(uuid4()) if case == "stale_dispatch" else attempt
        accepted = await scheduler.enqueue(
            await repo.get_job_by_id(job),
            is_retry=False,
            run_owner="owner",
            run_attempt_id=requested_attempt,
        )
        await asyncio.gather(*tasks, *manager._active_tasks)
        assert accepted is (case == "valid")
        assert starts == ([attempt] if case == "valid" else [])
        assert (await client.get_info(job)).run_attempt_id == (
            attempt if case == "valid" else newer if case == "raced" else old_attempt
        )
        assert (
            await conn.fetchval(
                "SELECT retry_count FROM marie_scheduler.job WHERE id=%s", job
            )
            == 0
        )
