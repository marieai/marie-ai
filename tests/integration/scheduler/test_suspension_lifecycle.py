import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from psycopg.rows import tuple_row

from marie.job.common import JobStatus
from marie.scheduler.job_lock import AsyncJobLock
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.scheduler.psql import PostgreSQLJobScheduler
from marie.scheduler.repository import JobRepository
from marie.scheduler.services.attempt_lifecycle_service import AttemptLifecycleService
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.services.maintenance_service import MaintenanceService
from marie.scheduler.state import WorkState
from marie.scheduler.suspension import SuspensionConflict, SuspensionStore
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_durable_suspension import (
    activate,
    request,
    seed_active,
    wake,
)


@pytest.mark.parametrize(
    ("current", "notification"),
    [
        (state, status)
        for state in ("suspended", "created", "active")
        for status in (JobStatus.SUSPENDED, JobStatus.FAILED, JobStatus.STOPPED)
    ]
    + [("suspended", None), ("created", None)],
)
async def test_suspension_notification_preserves_continuation_and_dependencies(
    current: str,
    notification: JobStatus | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, child, attempt, scope = await seed_active(repo, conn)
        origin = await repo.get_job_by_id(job)
        parallel = notification is None and current == "created"
        if parallel:
            await conn.execute(
                "DELETE FROM marie_scheduler.job_dependencies WHERE job_id=%s", child
            )
            await conn.execute(
                "UPDATE marie_scheduler.job SET state='active' WHERE id=%s", child
            )
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait["id"], run_attempt_id=str(attempt))
        if current != "suspended":
            await store.resume(wait["id"], event=wake(), **scope)
        successor = await activate(conn, job) if current == "active" else None
        resident = await repo.get_job_by_id(job) if successor else origin
        frontier = MemoryFrontier()
        frontier.jobs_by_id[job] = resident
        frontier.unmet_count[child] = 0 if parallel else 1
        if parallel:
            frontier.jobs_by_id[child] = await repo.get_job_by_id(child)
        frontier.leased_until[job] = float("inf")
        cache = {job: resident}
        released = []

        async def release(work_item: WorkInfo, run_attempt_id: str) -> None:
            released.append((work_item.id, run_attempt_id))

        control = SimpleNamespace(
            commit_guardrail_route_if_needed=AsyncMock(),
            handle_successful_job_completion=AsyncMock(),
        )
        service = AttemptLifecycleService(
            repository=repo,
            frontier=frontier,
            dag_service=SimpleNamespace(request_admission=AsyncMock()),
            control_flow_service=control,
            status_update_lock=AsyncJobLock(),
            job_cache=cache,
            scheduler_lease_owner="owner",
            gateway_instance_id="gw",
            notify_callback=AsyncMock(),
            counter_callback=lambda *a, **k: None,
            suspension_store=store,
            release_attempt_callback=release,
        )
        if notification is None:
            scheduler = object.__new__(PostgreSQLJobScheduler)
            scheduler.subscribed_queues = frozenset({"agent"})
            scheduler.repository = repo
            scheduler.frontier = frontier
            scheduler.attempt_lifecycle_service = service
            scheduler.logger = service.logger
            scheduler.running = True
            runtime = SimpleNamespace(get_info=AsyncMock(return_value=None))
            scheduler.job_manager = SimpleNamespace(job_info_client=lambda: runtime)

            async def one_cycle(_):
                scheduler.running = False

            with monkeypatch.context() as patch:
                patch.setattr("marie.scheduler.psql.asyncio.sleep", one_cycle)
                await scheduler._sync()
            if parallel:
                runtime.get_info.assert_awaited_once_with(child)
            else:
                runtime.get_info.assert_not_awaited()
        else:
            assert await service.transition_terminal(
                job,
                origin,
                notification,
                run_owner="owner",
                run_attempt_id=str(attempt),
                source="job_event",
                runtime_env=(
                    {"job_suspension": {"id": wait["id"]}}
                    if notification == JobStatus.SUSPENDED
                    else None
                ),
            )
        assert released == [(job, str(attempt))]
        assert frontier.unmet_count[child] == (0 if parallel else 1)
        if parallel:
            assert frontier.jobs_by_id[child].state == WorkState.ACTIVE
            assert (
                await conn.fetchval(
                    "SELECT state FROM marie_scheduler.dag WHERE id=%s", dag
                )
                == "active"
            )
        control.commit_guardrail_route_if_needed.assert_not_awaited()
        control.handle_successful_job_completion.assert_not_awaited()
        if current == "suspended":
            assert resident.state == WorkState.SUSPENDED
            assert resident.run_attempt_id is None
            assert job not in frontier.leased_until
        elif successor:
            assert cache[job].run_attempt_id == str(successor)
            assert cache[job].state == WorkState.ACTIVE
        else:
            assert frontier.jobs_by_id[job].state == WorkState.CREATED
            assert job in frontier._ready_set
        assert (
            await conn.fetchval(
                "SELECT state::text FROM marie_scheduler.job WHERE id=%s", job
            )
            == current
        )


@pytest.mark.parametrize("operation", ["cancel_job", "cancel_pending_jobs_for_dag"])
async def test_cancel_closes_durable_wait(operation: str) -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, _, attempt, _ = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        if operation == "cancel_job":
            assert await repo.cancel_job(job, "agent") == 1
        else:
            assert await repo.cancel_pending_jobs_for_dag(dag) == 2
        assert (
            await conn.fetchval(
                "SELECT state::text FROM marie_scheduler.job WHERE id=%s", job
            )
            == "cancelled"
        )
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.job_suspension WHERE id=%s",
                wait["id"],
            )
            == "cancelled"
        )


async def test_administrative_unsuspend_cannot_wake_durable_wait() -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, _, attempt, _ = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        await store.suspend(**request(job, attempt))
        await conn.execute("SELECT marie_scheduler.unsuspend_work()")
        assert (
            await conn.fetchval(
                "SELECT state::text FROM marie_scheduler.job WHERE id=%s", job
            )
            == "suspended"
        )
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.dag WHERE id=%s", dag
            )
            == "suspended"
        )


@pytest.mark.parametrize("notification", [True, False])
async def test_parallel_branch_resume_refreshes_resident_frontier(
    notification: bool,
) -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, child, attempt, scope = await seed_active(repo, conn)
        # Make the other node an independent active branch.
        await conn.execute(
            "DELETE FROM marie_scheduler.job_dependencies WHERE job_id=%s", child
        )
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='active' WHERE id=%s", child
        )
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait["id"], run_attempt_id=str(attempt))
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.dag WHERE id=%s", dag
            )
            == "active"
        )
        frontier = MemoryFrontier()
        paused = await repo.get_job_by_id(job)
        sibling = await repo.get_job_by_id(child)
        frontier.jobs_by_id.update({job: paused, child: sibling})
        frontier.dag_nodes[dag] = {job, child}
        frontier.unmet_count[job] = 0
        frontier.unmet_count[child] = 0
        cache = {job: paused, child: sibling}
        service = DAGManagementService(
            repo,
            frontier,
            {dag: object()},
            job_cache=cache,
            subscribed_queues=frozenset({"agent"}),
            notify_callback=AsyncMock(),
        )
        await store.resume(wait["id"], event=wake(), **scope)
        if notification:
            await service.handle_state_change(
                {"op": "UPDATE", "dag_id": dag, "state": "active"}
            )
        else:
            await service.sync_once()
        assert frontier.jobs_by_id[job].state == WorkState.CREATED
        assert job in frontier._ready_set
        assert frontier.jobs_by_id[child] is sibling
        assert sibling.state == WorkState.ACTIVE
        assert cache[job] is frontier.jobs_by_id[job]


async def test_administrative_suspend_preserves_ready_continuation() -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait["id"], run_attempt_id=str(attempt))
        await store.resume(wait["id"], event=wake(), **scope)
        await conn.execute("SELECT marie_scheduler.suspend_non_started_work()")
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.dag WHERE id=%s", dag
            )
            == "created"
        )
        assert (
            await conn.fetchval(
                "SELECT state::text FROM marie_scheduler.job WHERE id=%s", job
            )
            == "created"
        )


async def test_hydrated_candidate_keeps_observed_attempt_for_lost_marker_recovery(
    monkeypatch,
):
    async with owned_database() as (repo, conn, _):
        sibling, dag, job, _, scope = await seed_active(repo, conn)
        await conn.execute(
            "UPDATE marie_scheduler.job SET dependencies='[]',data=data || jsonb_build_object('hitl_scope',(SELECT data->'hitl_scope' FROM marie_scheduler.job WHERE id=%s)) WHERE id=%s",
            sibling,
            job,
        )
        rows = await repo.load_hydratable_jobs(
            [dag], subscribed_queues=frozenset({"agent"})
        )
        hydrated = next(data for _, data in rows if data["id"] == job)
        assert "run_owner" in hydrated and "run_attempt_id" in hydrated
        resident = DAGManagementService._work_info_from_hydrated_job(dag, hydrated)
        assert resident.state == WorkState.CREATED
        attempt = await activate(conn, job)
        frontier = MemoryFrontier()
        frontier.jobs_by_id[job] = resident
        frontier.unmet_count[job] = 0
        scheduler = object.__new__(PostgreSQLJobScheduler)
        scheduler.frontier = frontier
        scheduler._job_cache = {job: resident}
        scheduler.repository = repo
        scheduler.subscribed_queues = frozenset({"agent"})
        observed = await repo.get_job_by_id(job)
        scheduler.lease_owner = "owner"
        scheduler.logger = Mock()
        scheduler.dag_service = Mock()
        await scheduler._build_lease_reconciler().reconcile_observed(
            resident, observed, context="test_hydration_race"
        )
        assert resident.run_attempt_id == str(attempt)
        assert resident.run_owner == "owner"
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait["id"], run_attempt_id=str(attempt))
        await store.resume(wait["id"], event=wake(), **scope)
        released = AsyncMock()
        lifecycle = AttemptLifecycleService(
            repository=repo,
            frontier=frontier,
            dag_service=SimpleNamespace(request_admission=AsyncMock()),
            control_flow_service=SimpleNamespace(),
            status_update_lock=AsyncJobLock(),
            job_cache=scheduler._job_cache,
            scheduler_lease_owner="owner",
            gateway_instance_id="test",
            notify_callback=AsyncMock(),
            counter_callback=lambda *a, **k: None,
            suspension_store=store,
            release_attempt_callback=released,
        )
        scheduler.attempt_lifecycle_service = lifecycle
        scheduler.logger = lifecycle.logger
        scheduler.running = True
        runtime = SimpleNamespace(get_info=AsyncMock(return_value=None))
        scheduler.job_manager = SimpleNamespace(job_info_client=lambda: runtime)

        async def one_cycle(_):
            scheduler.running = False

        with monkeypatch.context() as patch:
            patch.setattr("marie.scheduler.psql.asyncio.sleep", one_cycle)
            await scheduler._sync()
        assert frontier.jobs_by_id[job].state == WorkState.CREATED
        assert job in frontier._ready_set
        assert released.await_args.args[1] == str(attempt)
        assert (
            await conn.fetchval(
                "SELECT state::text FROM marie_scheduler.job WHERE id=%s", sibling
            )
            == "active"
        )
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.dag WHERE id=%s", dag
            )
            == "active"
        )


async def test_maintenance_expires_wait_only_in_subscribed_queue() -> None:
    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, _ = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await conn.execute(
            "UPDATE marie_scheduler.job_suspension SET expires_at=%s WHERE id=%s",
            datetime.now(timezone.utc) - timedelta(seconds=1),
            wait["id"],
        )
        service = MaintenanceService(
            repository=repo,
            subscribed_queues=frozenset({"other"}),
            suspension_store=store,
        )
        await service.expire()
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.job_suspension WHERE id=%s",
                wait["id"],
            )
            == "waiting"
        )
        service.subscribed_queues = frozenset({"agent"})
        await service.expire()
        assert (
            await conn.fetchval(
                "SELECT state FROM marie_scheduler.job_suspension WHERE id=%s",
                wait["id"],
            )
            == "expired"
        )


async def test_maintenance_publishes_due_timer_in_subscribed_queue() -> None:
    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, _ = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        args = request(job, attempt)
        args.update(
            reason="timer",
            wait_pattern={},
            wake_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        )
        await store.suspend(**args)
        service = MaintenanceService(
            repository=repo,
            subscribed_queues=frozenset({"other"}),
            suspension_store=store,
        )
        await service.expire()
        query = "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.timer.elapsed.v1'"
        assert await conn.fetchval(query) == 0
        service.subscribed_queues = frozenset({"agent"})
        await service.expire()
        await service.expire()
        assert await conn.fetchval(query) == 1


async def test_concurrent_cancel_and_resume_cannot_revive_cancelled_jobs() -> None:
    async with owned_database() as (_, conn, config):
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(
            dict(config, min_connections=4, max_connections=8),
            row_factory=tuple_row,
            autocommit=True,
        )
        try:
            repo = JobRepository(config, pool=pool)
            store = SuspensionStore(pool)
            waits = []
            for _ in range(10):
                job, _, _, attempt, scope = await seed_active(repo, conn)
                wait = await store.suspend(**request(job, attempt))
                await store.confirm_cleanup(wait["id"], run_attempt_id=str(attempt))
                waits.append((job, wait, scope))

            async def race(job: str, wait: dict, scope: dict) -> None:
                cancel, resume = await asyncio.gather(
                    repo.cancel_job(job, "agent"),
                    store.resume(wait["id"], event=wake(wait["id"]), **scope),
                    return_exceptions=True,
                )
                assert cancel == 1
                assert isinstance(resume, (dict, SuspensionConflict)), resume
                assert await pool.fetchrow(
                    "SELECT state::text,retry_count,run_owner,run_attempt_id,session_id::text FROM marie_scheduler.job WHERE id=%s",
                    job,
                ) == ("cancelled", 0, None, None, wait["session_id"])
                with pytest.raises(SuspensionConflict):
                    await store.resume(
                        wait["id"], event=wake("late-" + wait["id"]), **scope
                    )

            async with asyncio.timeout(15):
                await asyncio.gather(*(race(*item) for item in waits))
        finally:
            await pool.close()
