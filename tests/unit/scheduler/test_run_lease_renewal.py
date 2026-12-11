import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from marie.job.common import JobStatus
from marie.scheduler.models import OwnedRunLease
from marie.scheduler.psql import PostgreSQLJobScheduler


def renewal_repository(*jobs: SimpleNamespace | OwnedRunLease) -> SimpleNamespace:
    async def pages(owner: str, ttl_seconds: int):
        assert owner == "scheduler-1"
        assert ttl_seconds == 60
        yield [
            OwnedRunLease(
                job.id,
                job.dag_id,
                job.run_owner,
                job.run_attempt_id,
                getattr(job, "data", {}).get("metadata", {}).get("on"),
            )
            for job in jobs
        ]

    return SimpleNamespace(run_lease_renewal_pages=pages)


def build_scheduler(
    work_item: SimpleNamespace | OwnedRunLease, job_info: SimpleNamespace
) -> PostgreSQLJobScheduler:
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.subscribed_queues = None
    scheduler.repository = renewal_repository(work_item)
    scheduler.run_ttl_seconds = 60
    scheduler.job_manager = SimpleNamespace(
        job_info_client=lambda: SimpleNamespace(
            get_info=AsyncMock(return_value=job_info)
        )
    )
    scheduler.repository.extend_run_lease = AsyncMock(return_value={work_item.id})
    scheduler._semaphore_store = MagicMock()
    scheduler._semaphore_store.renew.return_value = True
    scheduler._scheduler_counter = MagicMock()
    scheduler.logger = MagicMock()
    scheduler.gateway_instance_id = "gateway-1"
    scheduler.lease_owner = "scheduler-1"
    return scheduler


@pytest.mark.asyncio
async def test_dedicated_loop_renews_matching_running_attempt() -> None:
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    job_info = SimpleNamespace(
        status=JobStatus.RUNNING,
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    scheduler = build_scheduler(work_item, job_info)

    await scheduler._renew_active_run_leases()

    scheduler.repository.extend_run_lease.assert_awaited_once_with(
        job_ids=["job-1"],
        owner="scheduler-1",
        run_attempt_id="attempt-1",
        extend_seconds=60,
    )
    scheduler._scheduler_counter.assert_not_called()
    scheduler._semaphore_store.renew.assert_not_called()


@pytest.mark.asyncio
async def test_dedicated_loop_does_not_renew_foreign_attempt() -> None:
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        run_owner="scheduler-old",
        run_attempt_id="attempt-1",
    )
    get_info = AsyncMock()
    scheduler = build_scheduler(work_item, SimpleNamespace())
    scheduler.job_manager = SimpleNamespace(
        job_info_client=lambda: SimpleNamespace(get_info=get_info)
    )

    await scheduler._renew_active_run_leases()

    get_info.assert_not_awaited()
    scheduler._semaphore_store.renew.assert_not_called()
    scheduler.repository.extend_run_lease.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("still_owned", [True, False])
async def test_pending_attempt_renews_ticket_before_run_lease(
    still_owned: bool,
) -> None:
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        data={"metadata": {"on": "mock_executor_a://document/process"}},
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    job_info = SimpleNamespace(
        status=JobStatus.PENDING,
        runtime_env={},
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    scheduler = build_scheduler(work_item, job_info)
    scheduler.repository.extend_run_lease.return_value = (
        {work_item.id} if still_owned else set()
    )
    calls = MagicMock()
    calls.attach_mock(scheduler._semaphore_store.renew, "ticket")
    calls.attach_mock(scheduler.repository.extend_run_lease, "lease")

    await scheduler._renew_active_run_leases()

    assert [call[0] for call in calls.mock_calls] == ["ticket", "lease"]
    scheduler._semaphore_store.renew.assert_called_once_with(
        "mock_executor_a",
        "job-1",
        owner="job-1",
        run_attempt_id="attempt-1",
    )
    scheduler.repository.extend_run_lease.assert_awaited_once_with(
        job_ids=["job-1"],
        owner="scheduler-1",
        run_attempt_id="attempt-1",
        extend_seconds=60,
    )
    if still_owned:
        scheduler._scheduler_counter.assert_not_called()
    else:
        scheduler._scheduler_counter.assert_called_once_with(
            "run_lease_extend_stale_attempt_total",
            job_id=work_item.id,
            dag_id=work_item.dag_id,
            status=JobStatus.PENDING.value,
            run_owner=work_item.run_owner,
            run_attempt_id=work_item.run_attempt_id,
            source="renewal_loop",
        )


@pytest.mark.asyncio
async def test_pending_attempt_does_not_extend_run_lease_when_ticket_is_stale() -> None:
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        data={"metadata": {"on": "mock_executor_a://document/process"}},
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    job_info = SimpleNamespace(
        status=JobStatus.PENDING,
        runtime_env={},
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    scheduler = build_scheduler(work_item, job_info)
    scheduler._semaphore_store.renew.return_value = False

    await scheduler._renew_active_run_leases()

    scheduler.repository.extend_run_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_dedicated_loop_rejects_stale_storage_attempt() -> None:
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        run_owner="scheduler-1",
        run_attempt_id="attempt-2",
    )
    job_info = SimpleNamespace(
        status=JobStatus.RUNNING,
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    scheduler = build_scheduler(work_item, job_info)

    await scheduler._renew_active_run_leases()

    scheduler.repository.extend_run_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_one_storage_error_does_not_block_other_renewals() -> None:
    failed = SimpleNamespace(
        id="job-failed",
        dag_id="dag-1",
        run_owner="scheduler-1",
        run_attempt_id="attempt-failed",
    )
    healthy = SimpleNamespace(
        id="job-healthy",
        dag_id="dag-1",
        run_owner="scheduler-1",
        run_attempt_id="attempt-healthy",
    )
    healthy_info = SimpleNamespace(
        status=JobStatus.RUNNING,
        run_owner="scheduler-1",
        run_attempt_id="attempt-healthy",
    )
    get_info = AsyncMock(
        side_effect=[RuntimeError("storage unavailable"), healthy_info]
    )
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.subscribed_queues = None
    scheduler.repository = renewal_repository(failed, healthy)
    scheduler.run_ttl_seconds = 60
    scheduler.job_manager = SimpleNamespace(
        job_info_client=lambda: SimpleNamespace(get_info=get_info)
    )
    scheduler.repository.extend_run_lease = AsyncMock(return_value={healthy.id})
    scheduler._semaphore_store = MagicMock()
    scheduler._scheduler_counter = MagicMock()
    scheduler.logger = MagicMock()
    scheduler.gateway_instance_id = "gateway-1"
    scheduler.lease_owner = "scheduler-1"

    await scheduler._renew_active_run_leases()

    scheduler.repository.extend_run_lease.assert_awaited_once_with(
        job_ids=[healthy.id],
        owner="scheduler-1",
        run_attempt_id="attempt-healthy",
        extend_seconds=60,
    )
    scheduler.logger.error.assert_called_once()


async def test_pending_unknown_handoff_expires_for_recovery() -> None:
    item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
        data={"metadata": {"on": "extract://default"}},
    )
    info = SimpleNamespace(
        status=JobStatus.PENDING,
        run_owner=item.run_owner,
        run_attempt_id=item.run_attempt_id,
        runtime_env={"dispatch_unknown": True},
    )
    scheduler = build_scheduler(item, info)
    await scheduler._renew_active_run_leases()
    scheduler.repository.extend_run_lease.assert_not_awaited()
    scheduler._semaphore_store.renew.assert_not_called()


async def test_renewal_tick_requires_dag_ownership_and_propagates_cancellation() -> (
    None
):
    events = []
    renewing = asyncio.Event()

    async def renew_dags() -> None:
        events.append("dag")
        if len(events) == 1:
            raise RuntimeError("database unavailable")

    async def renew_attempts() -> None:
        events.append("attempt")
        renewing.set()
        await asyncio.Future()

    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.running = True
    scheduler.run_lease_renewal_interval_seconds = 0
    scheduler.dag_service = SimpleNamespace(renew_ownership=renew_dags)
    scheduler._renew_active_run_leases = renew_attempts
    scheduler.logger = MagicMock()

    task = asyncio.create_task(scheduler._renew_run_leases())
    try:
        await asyncio.wait_for(renewing.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert events == ["dag", "dag", "attempt"]
    scheduler.logger.error.assert_called_once()


async def test_incomplete_scan_preserves_unconfirmed_attempts() -> None:
    first = OwnedRunLease("first", "dag", "scheduler-1", "seen", "extract")
    client = SimpleNamespace(
        unconfirmed_attempts={"seen", "later-page"},
        get_info=AsyncMock(return_value=None),
    )

    async def interrupted_pages(
        _owner: str, _ttl: int
    ) -> AsyncIterator[list[OwnedRunLease]]:
        yield [first]
        raise RuntimeError("page read failed")

    scheduler = build_scheduler(first, SimpleNamespace())
    scheduler.job_manager = SimpleNamespace(job_info_client=lambda: client)
    scheduler.repository.run_lease_renewal_pages = interrupted_pages
    with pytest.raises(RuntimeError, match="page read failed"):
        await scheduler._renew_active_run_leases()

    client.get_info.assert_awaited_once_with("first")
    assert client.unconfirmed_attempts == {"seen", "later-page"}
