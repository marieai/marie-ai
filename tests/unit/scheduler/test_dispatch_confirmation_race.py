import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from marie.job.common import DuplicateJobSubmissionError, JobStatus
from marie.job.dispatch_confirmation import (
    DispatchConfirmation,
    DispatchRejected,
    DispatchUnresolved,
)
from marie.job.job_manager import JobManager
from marie.scheduler.models import WorkInfo
from marie.scheduler.psql import PostgreSQLJobScheduler, _PendingDispatch
from marie.scheduler.state import WorkState
from tests.unit.job.test_job_suspension import client_with_storage


class DuplicateAwareJobManager:
    def __init__(self, existing_status: JobStatus) -> None:
        self.existing_status = existing_status
        self.retry_flags: list[bool] = []

    async def submit_job(
        self,
        *,
        submission_id: str,
        confirmation_event: asyncio.Event,
        is_retry: bool,
        **_fields: Any,
    ) -> str:
        self.retry_flags.append(is_retry)
        if not is_retry:
            raise DuplicateJobSubmissionError(submission_id)
        confirmation_event.set()
        return submission_id

    async def get_job_status(self, _job_id: str) -> JobStatus:
        return self.existing_status


def build_work_item() -> WorkInfo:
    now = datetime.now(timezone.utc)
    return WorkInfo(
        id='06a63f82-cb47-72da-8000-b33e4ceba4a1',
        dag_id='06a63f82-cb47-72da-8000-b33e4ceba49d',
        name='patient_indexing',
        priority=0,
        data={
            'name': 'patient_indexing',
            'metadata': {
                'on': 'patient_indexing_executor://default',
            },
        },
        state=WorkState.ACTIVE,
        retry_limit=1,
        retry_delay=0,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=3600,
        keep_until=now + timedelta(days=1),
        dependencies=[],
        job_level=0,
    )


def build_scheduler_for_enqueue(job_manager: Any) -> PostgreSQLJobScheduler:
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.subscribed_queues = None
    scheduler.logger = MagicMock()
    scheduler.job_manager = job_manager
    scheduler.repository = SimpleNamespace(dispatch_attempt_is_current=AsyncMock(return_value=True))
    scheduler.run_ttl_seconds = 5
    scheduler.lease_owner = 'reset-replay-scheduler'
    scheduler.gateway_instance_id = 'reset-replay-gateway'
    return scheduler


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [JobStatus.SUCCEEDED, JobStatus.SUSPENDED])
async def test_enqueue_replays_reset_job_over_terminal_job_manager_record(
    status: JobStatus,
) -> None:
    job_manager = DuplicateAwareJobManager(status)
    scheduler = build_scheduler_for_enqueue(job_manager)

    enqueued = await scheduler.enqueue(build_work_item(), is_retry=False)

    assert enqueued is True
    assert job_manager.retry_flags == [False, True]


@pytest.mark.asyncio
async def test_enqueue_keeps_duplicate_protection_for_running_job() -> None:
    job_manager = DuplicateAwareJobManager(JobStatus.RUNNING)
    scheduler = build_scheduler_for_enqueue(job_manager)

    enqueued = await scheduler.enqueue(build_work_item(), is_retry=False)

    assert enqueued is False
    assert job_manager.retry_flags == [False]


async def test_enqueue_rechecks_ownership_before_terminal_replay() -> None:
    job = build_work_item()
    manager = MagicMock()
    manager.submit_job = AsyncMock(side_effect=DuplicateJobSubmissionError(job.id))
    manager.job_info_client().get_info = AsyncMock(
        return_value=SimpleNamespace(
            run_owner='previous', run_attempt_id='old', status=JobStatus.SUCCEEDED
        )
    )
    scheduler = build_scheduler_for_enqueue(manager)
    scheduler.repository.dispatch_attempt_is_current.side_effect = [True, False]

    with pytest.raises(DispatchUnresolved, match='dag_or_attempt_lease_lost'):
        await scheduler._enqueue_attempt(job, run_owner='owner', run_attempt_id='new')

    assert scheduler.repository.dispatch_attempt_is_current.await_count == 2
    manager.submit_job.assert_awaited_once()


@pytest.mark.parametrize('handed_off', [False, True])
async def test_cancelled_submission_marks_only_a_handed_off_attempt_unknown(
    handed_off: bool,
) -> None:
    submitting = asyncio.Event()

    async def submit(*, confirmation_event: DispatchConfirmation, **_fields: Any) -> None:
        confirmation_event.handed_off = handed_off
        submitting.set()
        await asyncio.Future()

    manager = MagicMock()
    manager.submit_job = submit
    mark_unknown = AsyncMock()
    manager.job_info_client().mark_dispatch_unknown = mark_unknown
    scheduler = build_scheduler_for_enqueue(manager)
    job = build_work_item()
    task = asyncio.create_task(
        scheduler._enqueue_attempt(job, run_owner='owner', run_attempt_id='attempt')
    )
    await asyncio.wait_for(submitting.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if handed_off:
        mark_unknown.assert_awaited_once_with(job.id, ('owner', 'attempt'))
    else:
        mark_unknown.assert_not_awaited()


def managed_scheduler(send):
    manager = object.__new__(JobManager)
    manager.logger = MagicMock()
    manager.event_logger = None
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    manager._job_info_client = client_with_storage()
    manager._etcd_client = MagicMock()
    manager._desired_state_executor = SimpleNamespace(
        schedule_new_epoch=AsyncMock(return_value=SimpleNamespace(epoch=7))
    )
    manager._job_distributor = SimpleNamespace(send_nowait=send)
    manager._recover_running_jobs_event = asyncio.Event()
    manager._recover_running_jobs_event.set()
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager._terminal_notifications = {}
    manager._active_run_attempts = {}
    manager._active_tasks = set()
    manager._get_scheduling_strategy = AsyncMock()
    manager._monitor_job = AsyncMock()
    manager._publish_terminal_event = AsyncMock()
    scheduler = build_scheduler_for_enqueue(manager)
    scheduler.run_ttl_seconds = 1
    scheduler.running = False
    scheduler._job_cache = {}
    scheduler.frontier = SimpleNamespace(update_job_state=AsyncMock())
    scheduler._handle_dispatch_failure = AsyncMock()
    wi = build_work_item()
    pending = _PendingDispatch(
        wi,
        'patient_indexing_executor',
        wi.id,
        scheduler.lease_owner,
        '10000000-0000-4000-8000-000000000001',
    )
    return scheduler, manager, pending


async def test_timeout_before_handoff_cancels_the_submitter():
    send = AsyncMock()
    scheduler, manager, pending = managed_scheduler(send)
    manager._recover_running_jobs_event.clear()
    await scheduler._settle_pending_dispatch(pending, time.perf_counter())
    manager._recover_running_jobs_event.set()
    assert not manager._active_tasks
    send.assert_not_awaited()
    assert 'dispatch_timeout' in str(
        scheduler._handle_dispatch_failure.await_args.args[3]
    )


@pytest.mark.parametrize('late', ['admitted', 'rejected', 'after_recovery_window'])
async def test_timeout_after_handoff_preserves_ticket_until_disposition(late):
    send_started = asyncio.Event()
    allow_send = asyncio.Event()

    async def send_nowait(**kwargs):
        async def deliver():
            send_started.set()
            await allow_send.wait()
            if late != 'admitted':
                raise DispatchRejected('pre_send_rejected')
            if late == 'admitted':
                await kwargs['send_callback'][0](
                    [], {'address': 'worker:123', 'deployment': 'worker'}
                )
                await manager._job_info_client.put_status(
                    pending.work_info.id,
                    JobStatus.SUCCEEDED,
                    expected_attempt=(pending.run_owner, pending.run_attempt_id),
                )
                return SimpleNamespace(status=SimpleNamespace(code=0))

        return asyncio.create_task(deliver())

    scheduler, manager, pending = managed_scheduler(send_nowait)
    task = asyncio.create_task(
        scheduler._settle_pending_dispatch(pending, time.perf_counter())
    )
    await asyncio.wait_for(send_started.wait(), 2)

    async def wait_for_unknown():
        while True:
            info = await manager._job_info_client.get_info(pending.work_info.id)
            if (info.runtime_env or {}).get('dispatch_unknown'):
                return
            await asyncio.sleep(0.005)

    try:
        await asyncio.wait_for(wait_for_unknown(), 2)
        scheduler._handle_dispatch_failure.assert_not_awaited()
        if late != 'after_recovery_window':
            allow_send.set()
        await asyncio.wait_for(task, 2)
        if late == 'rejected':
            assert 'pre_send_rejected' in str(
                scheduler._handle_dispatch_failure.await_args.args[3]
            )
        else:
            scheduler._handle_dispatch_failure.assert_not_awaited()
    finally:
        allow_send.set()
        await task
    if late == 'after_recovery_window':
        # The finalizer must leave recovery in charge of both the state and the ticket.
        supervisor = manager._monitor_job.await_args.kwargs["job_supervisor"]
        await asyncio.gather(*supervisor._active_tasks)
        info = await manager._job_info_client.get_info(pending.work_info.id)
        assert info.status == JobStatus.PENDING
        assert info.runtime_env['dispatch_unknown']


async def test_no_replica_rejection_reaches_scheduler_before_timeout():
    from marie.serve.networking import GrpcConnectionPool

    pool = object.__new__(GrpcConnectionPool)
    pool._connections = SimpleNamespace(get_replicas=lambda *_args: None)
    pool._logger = MagicMock()

    async def send_nowait(**kwargs):
        async def deliver():
            return pool.send_requests_once(
                [], 'worker', send_callback=kwargs['send_callback']
            )

        return asyncio.create_task(deliver())

    scheduler, manager, pending = managed_scheduler(send_nowait)
    scheduler.run_ttl_seconds = 30
    await asyncio.wait_for(
        scheduler._settle_pending_dispatch(pending, time.perf_counter()), 2
    )
    assert 'no_available_replicas' in str(
        scheduler._handle_dispatch_failure.await_args.args[3]
    )


async def test_post_rpc_transport_loss_keeps_pending_for_worker_or_recovery():
    async def send_nowait(**kwargs):
        async def deliver():
            await kwargs['send_callback'][0](
                [], {'address': 'worker:123', 'deployment': 'worker'}
            )
            raise ConnectionError('response lost')

        return asyncio.create_task(deliver())

    scheduler, manager, pending = managed_scheduler(send_nowait)
    await scheduler._settle_pending_dispatch(pending, time.perf_counter())
    supervisor = manager._monitor_job.await_args.kwargs["job_supervisor"]
    await asyncio.gather(*supervisor._active_tasks)
    info = await manager._job_info_client.get_info(pending.work_info.id)
    assert info.status == JobStatus.PENDING
    assert info.runtime_env['dispatch_unknown']
    scheduler._handle_dispatch_failure.assert_not_awaited()


async def test_failed_desired_state_never_starts_an_rpc():
    from marie.serve.networking import GrpcConnectionPool

    pool = object.__new__(GrpcConnectionPool)
    pool._logger = MagicMock()
    connection = SimpleNamespace(
        address='worker:123', deployment_name='worker', send_requests=AsyncMock()
    )
    pool._acquire_request_connection = AsyncMock(
        return_value=SimpleNamespace(connection=connection)
    )
    replicas = MagicMock()

    async def send_nowait(**kwargs):
        async def deliver():
            result = await pool._send_requests(
                [SimpleNamespace(request_id='job')],
                replicas,
                retries=0,
                send_callback=kwargs['send_callback'],
            )
            if isinstance(result, Exception):
                raise result
            return result

        return asyncio.create_task(deliver())

    scheduler, manager, pending = managed_scheduler(send_nowait)
    manager._desired_state_executor.schedule_new_epoch.side_effect = RuntimeError(
        'etcd write failed'
    )
    scheduler.run_ttl_seconds = 30
    await asyncio.wait_for(
        scheduler._settle_pending_dispatch(pending, time.perf_counter()), 2
    )
    connection.send_requests.assert_not_awaited()
    assert 'etcd write failed' in str(
        scheduler._handle_dispatch_failure.await_args.args[3]
    )


async def test_unknown_marker_write_outage_cannot_renew_or_leak_recovered_identity(
    monkeypatch,
):
    from marie.job.common import JobInfo
    from marie.scheduler.models import OwnedRunLease

    scheduler, manager, pending = managed_scheduler(AsyncMock())
    job = pending.work_info
    job.run_owner, job.run_attempt_id = pending.run_owner, pending.run_attempt_id
    client = manager.job_info_client()
    await client.put_info(
        job.id,
        JobInfo(
            entrypoint='worker://run',
            status=JobStatus.PENDING,
            run_owner=job.run_owner,
            run_attempt_id=job.run_attempt_id,
        ),
    )
    monkeypatch.setattr(
        client.storage,
        'internal_kv_put',
        AsyncMock(side_effect=OSError('KV unavailable')),
    )
    await client.mark_dispatch_unknown(job.id, (job.run_owner, job.run_attempt_id))
    owned = [
        OwnedRunLease(
            job.id, job.dag_id, job.run_owner, job.run_attempt_id, "worker://run"
        )
    ]

    async def pages(_owner, _ttl):
        yield owned

    scheduler.repository = SimpleNamespace(run_lease_renewal_pages=pages)
    scheduler.repository.extend_run_lease = AsyncMock()
    scheduler._semaphore_store = MagicMock()
    await scheduler._renew_active_run_leases()
    scheduler.repository.extend_run_lease.assert_not_awaited()
    scheduler._semaphore_store.renew.assert_not_called()
    assert client.unconfirmed_attempts == {job.run_attempt_id}
    owned.clear()
    await scheduler._renew_active_run_leases()
    assert not client.unconfirmed_attempts


async def test_losing_terminal_transition_cannot_release_adopted_capacity():
    scheduler = build_scheduler_for_enqueue(AsyncMock())
    scheduler.attempt_lifecycle_service = SimpleNamespace(
        transition_terminal=AsyncMock(return_value=False)
    )
    scheduler.frontier = SimpleNamespace(release_lease_local=AsyncMock())
    scheduler._semaphore_store = MagicMock()
    scheduler.notify_event = AsyncMock()
    wi = build_work_item()
    await scheduler._handle_dispatch_failure(
        wi,
        "extract",
        wi.id,
        DispatchRejected("rejected"),
        run_owner="owner",
        run_attempt_id="attempt",
    )
    scheduler._semaphore_store.release.assert_not_called()
    scheduler.frontier.release_lease_local.assert_not_awaited()


async def test_gateway_payload_setup_failure_rejects_before_creating_an_rpc():
    from marie.job.gateway_job_distributor import GatewayJobDistributor

    scheduler, manager, pending = managed_scheduler(AsyncMock())
    streamer = SimpleNamespace(process_single_data=AsyncMock())
    manager._job_distributor = GatewayJobDistributor(
        gateway_streamer=streamer, deployment_nodes={}
    )
    await scheduler._settle_pending_dispatch(pending, time.perf_counter())
    streamer.process_single_data.assert_not_awaited()
    assert 'Invalid entrypoint' in str(
        scheduler._handle_dispatch_failure.await_args.args[3]
    )
