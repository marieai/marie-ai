import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from marie.job.common import DuplicateJobSubmissionError, JobInfo, JobStatus
from marie.job.job_manager import JobManager


async def test_monitor_trace_records_poll_sleep_and_terminal_observation(
    monkeypatch,
) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._job_info_client = SimpleNamespace(
        get_info=AsyncMock(
            side_effect=[
                JobInfo(entrypoint='test', status=JobStatus.RUNNING),
                JobInfo(entrypoint='test', status=JobStatus.SUCCEEDED),
            ]
        )
    )
    supervisor = SimpleNamespace(ping=AsyncMock())
    sleep = AsyncMock()
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("marie.job.job_manager.random.uniform", lambda _a, _b: 1.1)
    monkeypatch.setattr("marie.job.job_manager.asyncio.sleep", sleep)
    monkeypatch.setattr(
        "marie.job.job_manager.scheduler_trace",
        lambda event, **fields: events.append((event, fields)),
    )

    await manager._monitor_job_internal("job-1", supervisor)

    assert [event for event, _ in events] == [
        "job_monitor_status_observed",
        "job_monitor_sleep_started",
        "job_monitor_status_observed",
        "job_monitor_terminal_observed",
    ]
    assert events[1][1]["wait_ms"] == 1100.0
    assert events[-1][1]["status"] == "SUCCEEDED"
    supervisor.ping.assert_awaited_once()
    sleep.assert_awaited_once_with(1.1)


async def test_terminal_notification_publishes_and_wakes_monitor(monkeypatch) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager._active_run_attempts = {"job-1": "attempt-1"}
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "marie.job.job_manager.scheduler_trace",
        lambda event, **fields: events.append((event, fields)),
    )

    await manager.handle_job_status_notification(
        {
            "job_id": "job-1",
            "status": "SUCCEEDED",
            "run_owner": "owner-1",
            "run_attempt_id": "attempt-1",
        }
    )

    assert manager._terminal_notifications == {"job-1": JobStatus.SUCCEEDED}
    assert manager._terminal_wake_events["job-1"].is_set()
    assert (
        manager.get_committed_terminal_status("job-1", "attempt-1")
        == JobStatus.SUCCEEDED
    )
    assert manager.get_committed_terminal_status("job-1", "attempt-2") is None
    manager.event_publisher.publish.assert_awaited_once()
    assert [event for event, _ in events] == [
        "job_terminal_notification_received",
        "job_terminal_event_published",
    ]

    published = await manager._publish_terminal_event(
        "job-1",
        JobStatus.SUCCEEDED,
        "owner-1",
        "attempt-1",
        "supervisor_finalize",
    )

    assert published is False
    manager.event_publisher.publish.assert_awaited_once()
    assert events[-1][0] == "job_terminal_event_publish_skipped"


async def test_successful_attempt_publishes_only_explicit_job_output() -> None:
    manager = object.__new__(JobManager)
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    info = JobInfo(
        entrypoint='example://propose',
        status=JobStatus.SUCCEEDED,
        run_owner='owner',
        run_attempt_id='attempt',
        runtime_env={
            'output': 'private worker content',
            'job_output': {'document_revision': 7},
        },
    )
    manager._job_info_client = SimpleNamespace(get_info=AsyncMock(return_value=info))
    with pytest.raises(ValueError, match='superseded'):
        await manager._publish_terminal_event(
            'id',
            JobStatus.SUCCEEDED,
            'owner',
            'old',
            'postgres_notify',
            has_job_output=True,
        )
    assert not manager._published_terminal_events
    assert await manager._publish_terminal_event(
        'id',
        JobStatus.SUCCEEDED,
        'owner',
        'attempt',
        'postgres_notify',
        has_job_output=True,
    )
    payload = manager.event_publisher.publish.await_args.args[1]
    assert payload['jobinfo_replace_kwargs'] == {
        'runtime_env': {'job_output': {'document_revision': 7}}
    }


@pytest.mark.parametrize("source", ["job_info_proxy", "postgres_notify"])
async def test_terminal_failure_event_preserves_structured_error(
    monkeypatch, source
) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    manager._job_info_client = SimpleNamespace(
        get_info=AsyncMock(
            return_value=JobInfo(
                entrypoint="test",
                status=JobStatus.FAILED,
                runtime_env={
                    "attributes": {"source": "annotator"},
                    "error": {
                        "type": "RepetitionError",
                        "message": "LLM output is repetitive",
                    },
                },
            )
        )
    )
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    monkeypatch.setattr("marie.job.job_manager.scheduler_trace", lambda *_a, **_k: None)

    published = await manager._publish_terminal_event(
        "job-1",
        JobStatus.FAILED,
        "owner-1",
        "attempt-1",
        source,
    )

    assert published is True
    payload = manager.event_publisher.publish.await_args.args[1]
    assert payload["jobinfo_replace_kwargs"] == {
        "runtime_env": {
            "error": {
                "type": "RepetitionError",
                "message": "LLM output is repetitive",
            }
        }
    }
    assert "attributes" not in payload["jobinfo_replace_kwargs"]["runtime_env"]


async def test_terminal_notification_rejects_stale_run_attempt(monkeypatch) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager._active_run_attempts = {"job-1": "attempt-2"}
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "marie.job.job_manager.scheduler_trace",
        lambda event, **fields: events.append((event, fields)),
    )

    await manager.handle_job_status_notification(
        {
            "job_id": "job-1",
            "status": "SUCCEEDED",
            "run_attempt_id": "attempt-1",
        }
    )

    assert manager._terminal_notifications == {}
    assert manager._terminal_wake_events == {}
    assert manager._committed_terminal_events == {}
    manager.event_publisher.publish.assert_not_awaited()
    assert events == [
        (
            "job_terminal_event_publish_skipped",
            {
                "job_id": "job-1",
                "status": "SUCCEEDED",
                "run_attempt_id": "attempt-1",
                "source": "postgres_notify",
                "reason": "stale_run_attempt",
                "expected_run_attempt_id": "attempt-2",
            },
        )
    ]


async def test_monitor_consumes_terminal_notification_without_database_read(
    monkeypatch,
) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._terminal_notifications = {"job-1": JobStatus.SUCCEEDED}
    manager._terminal_wake_events = {"job-1": asyncio.Event()}
    manager._job_info_client = SimpleNamespace(get_info=AsyncMock())
    supervisor = SimpleNamespace(ping=AsyncMock())
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "marie.job.job_manager.scheduler_trace",
        lambda event, **fields: events.append((event, fields)),
    )

    await manager._monitor_job_internal("job-1", supervisor)

    manager._job_info_client.get_info.assert_not_awaited()
    supervisor.ping.assert_not_awaited()
    assert events[-1] == (
        "job_monitor_terminal_observed",
        {
            "job_id": "job-1",
            "status": "SUCCEEDED",
            "source": "postgres_notify",
        },
    )


async def test_monitor_reuses_polled_pending_job_info(monkeypatch) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._job_info_client = SimpleNamespace(
        get_info=AsyncMock(
            return_value=JobInfo(
                entrypoint='test',
                status=JobStatus.PENDING,
                start_time=int(time.time() * 1000),
            )
        )
    )
    supervisor = SimpleNamespace(ping=AsyncMock())

    async def finish_during_sleep(_delay: float) -> None:
        manager._terminal_notifications['job-1'] = JobStatus.SUCCEEDED

    monkeypatch.setattr('marie.job.job_manager.asyncio.sleep', finish_during_sleep)

    await manager._monitor_job_internal('job-1', supervisor)

    manager._job_info_client.get_info.assert_awaited_once_with('job-1')
    supervisor.ping.assert_awaited_once()


async def test_monitor_uses_fresh_job_info_before_polling(monkeypatch) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._job_info_client = SimpleNamespace(get_info=AsyncMock())
    supervisor = SimpleNamespace(ping=AsyncMock())
    events: list[tuple[str, dict]] = []

    async def finish_during_sleep(_delay: float) -> None:
        manager._terminal_notifications['job-1'] = JobStatus.SUCCEEDED

    monkeypatch.setattr('marie.job.job_manager.asyncio.sleep', finish_during_sleep)
    monkeypatch.setattr(
        'marie.job.job_manager.scheduler_trace',
        lambda event, **fields: events.append((event, fields)),
    )

    initial_job_info = JobInfo(
        entrypoint='test',
        status=JobStatus.PENDING,
        start_time=int(time.time() * 1000),
    )
    await manager._monitor_job_internal(
        'job-1',
        supervisor,
        initial_job_info=initial_job_info,
    )

    manager._job_info_client.get_info.assert_not_awaited()
    supervisor.ping.assert_awaited_once()
    assert events[0] == (
        'job_monitor_status_observed',
        {
            'job_id': 'job-1',
            'status': 'PENDING',
            'terminal': False,
            'source': 'fresh_submission',
        },
    )


async def test_submit_passes_committed_job_info_to_fresh_tasks(monkeypatch) -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager.event_logger = None
    manager.event_publisher = Mock()
    manager._job_distributor = Mock()
    manager._etcd_client = Mock()
    manager._desired_state_executor = Mock()
    manager._job_info_client = SimpleNamespace(put_info=AsyncMock(return_value=True))
    manager._get_scheduling_strategy = AsyncMock()
    manager._monitor_job = AsyncMock()
    manager._active_tasks = set()
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager._terminal_notifications = {}
    manager._active_run_attempts = {}
    manager._recover_running_jobs_event = asyncio.Event()
    manager._recover_running_jobs_event.set()

    supervisor = SimpleNamespace(run=AsyncMock())
    supervisor_factory = Mock(return_value=supervisor)
    monkeypatch.setattr(
        'marie.job.job_manager.JobSupervisor',
        supervisor_factory,
    )

    await manager.submit_job(
        entrypoint='mock_executor_a:///document/extract',
        submission_id='job-1',
    )
    await asyncio.sleep(0)

    stored_job_info = manager._job_info_client.put_info.await_args.args[1]
    supervisor.run.assert_awaited_once_with(
        _start_signal_actor=None,
        initial_job_info=stored_job_info,
    )
    manager._monitor_job.assert_awaited_once_with(
        'job-1',
        job_supervisor=supervisor,
        initial_job_info=stored_job_info,
    )


async def test_duplicate_submit_preserves_existing_terminal_tracking() -> None:
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._job_info_client = SimpleNamespace(put_info=AsyncMock(return_value=False))
    manager._published_terminal_events = {'job-1': (JobStatus.SUCCEEDED, 'attempt-1')}
    manager._committed_terminal_events = {'job-1': (JobStatus.SUCCEEDED, 'attempt-1')}
    manager._terminal_notifications = {'job-1': JobStatus.SUCCEEDED}
    manager._active_run_attempts = {'job-1': 'attempt-1'}
    manager._recover_running_jobs_event = asyncio.Event()
    manager._recover_running_jobs_event.set()

    with pytest.raises(DuplicateJobSubmissionError):
        await manager.submit_job(
            entrypoint='mock_executor_a:///document/extract',
            submission_id='job-1',
            run_attempt_id='attempt-2',
        )

    assert manager._published_terminal_events == {
        'job-1': (JobStatus.SUCCEEDED, 'attempt-1')
    }
    assert manager._committed_terminal_events == {
        'job-1': (JobStatus.SUCCEEDED, 'attempt-1')
    }
    assert manager._terminal_notifications == {'job-1': JobStatus.SUCCEEDED}
    assert manager._active_run_attempts == {'job-1': 'attempt-1'}
