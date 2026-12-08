from types import SimpleNamespace
from unittest.mock import AsyncMock

from marie.job.common import JobInfo, JobStatus
from marie.job.job_storage_client_proxy import JobInfoStorageClientProxy
from marie.storage.kv.in_memory import InMemoryKV


async def test_terminal_status_uses_deduplicating_callback() -> None:
    storage = InMemoryKV()
    storage.kv_store = {}
    event_publisher = SimpleNamespace(publish=AsyncMock())
    terminal_event_callback = AsyncMock(return_value=True)
    client = JobInfoStorageClientProxy(
        event_publisher,
        storage,
        terminal_event_callback=terminal_event_callback,
    )
    await client.put_info(
        'job-1',
        JobInfo(
            status=JobStatus.RUNNING,
            entrypoint='mock_executor_a:///document/extract',
            run_owner='owner-1',
            run_attempt_id='attempt-1',
        ),
    )
    storage.internal_kv_get = AsyncMock(wraps=storage.internal_kv_get)

    await client.put_status('job-1', JobStatus.SUCCEEDED)

    storage.internal_kv_get.assert_awaited_once()
    terminal_event_callback.assert_awaited_once_with(
        'job-1',
        JobStatus.SUCCEEDED,
        'owner-1',
        'attempt-1',
        'job_info_proxy',
    )
    event_publisher.publish.assert_not_awaited()


async def test_superseded_status_write_does_not_replace_new_attempt_or_publish() -> (
    None
):
    storage = InMemoryKV()
    storage.kv_store = {}
    callback = AsyncMock()
    client = JobInfoStorageClientProxy(
        SimpleNamespace(publish=AsyncMock()), storage, callback
    )
    first = JobInfo(
        JobStatus.RUNNING, 'executor://run', run_owner='owner', run_attempt_id='A'
    )
    second = JobInfo(
        JobStatus.PENDING, 'executor://run', run_owner='owner', run_attempt_id='B'
    )
    await client.put_info('job', first)
    original_put = storage.internal_kv_put

    async def replace_between_read_and_write(*args, **kwargs):
        storage.internal_kv_put = original_put
        await client.put_info('job', second)
        return await original_put(*args, **kwargs)

    storage.internal_kv_put = replace_between_read_and_write
    await client.put_status(
        'job',
        JobStatus.SUCCEEDED,
        expected_attempt=('owner', 'A'),
        jobinfo_replace_kwargs={'runtime_env': {'job_output': {'stale': True}}},
    )
    assert await client.get_info('job') == second
    callback.assert_not_awaited()
    await client.put_status(
        'job',
        JobStatus.SUCCEEDED,
        expected_attempt=('owner', 'B'),
        jobinfo_replace_kwargs={'runtime_env': {'job_output': {}}},
    )
    await client.put_status(
        'job', JobStatus.FAILED, force=True, expected_attempt=('owner', 'B')
    )
    assert (await client.get_info('job')).status == JobStatus.SUCCEEDED
    callback.assert_awaited_once_with(
        'job', JobStatus.SUCCEEDED, 'owner', 'B', 'job_info_proxy', has_job_output=True
    )
