import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from marie.job.common import JobInfo, JobInfoStorageClient, JobStatus
from marie.job.job_manager import JobManager
from marie.job.job_supervisor import JobSupervisor
from marie.logging_core.logger import MarieLogger
from marie.proto import jina_pb2
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
from marie.storage.kv.in_memory import InMemoryKV
from marie.storage.kv.psql import _terminal_job_notification
from marie.types_core.request.data import DataRequest

MARKER = {'id': '2a8f6bfc-9723-4429-85d1-75686340ec46'}


def client_with_storage():
    storage = InMemoryKV()
    storage.kv_store = {}
    return JobInfoStorageClient(storage)


def worker(client):
    handler = object.__new__(WorkerRequestHandler)
    handler.logger = MarieLogger('test-suspended-output')
    handler._deployment = 'worker-one'
    handler._job_info_client = client
    handler._sem_untrack = Mock(return_value=True)
    handler._request_attributes = lambda _requests: {'source': 'test'}
    handler._schedule_deployment_ready_after_terminal = Mock()
    handler.is_dry_run = lambda _requests: False
    return handler


async def running(client, attempt='attempt'):
    await client.put_info(
        'job',
        JobInfo(
            status=JobStatus.RUNNING,
            entrypoint='agent://run',
            run_owner='owner',
            run_attempt_id=attempt,
        ),
    )


async def test_worker_suspension_closes_attempt_without_success_or_private_output():
    client = client_with_storage()
    await running(client)
    handler = worker(client)
    await handler._record_successful_job(
        'job',
        [],
        {},
        expected_attempt=('owner', 'attempt'),
        return_data={'job_suspension': MARKER, 'private_state': 'must not persist'},
    )
    info = await client.get_info('job')
    assert info.status.value == 'SUSPENDED'
    assert not info.status.is_terminal()
    assert info.status.is_attempt_terminal()
    assert info.end_time is not None
    assert info.runtime_env == {
        'attributes': {'source': 'test'},
        'job_suspension': MARKER,
    }
    handler._sem_untrack.assert_called_once_with(
        'job',
        release=True,
        expected_attempt=('owner', 'attempt'),
    )
    for status in (JobStatus.RUNNING, JobStatus.SUCCEEDED, JobStatus.FAILED):
        assert (
            await client.put_status(
                'job',
                status,
                force=True,
                expected_attempt=('owner', 'attempt'),
            )
            is None
        )
    assert (await client.get_info('job')).status.value == 'SUSPENDED'


@pytest.mark.parametrize(
    'result',
    [
        {'job_suspension': None},
        {'job_suspension': {'id': 'not-a-uuid', 'generation': 1}},
        {'job_suspension': {**MARKER, 'generation': 0}},
        {'job_suspension': {**MARKER, 'generation': True}},
        {'job_suspension': {**MARKER, 'checkpoint': 'private'}},
        {'job_suspension': MARKER, 'job_output': {}},
    ],
)
async def test_invalid_worker_suspension_cannot_become_success(result):
    client = client_with_storage()
    await running(client)
    handler = worker(client)
    await handler._record_successful_job(
        'job',
        [],
        {},
        expected_attempt=('owner', 'attempt'),
        return_data=result,
    )
    assert (await client.get_info('job')).status == JobStatus.FAILED


def test_suspended_status_notification_contains_only_identity():
    value = json.dumps(
        {
            'status': 'SUSPENDED',
            'run_owner': 'owner',
            'run_attempt_id': 'attempt',
            'runtime_env_json': json.dumps(
                {'job_suspension': MARKER, 'private': 'hidden'}
            ),
        }
    )
    from marie.constants import JOB_INFO_KEY_PREFIX, KV_NAMESPACE_JOB

    assert _terminal_job_notification(
        KV_NAMESPACE_JOB.decode(),
        JOB_INFO_KEY_PREFIX + 'job',
        value,
    ) == {
        'job_id': 'job',
        'status': 'SUSPENDED',
        'run_owner': 'owner',
        'run_attempt_id': 'attempt',
    }


@pytest.mark.parametrize('protobuf_transport', [False, True])
async def test_supervisor_rpc_suspension_fallback_never_records_success(
    protobuf_transport,
):
    client = client_with_storage()
    await running(client)
    response = SimpleNamespace(
        status=SimpleNamespace(code=jina_pb2.StatusProto.SUCCESS),
        parameters={'__results__': {'agent': {'job_suspension': MARKER}}},
    )
    if protobuf_transport:
        wire_response = DataRequest()
        wire_response.parameters = response.parameters
        response = wire_response
    future = asyncio.get_running_loop().create_future()
    future.set_result(response)
    supervisor = JobSupervisor(
        job_id='job',
        job_info_client=client,
        job_distributor=SimpleNamespace(send_nowait=AsyncMock(return_value=future)),
        event_publisher=SimpleNamespace(publish=AsyncMock()),
        etcd_client=Mock(),
        desired_state_executor=SimpleNamespace(schedule_new_epoch=AsyncMock()),
        confirmation_event=asyncio.Event(),
    )
    await supervisor._submit_job_in_background(await client.get_info('job'))
    await asyncio.gather(*supervisor._active_tasks)
    info = await client.get_info('job')
    assert info.status.value == 'SUSPENDED'
    assert info.runtime_env == {'job_suspension': MARKER}


@pytest.mark.parametrize(
    'other_result',
    [
        {'job_output': {}},
        {'job_suspension': {'id': 'cc646493-8cc8-43a8-81ba-be9e6563a35c'}},
    ],
)
async def test_supervisor_rejects_conflicting_executor_outcomes(other_result):
    client = client_with_storage()
    await running(client)
    response = SimpleNamespace(
        status=SimpleNamespace(code=jina_pb2.StatusProto.SUCCESS),
        parameters={
            '__results__': {
                'agent': {'job_suspension': MARKER},
                'other': other_result,
            }
        },
    )
    future = asyncio.get_running_loop().create_future()
    future.set_result(response)
    supervisor = JobSupervisor(
        job_id='job',
        job_info_client=client,
        job_distributor=SimpleNamespace(send_nowait=AsyncMock(return_value=future)),
        event_publisher=SimpleNamespace(publish=AsyncMock()),
        etcd_client=Mock(),
        desired_state_executor=SimpleNamespace(schedule_new_epoch=AsyncMock()),
        confirmation_event=asyncio.Event(),
    )
    await supervisor._submit_job_in_background(await client.get_info('job'))
    await asyncio.gather(*supervisor._active_tasks)
    assert (await client.get_info('job')).status == JobStatus.FAILED


async def test_suspension_publication_keeps_exact_attempt_marker_only():
    manager = object.__new__(JobManager)
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    manager._job_info_client = client_with_storage()
    client = manager._job_info_client
    await running(client)
    handler = worker(client)
    await handler._record_successful_job(
        'job',
        [],
        {},
        expected_attempt=('owner', 'attempt'),
        return_data={'job_suspension': MARKER},
    )
    info = await client.get_info('job')
    with pytest.raises(ValueError, match='superseded'):
        await manager._publish_terminal_event(
            'job',
            info.status,
            'owner',
            'old',
            'postgres_notify',
        )
    assert await manager._publish_terminal_event(
        'job',
        info.status,
        'owner',
        'attempt',
        'postgres_notify',
    )
    payload = manager.event_publisher.publish.await_args.args[1]
    assert payload['jobinfo_replace_kwargs'] == {
        'runtime_env': {'job_suspension': MARKER}
    }


async def test_supervisor_republishes_committed_suspension_without_callback():
    client = client_with_storage()
    await running(client)
    await worker(client)._record_successful_job(
        'job',
        [],
        {},
        expected_attempt=('owner', 'attempt'),
        return_data={'job_suspension': MARKER},
    )
    future = asyncio.get_running_loop().create_future()
    future.set_result(
        SimpleNamespace(status=SimpleNamespace(code=jina_pb2.StatusProto.SUCCESS))
    )
    publisher = SimpleNamespace(publish=AsyncMock())
    supervisor = JobSupervisor(
        job_id='job',
        job_info_client=client,
        job_distributor=SimpleNamespace(send_nowait=AsyncMock(return_value=future)),
        event_publisher=publisher,
        etcd_client=Mock(),
        desired_state_executor=SimpleNamespace(schedule_new_epoch=AsyncMock()),
        confirmation_event=asyncio.Event(),
    )
    await supervisor._submit_job_in_background(await client.get_info('job'))
    await asyncio.gather(*supervisor._active_tasks)
    assert publisher.publish.await_args.args[1]['jobinfo_replace_kwargs'] == {
        'runtime_env': {'job_suspension': MARKER},
    }


@pytest.mark.parametrize(
    'runtime_env',
    [
        {},
        {'job_suspension': None},
        {'job_suspension': MARKER, 'job_output': {}},
        {'job_suspension': {**MARKER, 'generation': 0}},
    ],
)
async def test_status_store_rejects_invalid_suspension_before_commit(runtime_env):
    client = client_with_storage()
    await running(client)
    with pytest.raises(ValueError, match='job_suspension'):
        await client.put_status(
            'job',
            JobStatus.SUSPENDED,
            expected_attempt=('owner', 'attempt'),
            jobinfo_replace_kwargs={'runtime_env': runtime_env},
        )
    assert (await client.get_info('job')).status == JobStatus.RUNNING


async def test_superseded_suspension_notification_cannot_stop_replacement_monitor():
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._active_run_attempts = {}
    manager._published_terminal_events = {}
    manager._committed_terminal_events = {}
    manager.event_publisher = SimpleNamespace(publish=AsyncMock())
    manager._job_info_client = client_with_storage()
    await running(manager._job_info_client, attempt='replacement')
    with pytest.raises(ValueError, match='superseded'):
        await manager.handle_job_status_notification(
            {
                'job_id': 'job',
                'status': 'SUSPENDED',
                'run_owner': 'owner',
                'run_attempt_id': 'attempt',
            }
        )
    assert manager._terminal_notifications == {}
    assert manager._terminal_wake_events == {}


async def test_suspended_attempt_monitor_finishes_without_pinging_executor():
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    manager._job_info_client = client_with_storage()
    await running(manager._job_info_client)
    await worker(manager._job_info_client)._record_successful_job(
        'job',
        [],
        {},
        expected_attempt=('owner', 'attempt'),
        return_data={'job_suspension': MARKER},
    )
    supervisor = SimpleNamespace(ping=AsyncMock())
    await asyncio.wait_for(manager._monitor_job_internal('job', supervisor), timeout=1)
    supervisor.ping.assert_not_awaited()


async def test_proxy_delivers_suspension_once_and_fences_late_success():
    from marie.job.job_storage_client_proxy import JobInfoStorageClientProxy

    storage = InMemoryKV()
    storage.kv_store = {}
    callback = AsyncMock(return_value=True)
    publisher = SimpleNamespace(publish=AsyncMock())
    client = JobInfoStorageClientProxy(publisher, storage, callback)
    await running(client)
    await client.put_status(
        'job',
        JobStatus.SUSPENDED,
        expected_attempt=('owner', 'attempt'),
        jobinfo_replace_kwargs={'runtime_env': {'job_suspension': MARKER}},
    )
    await client.put_status(
        'job', JobStatus.SUCCEEDED, expected_attempt=('owner', 'attempt')
    )
    assert (await client.get_info('job')).status == JobStatus.SUSPENDED
    callback.assert_awaited_once_with(
        'job',
        JobStatus.SUSPENDED,
        'owner',
        'attempt',
        'job_info_proxy',
    )
    publisher.publish.assert_not_awaited()


async def test_replacement_attempt_gets_monitor_while_old_monitor_is_finishing():
    manager = object.__new__(JobManager)
    manager.logger = Mock()
    manager.monitored_jobs = set()
    manager._terminal_notifications = {}
    manager._terminal_wake_events = {}
    waits = {'old': asyncio.Event(), 'new': asyncio.Event()}
    entered = []

    async def monitor(_job_id, _supervisor, *, initial_job_info):
        entered.append(initial_job_info.run_attempt_id)
        await waits[initial_job_info.run_attempt_id].wait()

    manager._monitor_job_internal = monitor
    tasks = []
    try:
        for attempt in ('old', 'new'):
            tasks.append(
                asyncio.create_task(
                    manager._monitor_job(
                        'job',
                        initial_job_info=JobInfo(
                            JobStatus.RUNNING,
                            'agent://run',
                            run_owner='owner',
                            run_attempt_id=attempt,
                        ),
                    )
                )
            )
            await asyncio.sleep(0)
        assert entered == ['old', 'new']
        current_wake = manager._terminal_wake_events['job']
        manager._terminal_notifications['job'] = JobStatus.SUSPENDED
        waits['old'].set()
        await tasks[0]
        assert manager._terminal_wake_events['job'] is current_wake
        assert manager._terminal_notifications['job'] == JobStatus.SUSPENDED
    finally:
        for wait in waits.values():
            wait.set()
        await asyncio.gather(*tasks)
