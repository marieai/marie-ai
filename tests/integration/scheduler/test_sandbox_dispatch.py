"""Real loopback gRPC, PostgreSQL claims, etcd tickets and an instrumented provider."""

from __future__ import annotations

import asyncio
import os
import threading
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import grpc
import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.agent import AgentExecutor
from marie.job.attempt_dispatch import dispatch
from marie.job.desired_state_executor import DesiredStateExecutor
from marie.job.dispatch_confirmation import (
    DispatchAdmission,
    DispatchCallbacks,
    DispatchConfirmation,
    DispatchRejected,
)
from marie.job.job_supervisor import JobSupervisor
from marie.proto import jina_pb2, jina_pb2_grpc
from marie.serve.discovery.etcd_client import EtcdClient
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
from marie.state.semaphore_store import SemaphoreStore
from marie.state.state_store import DesiredStore, StatusStore
from marie.types_core.request.data import DataRequest
from tests.integration.scheduler.test_sandbox_allocations import (
    DATA,
    claim,
    prepare,
)
from tests.integration.scheduler.test_sandbox_allocations import (
    db as db,
)
from tests.integration.scheduler.test_sandbox_recovery import FixtureProvider

ENDPOINT = '/agent/execute'
EXECUTOR = 'agent_executor'


async def test_stale_copy_loses_after_retarget(db):
    pool, store = db
    c, b = await prepare(db)
    other = uuid4()
    async with pool.acquire() as tx, tx.transaction():
        assert await store.target(tx, c.job_id, c.run_attempt_id, 'owner', 1, other)
        assert not await store.target(tx, c.job_id, c.run_attempt_id, 'owner', 1, None)
    with pytest.raises(PermissionError):
        await claim(db, c, b)
    await claim(
        db, c.model_copy(update={'worker_incarnation': other, 'dispatch_epoch': 2}), b
    )


@pytest.mark.parametrize('outcome', ['busy', 'success', 'refused', 'unscheduled'])
async def test_busy_leaf_keeps_pool_ticket(db, monkeypatch, outcome):
    all_busy = outcome == 'busy'
    port = os.getenv('MARIE_SUSPENSION_HA_ETCD_PORT')
    if not port:
        pytest.skip('requires disposable etcd')
    pool, store = db
    c, b = await prepare(db, target=False)
    # An old job may still carry a redundant organization in its metadata.
    await pool.execute(
        f"""UPDATE {store.schema}.job
            SET data=jsonb_set(data, '{{metadata,organization_id}}', to_jsonb(gen_random_uuid()))
            WHERE id=%s""",
        c.job_id,
    )
    etcd = EtcdClient(
        '127.0.0.1', int(port), namespace='sb' + uuid4().hex, timeout=3, retry_times=2
    )
    tickets = SemaphoreStore(etcd)
    job, attempt = str(c.job_id), str(c.run_attempt_id)
    desired = DesiredStore(etcd)
    statuses = StatusStore(etcd)
    writer = DesiredStateExecutor(desired)
    confirmation = DispatchConfirmation()
    # Keep pytest's event loop policy when constructing the supervisor.
    monkeypatch.setenv('JINA_DISABLE_UVLOOP', '1')
    supervisor = JobSupervisor(
        job_id=job,
        job_info_client=Mock(),
        job_distributor=Mock(),
        event_publisher=Mock(),
        etcd_client=etcd,
        desired_state_executor=writer,
        confirmation_event=confirmation,
    )
    tickets.set_capacity(EXECUTOR, 2)
    assert tickets.reserve(EXECUTOR, job, node='', owner=job, run_attempt_id=attempt)
    events = []

    class Leaf:
        async def endpoint_discovery(self, request, context):
            context.set_trailing_metadata(
                (('marie-attempt-v1', str(self.worker.incarnation)),)
            )
            return jina_pb2.EndpointsProto(endpoints=[ENDPOINT])

        async def process_single_data(self, request, context):
            return await self.worker.handle(self.handler, [request], context)

    async def started(*args, **kwargs):
        # Real worker ordering: SERVING is published before CLAIMED metadata.
        assert not confirmation.is_set()
        assert handler._claim_and_mark_serving()
        assert statuses.read(handler._node, EXECUTOR).status_name == 'SERVING'
        assert tickets.validate_holder(EXECUTOR, job, owner=job, run_attempt_id=attempt)
        events.append('adopt')

    async def done(*args, **kwargs):
        assert tickets.release(EXECUTOR, job, owner=job, run_attempt_id=attempt)
        assert handler._claim_and_mark_ready()
        events.append('release')

    nodes = []
    servers = []
    try:
        for available in (False, not all_busy):
            leaf = Leaf()
            executor = AgentExecutor(
                sandbox=dict(
                    schema_name=store.schema,
                    runtime=b.runtime.model_dump(),
                    image_digest=b.image_digest,
                    timeout_seconds=30,
                    max_input_bytes=1024,
                    max_output_bytes=1024,
                    bindings=[b.target.model_dump()],
                )
            )
            leaf.worker = executor._attempt_worker
            leaf.worker.provider = FixtureProvider(available)
            leaf.handler = SimpleNamespace(
                _executor=executor,
                _job_info_client=SimpleNamespace(
                    storage=SimpleNamespace(
                        connection_pool=AsyncMock(return_value=pool)
                    )
                ),
                _semaphore=tickets,
                _deployment=EXECUTOR,
                deployment_name=EXECUTOR,
                _record_started_job=started,
                _record_successful_job=done,
                _record_failed_job=AsyncMock(),
                _job_output=WorkerRequestHandler._job_output,
                _setup_req_doc_array_cls=Mock(),
                get_docs_from_request=lambda _: DocList[TextDoc]([]),
                _set_result=Mock(),
            )
            server = grpc.aio.server()
            jina_pb2_grpc.add_JinaSingleDataRequestRPCServicer_to_server(leaf, server)
            jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(leaf, server)
            address = '127.0.0.1:' + str(server.add_insecure_port('127.0.0.1:0'))
            nodes.append(dict(address=address, endpoint=ENDPOINT))
            servers.append((server, executor))
            await server.start()
        request = DataRequest()
        request.header.exec_endpoint = ENDPOINT
        request.header.target_executor = EXECUTOR
        payload = {**DATA['metadata'], 'organization_id': str(uuid4())}
        if outcome == 'refused':
            payload['op_params'] = {'task': 'changed in transit', 'workload': 'python'}
        request.parameters = dict(
            job_id=job, run_owner='owner', run_attempt_id=attempt, payload=payload
        )
        busy = nodes[0]['address']
        previous = desired.schedule_new_epoch(busy, EXECUTOR, {'job_id': 'existing'})
        handler = object.__new__(WorkerRequestHandler)
        handler._node = nodes[1]['address']
        handler._deployment = EXECUTOR
        handler._worker_id = f'worker@{handler._node}'
        handler._executor = SimpleNamespace(deployment_status_details=lambda: {})
        handler._desired_store = desired
        handler._status_store = statuses
        handler._status_epoch = None
        handler._status_epoch_lock = threading.Lock()
        handler.logger = Mock()
        if outcome == 'unscheduled':
            desired.set(handler._node, EXECUTOR, {}, phase='STOPPED')
        callbacks = DispatchCallbacks(
            AsyncMock(wraps=supervisor.pre_send_callback),
            None,
            AsyncMock(),
            DispatchAdmission(
                False, partial(store.reserve, pool, c.job_id, c.run_attempt_id, 'owner')
            ),
            prepare_target=supervisor._prepare_claim_target,
        )
        nodes.insert(0, dict(address='127.0.0.1:0', endpoint=ENDPOINT))
        if outcome != 'success':
            reason = 'BUSY_UNCLAIMED' if all_busy else 'refused'
            if outcome == 'unscheduled':
                reason = 'not scheduled'
            with pytest.raises(DispatchRejected, match=reason):
                await dispatch(request, nodes, callbacks)
            assert tickets.validate_holder(
                EXECUTOR, job, owner=job, run_attempt_id=attempt
            )
            assert not events and not callbacks.before_send.called
            assert not confirmation.is_set()
            assert (
                await pool.fetchval(
                    f"SELECT metadata->'sandbox'->>'state' FROM {store.schema}.job_attempt"
                )
                == 'closed'
            )
        else:
            await dispatch(request, nodes, callbacks)
            assert events == ['adopt', 'release']
            assert callbacks.before_send.await_count == 1
            assert confirmation.is_set()
            scheduled = desired.get(handler._node, EXECUTOR)
            status = statuses.read(handler._node, EXECUTOR)
            assert scheduled.params['job_id'] == job
            assert status.epoch == scheduled.epoch == 1
            assert status.status_name == 'NOT_SERVING'
            assert await pool.fetchval(
                f"SELECT binding->>'organization_id' FROM {store.schema}.execution_resource"
            ) == str(c.organization_id)
        assert desired.get(busy, EXECUTOR) == previous
        assert await pool.fetchval(
            f'SELECT count(output) FROM {store.schema}.job'
        ) == int(outcome == 'success')
    finally:
        writer.shutdown()
        for server, executor in servers:
            await server.stop(None)
            await executor.aclose()
        etcd.close()


async def test_cancel_after_adoption_releases_only_matching_ticket(db, monkeypatch):
    from marie.executor.agent.sandbox_recovery import Lifecycle
    from marie.executor.agent.sandbox_worker import AttemptWorker

    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    worker = object.__new__(AttemptWorker)
    worker.lifecycle = run
    worker.permit = asyncio.Lock()
    worker.provider = FixtureProvider()
    worker._claim = AsyncMock(return_value=await run.load(winner))
    handler = SimpleNamespace(_record_started_job=AsyncMock(), _sem_untrack=Mock())
    request = DataRequest()
    request.header.exec_endpoint = ENDPOINT
    request.parameters = dict(
        job_id=str(c.job_id),
        run_owner=c.run_owner,
        run_attempt_id=str(c.run_attempt_id),
    )
    context = SimpleNamespace(
        invocation_metadata=lambda: [('marie-proof', 'test')],
        send_initial_metadata=AsyncMock(side_effect=asyncio.CancelledError()),
    )
    with pytest.raises(asyncio.CancelledError):
        await worker.handle(handler, [request], context)
    handler._sem_untrack.assert_called_once_with(
        str(c.job_id), expected_attempt=(c.run_owner, str(c.run_attempt_id))
    )
    assert not worker.permit.locked()
    assert await pool.fetchval(
        f"SELECT cleanup='confirmed' FROM {store.schema}.execution_resource"
    )


async def test_claim_requires_verified_job_owner_even_with_payload_organization(
    db, monkeypatch
):
    from marie.executor.agent.sandbox_contracts import AttemptDeployment
    from marie.executor.agent.sandbox_worker import AttemptWorker

    pool, store = db
    c, b = await prepare(db, target=False)
    worker = AttemptWorker(
        AttemptDeployment(
            schema_name=store.schema,
            runtime=b.runtime,
            image_digest=b.image_digest,
            timeout_seconds=b.timeout_seconds,
            max_input_bytes=b.max_input_bytes,
            max_output_bytes=b.max_output_bytes,
            bindings=[b.target],
        ),
        'application',
    )
    worker.provider = FixtureProvider()
    assert await store.reserve(
        pool, c.job_id, c.run_attempt_id, 'owner', 0, worker.incarnation, 'token'
    )
    handler = SimpleNamespace(
        _deployment=EXECUTOR,
        _semaphore=SimpleNamespace(validate_holder=Mock(return_value=True)),
        _job_info_client=SimpleNamespace(
            storage=SimpleNamespace(connection_pool=AsyncMock(return_value=pool))
        ),
    )
    await pool.execute(
        f'UPDATE {store.schema}.job SET organization_id=NULL WHERE id=%s', c.job_id
    )
    params = dict(
        job_id=str(c.job_id),
        run_attempt_id=str(c.run_attempt_id),
        run_owner='owner',
        payload={
            **DATA['metadata'],
            'organization_id': str(c.organization_id),
        },
    )
    headers = {
        'marie-worker': str(worker.incarnation),
        'marie-epoch': '1',
        'marie-proof': 'token',
    }
    try:
        with pytest.raises(PermissionError, match='authority'):
            await worker._claim(handler, params, ENDPOINT, headers)
        assert not await pool.fetchval(
            f'SELECT count(*) FROM {store.schema}.execution_resource'
        )
        assert worker.provider.started == 0
    finally:
        await worker.aclose()
