"""Exercise a real application claim, jail, publication, and disposal over loopback."""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import grpc
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deploy.firecracker.jailer import JailedRunner
from deploy.firecracker.profile import load_profile
from deploy.firecracker.service import sandbox_authority
from marie.executor.agent import AgentExecutor, sandbox_contracts
from marie.job.attempt_dispatch import dispatch
from marie.job.dispatch_confirmation import DispatchAdmission, DispatchCallbacks
from marie.proto import jina_pb2_grpc
from marie.serve.discovery.etcd_client import EtcdClient
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
from marie.state.semaphore_store import SemaphoreStore
from marie.state.slot_capacity_manager import SlotCapacityManager
from marie.types_core.request.data import DataRequest
from tests.integration.agent.firecracker.nested_jailer import open_jailed_worker
from tests.integration.scheduler.test_sandbox_allocations import DATA, TASK, prepare

ENDPOINT = '/agent/execute'
EXECUTOR = 'agent_executor'


class Leaf:
    def __init__(
        self,
        executor: AgentExecutor,
        tickets: SemaphoreStore,
        started: AsyncMock,
        done: AsyncMock,
    ) -> None:
        self.worker = executor._attempt_worker
        handler = object.__new__(WorkerRequestHandler)
        handler._executor = executor
        handler._semaphore = tickets
        handler._deployment = handler.deployment_name = EXECUTOR
        handler.args = SimpleNamespace(
            name=EXECUTOR,
            output_array_type=None,
            quiet_error=True,
            exit_on_exceptions=[],
        )
        handler._record_started_job = started
        handler._record_successful_job = done
        handler._record_failed_job = AsyncMock()
        handler.logger = executor.logger
        handler._metric_attributes = {}
        handler._receiving_request_seconds = None
        handler._failed_requests_counter = None
        handler._successful_requests_counter = None
        handler.tracer = None
        self.handler = handler

    async def endpoint_discovery(self, request, context):
        return await self.handler.endpoint_discovery(request, context)

    async def process_single_data(self, request, context):
        return await self.handler.process_single_data(request, context)


@pytest.mark.parametrize('count', [4, 8])
async def test_claimed_application_in_nested_jail(
    count: int, db, local_node, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = os.getenv('MARIE_TEST_WORKER_KERNEL')
    image = os.getenv('MARIE_SANDBOX_TEST_KVM')
    etcd_port = os.getenv('MARIE_SUSPENSION_HA_ETCD_PORT')
    if not kernel or not image or not etcd_port:
        pytest.skip(
            'requires disposable etcd, nested KVM worker kernel, and sandbox release'
        )
    assets = Path(image)
    raw = (assets / 'profile.json').read_bytes()
    key = Ed25519PrivateKey.generate()
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / 'profile.json').write_bytes(raw)
    (tmp_path / 'profile.sig').write_bytes(base64.b64encode(key.sign(raw)))
    signed = tmp_path / 'signed'
    signed.mkdir()
    for name in ('firecracker', 'kernel', 'jailer', 'rootfs', 'SHA256SUMS'):
        (signed / name).symlink_to(assets / name)
    for name in ('profile.json', 'profile.sig'):
        (signed / name).symlink_to(tmp_path / name)
    manifest = load_profile(
        signed, digest, base64.b64encode(key.public_key().public_bytes_raw()).decode()
    )
    disk = tmp_path / 'worker.ext4'
    subprocess.run(
        [Path(__file__).with_name('build-test-worker.sh'), signed, disk], check=True
    )
    provider, service, boots, _ = local_node
    pool, store = db
    service.runner = JailedRunner(
        signed, tmp_path, 'fixture-' + uuid4().hex, 2000, 2000
    )
    service.node = 'host'
    service.verify = sandbox_authority(pool, store.schema)
    service.manifest = manifest
    service.profile = digest

    @contextmanager
    def nested(
        command: list, root: Path, timeout: float, **kwargs: object
    ) -> Iterator[socket.socket]:
        jail = root.parent.name
        boots.append(jail)
        with open_jailed_worker(
            Path(kernel),
            disk,
            assets / 'rootfs',
            jail,
            timeout,
            tmp_path,
            sandbox_boot=(root / 'input').read_bytes(),
        ) as stream:
            yield stream

    monkeypatch.setattr('deploy.firecracker.jailer.running_vm', nested)
    monkeypatch.setitem(TASK, 'task', 'print(6 * 7, end="")')
    monkeypatch.setitem(TASK, 'store_response', True)
    monkeypatch.setenv('MARIE_FIRECRACKER_NODE', 'host')
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', assets / 'releases')
    c, _ = await prepare(db, target=False)
    sandbox = dict(
        release=manifest['profile'],
        workloads=['python'],
        schema_name=store.schema,
    )
    await pool.execute(f'UPDATE {store.schema}.job SET sandbox=NULL')
    etcd = EtcdClient(
        '127.0.0.1',
        int(etcd_port),
        namespace='sb' + uuid4().hex,
        timeout=3,
        retry_times=2,
    )
    tickets = SemaphoreStore(etcd)
    job, attempt = str(c.job_id), str(c.run_attempt_id)

    async def adopt(*args, **kwargs) -> None:
        assert tickets.validate_holder(EXECUTOR, job, owner=job, run_attempt_id=attempt)

    async def release(*args, **kwargs) -> None:
        assert tickets.release(EXECUTOR, job, owner=job, run_attempt_id=attempt)

    started, done = AsyncMock(side_effect=adopt), AsyncMock(side_effect=release)
    nodes, servers = [], []
    try:
        for index in range(count):
            executor = AgentExecutor(sandbox=sandbox)
            leaf = Leaf(executor, tickets, started, done)
            leaf.handler._job_info_client = SimpleNamespace(
                storage=SimpleNamespace(connection_pool=AsyncMock(return_value=pool))
            )
            leaf.worker.provider = provider
            if index < count - 1:
                await leaf.worker.permit.acquire()
            server = grpc.aio.server()
            jina_pb2_grpc.add_JinaSingleDataRequestRPCServicer_to_server(leaf, server)
            jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(leaf, server)
            address = '127.0.0.1:' + str(server.add_insecure_port('127.0.0.1:0'))
            nodes.append(dict(address=address, endpoint=ENDPOINT))
            servers.append((server, executor))
            await server.start()
        SlotCapacityManager(tickets, logger=Mock()).refresh_from_nodes(
            {EXECUTOR: nodes}
        )
        assert tickets.get_capacity(EXECUTOR) == count
        assert tickets.reserve(
            EXECUTOR, job, node='', owner=job, run_attempt_id=attempt
        )
        holders = [(str(uuid4()), str(uuid4())) for _ in range(count - 1)]
        for other, run in holders:
            assert tickets.reserve(
                EXECUTOR, other, node='', owner=other, run_attempt_id=run
            )
        waiting = str(uuid4())
        assert not tickets.reserve(
            EXECUTOR, waiting, node='', owner=waiting, run_attempt_id=waiting
        )
        request = DataRequest()
        request.header.exec_endpoint = ENDPOINT
        request.header.target_executor = EXECUTOR
        request.parameters = dict(
            job_id=job,
            run_owner='owner',
            run_attempt_id=attempt,
            payload=DATA['metadata'],
        )
        callbacks = DispatchCallbacks(
            AsyncMock(),
            None,
            AsyncMock(),
            DispatchAdmission(
                False, partial(store.reserve, pool, c.job_id, c.run_attempt_id, 'owner')
            ),
        )
        response = await dispatch(request, nodes, callbacks)
        assert response.header.status.code == 0, response.header.status.description
        assert EXECUTOR in response.parameters['__results__']
        assert (
            started.await_count
            == done.await_count
            == callbacks.before_send.await_count
            == 1
        )
        assert boots == [hashlib.sha256(c.run_attempt_id.bytes).hexdigest()]
        assert (
            await pool.fetchval(f"SELECT output->>'text' FROM {store.schema}.job")
            == '42'
        )
        assert (
            await pool.fetchval(
                f'SELECT cleanup FROM {store.schema}.execution_resource'
            )
            == 'confirmed'
        )
        assert (
            await provider.available() and not provider.sessions and not service.active
        )
        assert tickets.reserve(
            EXECUTOR, waiting, node='', owner=waiting, run_attempt_id=waiting
        )
        for other, run in [*holders, (waiting, waiting)]:
            assert tickets.release(EXECUTOR, other, owner=other, run_attempt_id=run)
    finally:
        for server, executor in servers:
            await server.stop(None)
            await executor.aclose()
        etcd.close()
