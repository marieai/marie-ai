"""Exercise a real application claim, jail, publication, and disposal over loopback."""

from __future__ import annotations

import base64
import hashlib
import json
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
from deploy.firecracker.runner import FirecrackerRunner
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
    if not kernel:
        pytest.skip('requires a nested KVM worker kernel')
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=count,
        kernel=Path(kernel),
        workload='python',
        task='print(6 * 7, end="")',
        expected_text='42',
    )


async def test_claimed_structured_application(
    db, local_node, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = json.dumps({'value': 'é' * 50_000}, ensure_ascii=False)
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=2,
        workload={'workload': 'python', 'output_format': 'json'},
        task="import json; print(json.dumps({'value': 'é' * 50000}, ensure_ascii=False), end='')",
        expected_text=expected,
    )


def configure_claimed_node(
    db,
    local_node,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kernel: Path | None = None,
) -> str:
    """Install the measured guest in the isolated supervisor for scheduler claims."""
    image = os.getenv('MARIE_SANDBOX_TEST_KVM')
    if not image:
        pytest.skip('requires a KVM sandbox release')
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
    if kernel is not None:
        subprocess.run(
            [Path(__file__).with_name('build-test-worker.sh'), signed, disk], check=True
        )
    else:
        vm_dir = tmp_path / 'vms'
        vm_dir.mkdir()
        direct = FirecrackerRunner(
            signed / 'firecracker', signed / 'kernel', signed / 'rootfs', vm_dir
        )
    _, service, boots, _ = local_node
    pool, store = db
    service.runner = JailedRunner(
        signed, tmp_path, 'fixture-' + uuid4().hex, 2000, 2000
    )
    service.node = 'host'
    service.verify = sandbox_authority(pool, store.schema)
    service.manifest = manifest
    service.profile = digest

    @contextmanager
    def launch(
        command: list, root: Path, timeout: float, **kwargs: object
    ) -> Iterator[socket.socket]:
        jail = root.parent.name
        boots.append(jail)
        if kernel is None:
            with direct.open(timeout, input_image=root / 'input') as stream:
                yield stream
            return
        with open_jailed_worker(
            kernel,
            disk,
            assets / 'rootfs',
            jail,
            timeout,
            tmp_path,
            sandbox_boot=(root / 'input').read_bytes(),
        ) as stream:
            yield stream

    monkeypatch.setattr('deploy.firecracker.jailer.running_vm', launch)
    monkeypatch.setenv('MARIE_FIRECRACKER_NODE', 'host')
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', assets / 'releases')
    return manifest['profile']


async def run_claimed_application(
    db,
    local_node,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    count: int,
    workload: str | dict[str, str],
    task: str,
    expected_text: str,
    kernel: Path | None = None,
    package_job: dict | None = None,
    expect_failure: bool = False,
) -> None:
    """Dispatch to competing workers and verify the stored result and guest disposal."""
    etcd_port = os.getenv('MARIE_SUSPENSION_HA_ETCD_PORT')
    if not etcd_port:
        pytest.skip('requires disposable etcd')
    release_name = configure_claimed_node(db, local_node, tmp_path, monkeypatch, kernel)
    provider, service, boots, _ = local_node
    previous_boots = len(boots)
    pool, store = db
    name = workload if isinstance(workload, str) else workload['workload']
    data = (
        package_job['data']
        if package_job
        else {
            'metadata': {
                **DATA['metadata'],
                'op_params': {
                    **TASK,
                    'workload': name,
                    'task': task,
                    'store_response': True,
                },
            }
        }
    )
    c, _ = await prepare(
        db,
        target=False,
        data=data,
        organization_id=package_job['organization_id'] if package_job else None,
    )
    session_turn = data['metadata'].get('ref_type') == 'agent_turn'
    if session_turn:
        assert await pool.fetchval(
            "UPDATE marie_runtime.agent_thread SET pending_job_id=%s WHERE pending_turn_id=%s AND pending_job_id IS NULL RETURNING true",
            c.job_id,
            data['metadata']['ref_id'],
        )
    sandbox = dict(
        release=release_name,
        workloads=[workload],
        schema_name=store.schema,
    )
    await pool.execute(
        f'UPDATE {store.schema}.job SET sandbox=NULL WHERE id=%s', c.job_id
    )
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
    failed = AsyncMock(side_effect=release)
    nodes, servers = [], []
    try:
        for index in range(count):
            executor = AgentExecutor(sandbox=sandbox)
            leaf = Leaf(executor, tickets, started, done)
            leaf.handler._record_failed_job = failed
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
            payload=data['metadata'],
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
        assert (response.header.status.code != 0) == expect_failure, (
            response.header.status.description
        )
        if not session_turn and not expect_failure:
            assert EXECUTOR in response.parameters['__results__']
        assert started.await_count == callbacks.before_send.await_count == 1
        assert done.await_count == int(not expect_failure)
        assert failed.await_count == int(expect_failure)
        assert boots[previous_boots:] == [
            hashlib.sha256(c.run_attempt_id.bytes).hexdigest()
        ]
        if package_job is not None:
            assert (
                await pool.fetchval(
                    f"SELECT binding#>>'{{target,manifest_digest}}' FROM {store.schema}.execution_resource WHERE run_attempt_id=%s",
                    c.run_attempt_id,
                )
                == data['metadata']['agent_package_digest']
            )
        if expect_failure:
            assert await pool.fetchval(
                f"SELECT output IS NULL AND NOT (sandbox ? 'published') FROM {store.schema}.job WHERE id=%s",
                c.job_id,
            )
        elif session_turn:
            assert (
                await pool.fetchval(
                    "SELECT content FROM marie_runtime.agent_message WHERE job_id=%s AND role='assistant'",
                    c.job_id,
                )
                == expected_text
            )
        else:
            assert (
                await pool.fetchval(
                    f"SELECT output->>'text' FROM {store.schema}.job WHERE id=%s",
                    c.job_id,
                )
                == expected_text
            )
        assert (
            await pool.fetchval(
                f'SELECT cleanup FROM {store.schema}.execution_resource WHERE run_attempt_id=%s',
                c.run_attempt_id,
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
