"""Check the synthetic topology over dialable gRPC endpoints without a live cluster."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import grpc
import pytest
import yaml

from marie.executor.agent.sandbox_allocation import APPLICATION, snapshot
from marie.executor.agent.sandbox_contracts import AttemptDeployment
from marie.job.attempt_dispatch import dispatch
from marie.job.common import JobInfo, JobStatus
from marie.job.dispatch_confirmation import (
    DispatchAdmission,
    DispatchCallbacks,
    DispatchRejected,
    DispatchUnresolved,
)
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.orchestrate.flow.base import Flow
from marie.plugins.sandbox_artifacts import check_plugin_metadata
from marie.proto import jina_pb2, jina_pb2_grpc
from marie.state.slot_capacity_manager import SlotCapacityManager
from marie.types_core.request.data import DataRequest

ROOT = Path(__file__).resolve().parents[3] / 'deploy/marie_sandbox'
ENDPOINT = '/agent/execute'


def test_flow_parses_two_independent_pools() -> None:
    flow = Flow.load_config(str(ROOT / 'flow-canary.yml'))
    assert {
        name: (deployment.args.shards, deployment.args.replicas)
        for name, deployment in flow._deployment_nodes.items()
    } == {'agent_executor': (2, 4), 'extract_t': (2, 4)}


class Leaf:
    def __init__(self, busy: bool) -> None:
        self.identity = str(uuid4())
        self.busy = busy
        self.interrupt: str | None = None
        self.calls = 0
        self.probes = 0

    async def endpoint_discovery(self, request, context):
        self.probes += 1
        context.set_trailing_metadata((('marie-attempt-v1', self.identity),))
        return jina_pb2.EndpointsProto(endpoints=[ENDPOINT])

    async def process_single_data(self, request, context):
        self.calls += 1
        assert dict(context.invocation_metadata())['marie-worker'] == self.identity
        if self.interrupt == 'before':
            await context.abort(grpc.StatusCode.UNAVAILABLE, 'lost admission')
        outcome = 'BUSY_UNCLAIMED' if self.busy else 'CLAIMED'
        await context.send_initial_metadata((('marie-admission', outcome),))
        if self.interrupt == 'after':
            await context.abort(grpc.StatusCode.UNAVAILABLE, 'lost reply')
        return request


@pytest.mark.parametrize(
    'shards,interrupt', [(1, None), (2, None), (2, 'before'), (2, 'after')]
)
async def test_direct_two_shards(
    shards: int,
    interrupt: str | None,
    monkeypatch: pytest.MonkeyPatch,
    sandbox_releases: Path,
) -> None:
    app, extraction = yaml.safe_load((ROOT / 'flow-canary.yml').read_text())[
        'executors'
    ]
    assert app['name'] == 'agent_executor' and extraction['name'] == 'extract_t'
    assert app['replicas'] == extraction['replicas'] == 4
    assert app['shards'] == extraction['shards'] == 2
    app_config = AttemptDeployment.from_config(app['uses']['with']['sandbox'])
    settings = extraction['uses']['with']
    ext_config = AttemptDeployment.from_config(settings['sandbox'], settings['plugins'])
    assert app_config.runtime == ext_config.runtime
    check_plugin_metadata(extraction['uses']['with']['plugins'], ext_config)
    count = shards * app['replicas']
    leaves = [Leaf(busy=n < count - 1) for n in range(count)]
    head = Leaf(busy=False)
    servers = []
    addresses = []
    try:
        for leaf in [head, *leaves]:
            server = grpc.aio.server()
            jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(leaf, server)
            jina_pb2_grpc.add_JinaSingleDataRequestRPCServicer_to_server(leaf, server)
            port = server.add_insecure_port('127.0.0.1:0')
            await server.start()
            servers.append(server)
            addresses.append(f'grpc://127.0.0.1:{port}')
        nodes = [
            {'address': addr, 'gateway': addresses[0], 'endpoint': ENDPOINT}
            for addr in addresses[1:]
        ]
        nodes += nodes[:1]  # Duplicate membership observed by two gateways.
        monkeypatch.delenv('MARIE_SLOTS_PER_NODE', raising=False)
        monkeypatch.delenv('MARIE_SLOTS_AGENT_EXECUTOR_PER_NODE', raising=False)
        manager = SlotCapacityManager(MagicMock(), logger=MagicMock())
        default_tickets = manager._capacity_targets_from_nodes(
            {'agent_executor': nodes}
        )['agent_executor']
        request = DataRequest()
        request.header.exec_endpoint = ENDPOINT
        request.header.target_executor = app['name']
        request.parameters = {
            'job_id': str(uuid4()),
            'run_attempt_id': str(uuid4()),
            'run_owner': 'scheduler',
        }
        reserve = AsyncMock(return_value=True)
        callbacks = DispatchCallbacks(
            AsyncMock(), None, AsyncMock(), DispatchAdmission(False, reserve)
        )
        if interrupt:
            leaves[0].busy = False
            leaves[0].interrupt = interrupt
            with pytest.raises(DispatchUnresolved):
                await dispatch(request, nodes, callbacks)
            assert [leaf.calls for leaf in leaves] == [1] + [0] * (count - 1)
            assert reserve.await_count == 1
            assert callbacks.before_send.await_count == int(interrupt == 'after')
            return
        await dispatch(request, nodes, callbacks)
        callbacks.before_send.assert_awaited_once_with(
            request, {'deployment': app['name'], 'address': addresses[-1]}
        )
        assert [leaf.calls for leaf in leaves] == [1] * count
        unique_dialable_leaves = len(
            {leaf.identity for leaf in leaves if leaf.probes == 1}
        )
        assert (unique_dialable_leaves, default_tickets, head.calls + head.probes) == (
            count,
            count,
            0,
        )
        callbacks.before_send.side_effect = DispatchRejected(
            'desired state write failed'
        )
        with pytest.raises(DispatchUnresolved):
            await dispatch(request, nodes, callbacks)
        assert leaves[-1].calls == 2
    finally:
        await asyncio.gather(*(server.stop(0) for server in servers))


@pytest.mark.parametrize('fragment', ['aws-plugin-canary.yml', 'gce/plugin-canary.yml'])
def test_cloud_extraction_worker_declarations(
    fragment: str, sandbox_releases: Path
) -> None:
    from marie.executor.agent.sandbox_contracts import load_deployment

    declarations = yaml.safe_load((ROOT / fragment).read_text())
    catalog = load_deployment((ROOT / fragment).read_text())
    check_plugin_metadata(declarations['plugins'], catalog)


def test_worker_does_not_log_job_store_credentials(monkeypatch) -> None:
    from marie.serve.runtimes.worker import request_handling as runtime

    handler = object.__new__(runtime.WorkerRequestHandler)
    handler.logger = MagicMock()
    monkeypatch.setattr(runtime, 'PostgreSQLKV', MagicMock())
    monkeypatch.setattr(runtime, 'JobInfoStorageClient', MagicMock())
    assert handler._init_job_info_client(None) is None
    marker = uuid4().hex
    handler._init_job_info_client(
        dict(
            provider='postgres',
            hostname='test',
            port=1,
            username='worker',
            password=marker,
            database='test',
        )
    )
    assert marker not in repr(handler.logger.mock_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'route,key',
    [
        ('extract_t://document/extract', 'uri'),
        ('extract_executor://document/extract', 'srcUrl'),
        (APPLICATION, None),
    ],
)
async def test_gateway_to_claim(route: str, key: str | None) -> None:
    extra = (
        {key: 's3://test/sample.pdf', 'asset_sha256': 'a' * 64, 'pages': '2,5'}
        if key
        else {'op_params': {'task': 'answer', 'workload': 'python'}}
    )
    data = {'metadata': {'on': route, **extra}}
    expected = snapshot(data)
    info = JobInfo(status=JobStatus.PENDING, entrypoint=route, metadata=data)
    params, _ = await GatewayJobDistributor()._build_payload(
        str(uuid4()), info, preserve_reference=True
    )
    request = DataRequest()
    request.parameters = params
    received = DataRequest(request.proto_with_data.SerializeToString()).parameters[
        'payload'
    ]
    assert snapshot({'metadata': received}) == expected
    if key:
        for change in (
            {key: 's3://test/other.pdf'},
            {'asset_sha256': 'b' * 64},
            {'pages': '1'},
        ):
            assert snapshot({'metadata': {**received, **change}}) != expected


@pytest.mark.parametrize('migrated', [False, True])
async def test_gateway_retains_document_identity_only_on_migrated_routes(
    migrated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_dispatch = AsyncMock()
    monkeypatch.setattr('marie.job.attempt_dispatch.dispatch', worker_dispatch)
    streamer = AsyncMock()
    distributor = GatewayJobDistributor(
        gateway_streamer=streamer,
        deployment_nodes={
            'extract_t': [{'endpoint': '/document/extract', 'requires_claim': migrated}]
        },
    )
    route = 'extract_t://document/extract'
    data = {'on': route, 'asset_sha256': 'a' * 64, 'uri': 's3://test/sample.pdf'}
    info = JobInfo(
        status=JobStatus.PENDING,
        entrypoint=route,
        metadata={'metadata': data, 'run_attempt_id': str(uuid4())},
    )
    await distributor.send(
        str(uuid4()),
        info,
        DispatchCallbacks(
            AsyncMock(), None, AsyncMock(), DispatchAdmission(False, AsyncMock())
        ),
    )
    if migrated:
        streamer.process_single_data.assert_not_awaited()
        request = worker_dispatch.await_args.args[0]
        received = DataRequest(request.proto_with_data.SerializeToString())
        assert snapshot({'metadata': received.parameters['payload']}) == snapshot(
            info.metadata
        )
    else:
        worker_dispatch.assert_not_awaited()
        request = streamer.process_single_data.await_args.kwargs['request']
        assert 'uri' not in request.parameters['payload']
    assert request.parameters['uri'] == data['uri']


async def test_gateway_discovers_claim_protocol_on_leaf_without_route_configuration(
    monkeypatch,
):
    import json

    from marie.serve.discovery import JsonAddress
    from marie.serve.runtimes.gateway.marie import MarieGateway
    from marie.serve.runtimes.servers import marie_gateway

    monkeypatch.setattr(
        marie_gateway.GRPCServer, 'async_is_ready', AsyncMock(return_value=True)
    )
    gateway = object.__new__(MarieGateway)
    gateway.logger = MagicMock()
    gateway.deployment_nodes = {}
    worker = Leaf(False)
    server = grpc.aio.server()
    jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(worker, server)
    jina_pb2_grpc.add_JinaSingleDataRequestRPCServicer_to_server(worker, server)
    address = f"grpc://127.0.0.1:{server.add_insecure_port('127.0.0.1:0')}"
    await server.start()
    try:
        registration = JsonAddress(
            'grpc://control.invalid:5000',
            metadata=json.dumps({'custom_executor': [address]}),
        )
        assert await gateway.gateway_server_online(
            'flow', {'flow': registration.add_value()}
        )
        assert gateway.deployment_nodes['custom_executor'][0]['requires_claim']
        streamer = AsyncMock()
        distributor = GatewayJobDistributor(
            gateway_streamer=streamer, deployment_nodes=gateway.deployment_nodes
        )
        reserve = AsyncMock(return_value=True)
        callbacks = DispatchCallbacks(
            AsyncMock(), None, AsyncMock(), DispatchAdmission(False, reserve)
        )
        info = JobInfo(
            status=JobStatus.PENDING,
            entrypoint='custom_executor://agent/execute',
            metadata={
                'metadata': {},
                'run_attempt_id': str(uuid4()),
                'run_owner': 'owner',
            },
        )
        await distributor.send(str(uuid4()), info, callbacks)
        assert worker.calls == 1
        reserve.assert_awaited_once()

        legacy = {'address': 'grpc://control.invalid:5000', 'endpoint': ENDPOINT}
        gateway.deployment_nodes['custom_executor'].append(legacy)
        strict = callbacks._replace(admission=DispatchAdmission(True, reserve))
        await distributor.send(str(uuid4()), info, strict)
        assert worker.calls == 2
        assert worker.probes >= 2
        with pytest.raises(DispatchRejected, match='Mixed'):
            await distributor.send(str(uuid4()), info, callbacks)
        legacy['address'] = address.removeprefix('grpc://')
        with pytest.raises(DispatchRejected, match='Mixed'):
            await distributor.send(str(uuid4()), info, strict)
        assert worker.calls == 2
        streamer.process_single_data.assert_not_called()
    finally:
        await server.stop(0)


async def test_one_agent_worker_accepts_ordinary_and_claimed_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from docarray import DocList
    from docarray.documents import TextDoc

    from marie.executor.agent import AgentExecutor, sandbox_contracts
    from marie.serve.discovery import JsonAddress
    from marie.serve.runtimes.gateway.marie import MarieGateway
    from marie.serve.runtimes.servers import marie_gateway
    from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
    from tests.agent.reply_model import ReplyModel

    monkeypatch.setattr(
        marie_gateway.GRPCServer, 'async_is_ready', AsyncMock(return_value=True)
    )
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', tmp_path)
    monkeypatch.delenv('MARIE_LOCAL_FIRECRACKER_DIR', raising=False)
    executor = AgentExecutor(model=ReplyModel('ordinary response'))
    handler = object.__new__(WorkerRequestHandler)
    handler._executor = executor
    handler.logger = MagicMock()
    gateway = object.__new__(MarieGateway)
    gateway.logger = MagicMock()
    gateway.deployment_nodes = {}
    server = grpc.aio.server()
    jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(handler, server)
    address = f"grpc://127.0.0.1:{server.add_insecure_port('127.0.0.1:0')}"
    registration = JsonAddress(
        'grpc://control.invalid:5000',
        metadata=json.dumps({'agent_executor': [address]}),
    )
    streamer = AsyncMock()
    claimed = AsyncMock()
    monkeypatch.setattr('marie.job.attempt_dispatch.dispatch', claimed)
    info = JobInfo(
        status=JobStatus.PENDING,
        entrypoint='agent_executor://agent/execute',
        metadata={'metadata': {}, 'run_attempt_id': str(uuid4())},
    )
    callbacks = DispatchCallbacks(
        AsyncMock(), None, AsyncMock(), DispatchAdmission(True, AsyncMock())
    )
    await server.start()
    try:
        release = sandbox_contracts.Release(
            runtime=dict(
                provider='self_hosted', profile='test', profile_digest='a' * 64
            ),
            image_digest='b' * 64,
            workloads={'repository-agent': 'c' * 64, 'python': 'd' * 64},
            packages={},
        )
        (tmp_path / 'signed-application-guest.json').write_text(
            release.model_dump_json()
        )
        executor.configure_attempt_worker()
        (binding,) = executor._attempt_worker.config.bindings
        assert binding.contract == 'repository_agent'
        await gateway.gateway_server_online('flow', {'flow': registration.add_value()})
        distributor = GatewayJobDistributor(
            gateway_streamer=streamer, deployment_nodes=gateway.deployment_nodes
        )
        nodes = gateway.deployment_nodes['agent_executor']
        assert [n['endpoint'] for n in nodes if n.get('supports_claim')] == [ENDPOINT]
        assert not any(n.get('requires_claim') for n in nodes)
        assert {'/chat', '/tools'} <= {n['endpoint'] for n in nodes}
        await distributor.send(str(uuid4()), info, callbacks)
        claimed.assert_awaited_once()
        streamer.process_single_data.assert_not_called()
        await distributor.send(
            str(uuid4()),
            info,
            callbacks._replace(admission=DispatchAdmission(False, AsyncMock())),
        )
        streamer.process_single_data.assert_awaited_once()
        docs = DocList[TextDoc]([])
        for payload in (
            {'ref_type': 'agent_turn'},
            {'op_params': {'workload': 'repository-agent'}},
        ):
            with pytest.raises(PermissionError, match='claimed sandbox'):
                await executor.execute_endpoint(docs, {'payload': payload})
        answer = await executor.execute_endpoint(
            docs, {'payload': {'op_params': {'task': 'Hello'}}}
        )
        assert answer[0].text == 'ordinary response'
    finally:
        await server.stop(0)
        await executor.aclose()


async def test_overlapping_jobs_share_discovery_only_until_it_finishes() -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class DelayedLeaf(Leaf):
        async def endpoint_discovery(self, request, context):
            entered.set()
            await release.wait()
            return await super().endpoint_discovery(request, context)

    leaves = [DelayedLeaf(False), DelayedLeaf(False)]
    servers = []
    nodes = []
    distributor = GatewayJobDistributor(AsyncMock(), {'agent_executor': nodes})

    async def submit() -> None:
        info = JobInfo(
            status=JobStatus.PENDING,
            entrypoint=APPLICATION,
            metadata={
                'metadata': {},
                'run_attempt_id': str(uuid4()),
                'run_owner': 'owner',
            },
        )
        reserve = AsyncMock(return_value=True)
        await distributor.send(
            str(uuid4()),
            info,
            DispatchCallbacks(
                AsyncMock(), None, AsyncMock(), DispatchAdmission(False, reserve)
            ),
        )
        reserve.assert_awaited_once()

    try:
        for leaf in leaves:
            server = grpc.aio.server()
            jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(leaf, server)
            jina_pb2_grpc.add_JinaSingleDataRequestRPCServicer_to_server(leaf, server)
            port = server.add_insecure_port('127.0.0.1:0')
            await server.start()
            servers.append(server)
            nodes.append(
                dict(
                    address=f'grpc://127.0.0.1:{port}',
                    endpoint=ENDPOINT,
                    requires_claim=True,
                )
            )
        first = asyncio.create_task(submit())
        await asyncio.wait_for(entered.wait(), 2)
        second = asyncio.create_task(submit())
        cancelled = asyncio.create_task(submit())
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        release.set()
        await asyncio.gather(first, second)
        assert [leaf.probes for leaf in leaves] == [1, 1]
        assert [leaf.calls for leaf in leaves] == [1, 1]

        # A restart at the same address must be observed on the next dispatch.
        for leaf in leaves:
            leaf.identity = str(uuid4())
        await submit()
        assert [leaf.probes for leaf in leaves] == [2, 2]
        leaves[0].identity = leaves[1].identity
        with pytest.raises(DispatchRejected, match='Duplicate'):
            await submit()
        assert sum(leaf.calls for leaf in leaves) == 3
    finally:
        release.set()
        await asyncio.gather(*(server.stop(0) for server in servers))


async def test_restart_while_another_worker_is_still_being_probed(monkeypatch) -> None:
    from marie.job import attempt_dispatch

    fast, slow = uuid4(), uuid4()
    probes = {}
    ready, release = asyncio.Event(), asyncio.Event()

    async def probe(address: str):
        if address == 'slow':
            await release.wait()
            return [ENDPOINT], slow
        ready.set()
        return [ENDPOINT], fast

    discovery = AsyncMock(side_effect=probe)
    monkeypatch.setattr(attempt_dispatch, 'discover_worker', discovery)
    nodes = [dict(address=address, endpoint=ENDPOINT) for address in ('fast', 'slow')]
    request = DataRequest()
    request.header.exec_endpoint = ENDPOINT
    reserve = AsyncMock(return_value=False)
    callbacks = DispatchCallbacks(
        AsyncMock(), None, AsyncMock(), DispatchAdmission(False, reserve)
    )

    first = asyncio.create_task(dispatch(request, nodes, callbacks, probes=probes))
    await asyncio.wait_for(ready.wait(), 1)
    # The fast address now reports the same identity as the slow one.
    fast = slow
    second = asyncio.create_task(dispatch(request, nodes, callbacks, probes=probes))
    await asyncio.sleep(0)
    release.set()
    one, two = await asyncio.gather(first, second, return_exceptions=True)
    assert isinstance(one, DispatchUnresolved)
    assert isinstance(two, DispatchRejected) and 'Duplicate' in str(two)
    assert discovery.await_count == 3
    reserve.assert_awaited_once()
    assert not probes
