"""Cancel a repository-agent package while a sibling runs on the same KVM host."""

import asyncio
import json
import os
import shutil
from functools import partial
from threading import Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import grpc
import pytest
from marie.job.attempt_dispatch import dispatch
from marie.job.dispatch_confirmation import DispatchAdmission, DispatchCallbacks
from marie.proto import jina_pb2_grpc
from marie.serve.discovery.etcd_client import EtcdClient
from marie.serve.runtimes.gateway.marie.agent_run_commands import (
    request_agent_cancellation,
)
from marie.state.semaphore_store import SemaphoreStore
from marie.types_core.request.data import DataRequest
from tests.integration.agent.firecracker.conftest import local_node as local_node
from tests.integration.agent.firecracker.test_claimed_sandbox import (
    ENDPOINT,
    EXECUTOR,
    Leaf,
    configure_claimed_node,
)

from deploy.firecracker import sandbox_channel
from deploy.marie_sandbox.agent_package import sha256
from marie.executor.agent import AgentExecutor
from marie.executor.agent.sandbox_allocation import SandboxStore
from marie.organization_paths import organization_root
from marie.scheduler.agent_models import bind_agent_models
from marie.scheduler.repository import JobRepository
from tests.integration.agent.firecracker.test_repository_package import (
    catalog as catalog,
)
from tests.integration.agent.firecracker.test_repository_package import (
    install_specialists,
)
from tests.integration.agent.firecracker.test_repository_package import (
    package_paths as package_paths,
)
from tests.integration.scheduler.test_sandbox_allocations import ROUTE, SQL, prepare
from tests.integration.scheduler.test_sandbox_allocations import db as db


@pytest.mark.parametrize(
    'stage', ['running', 'guardrail', 'publication', 'specialist', 'swarm']
)
async def test_cancel_selected_package(
    db, catalog, local_node, tmp_path, monkeypatch, package_paths, stage
):
    port = os.getenv('MARIE_SUSPENSION_HA_ETCD_PORT')
    if not port:
        pytest.skip('requires disposable etcd')
    pool, store = db
    await pool.execute((SQL / '134_agent_run_cancellation.sql').read_text())
    release = configure_claimed_node(db, local_node, tmp_path, monkeypatch)
    provider, supervisor, boots, _ = local_node
    supervisor.slots.add(1)
    if stage in ('specialist', 'swarm'):
        org, agent, _, _, digest = await install_specialists(
            pool, tmp_path, monkeypatch, swarm={} if stage == 'swarm' else None
        )
        if stage == 'swarm':
            await pool.execute(
                "INSERT INTO marie_runtime.agent_package_rollouts VALUES (%s,'default','self_hosted','swarm')",
                org,
            )
    else:
        package = package_paths[0]
        raw = (package / 'manifest.json').read_bytes()
        digest = sha256(raw)
        manifest = json.loads(raw)
        org, agent = UUID(manifest['organizationId']), UUID(manifest['agentId'])
        root = tmp_path / 'store'
        shutil.copytree(
            package,
            organization_root(org, root) / '.agent-packages' / str(agent) / digest,
        )
        monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(root))
        await pool.execute(
            "INSERT INTO marie_runtime.agent_package_access(id,organization_id,visibility,package_digest) VALUES (%s,%s,'organization',%s)",
            agent,
            org,
            digest,
        )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_package_rollouts VALUES (%s,'default','self_hosted','single')",
        org,
    )
    dag, actor = uuid4(), uuid4()
    invocation_sent = asyncio.Event()
    publication_reached = asyncio.Event()
    resume_publication = asyncio.Event()
    loop = asyncio.get_running_loop()
    selected_task = (
        'Race this canary answer'
        if stage != 'running'
        else 'Hold this canary model call for cancellation'
    )
    if stage == 'specialist':
        selected_task = 'delegate canary cancel child'
    if stage == 'swarm':
        selected_task = 'swarm canary'
    send = sandbox_channel._send

    def observe_request(sock, key, role, data, limit):
        send(sock, key, role, data, limit)
        if role == b'request':
            request = json.loads(data)
            if stage == 'specialist':
                if request.get('participant', {}).get('visit'):
                    loop.call_soon_threadsafe(invocation_sent.set)
            elif stage == 'swarm':
                if 'initial handoff' in request['task']:
                    loop.call_soon_threadsafe(invocation_sent.set)
            elif selected_task in request['task']:
                loop.call_soon_threadsafe(invocation_sent.set)

    monkeypatch.setattr(sandbox_channel, '_send', observe_request)
    etcd = EtcdClient(
        '127.0.0.1', int(port), namespace='cancel' + uuid4().hex, timeout=3
    )
    tickets = SemaphoreStore(etcd)
    tickets.set_capacity(EXECUTOR, 2)
    servers, executors, claims, tasks, leaves = [], [], [], [], []

    async def dispatch_sibling(task):
        metadata = {
            'on': ROUTE,
            'op_params': {
                'workload': 'repository-agent',
                'agent_id': str(agent),
                'store_response': True,
                'task': task,
            },
        }
        async with pool.acquire() as conn:
            await bind_agent_models(
                conn,
                [{'organization_id': org, 'data': {'metadata': metadata}}],
                fabric_group_id='default',
            )
        assert metadata['agent_package_digest'] == digest
        c, _ = await prepare(
            db, target=False, data={'metadata': metadata}, organization_id=org
        )
        claims.append(c)
        await pool.execute(
            f'UPDATE {store.schema}.job SET dag_id=%s,sandbox=NULL WHERE id=%s',
            dag,
            c.job_id,
        )
        await pool.execute(
            f'UPDATE {store.schema}.job_attempt SET dag_id=%s WHERE job_id=%s',
            dag,
            c.job_id,
        )
        executor = AgentExecutor(
            sandbox=dict(
                release=release,
                workloads=[
                    {'workload': 'repository-agent', 'contract': 'repository_agent'}
                ],
                schema_name=store.schema,
            )
        )
        executors.append(executor)
        leaf = Leaf(executor, tickets, AsyncMock(), AsyncMock())
        leaves.append(leaf)
        handler = leaf.handler
        leaf.worker.provider = provider
        handler._job_info_client = SimpleNamespace(
            storage=SimpleNamespace(connection_pool=AsyncMock(return_value=pool))
        )
        handler._sem_ticket_lock = Lock()
        handler._active_sem_tickets = {}
        handler._schedule_deployment_ready_after_terminal = Mock()
        job, attempt = str(c.job_id), str(c.run_attempt_id)
        handler._record_started_job.side_effect = lambda *_: handler._sem_track(
            job,
            EXECUTOR,
            run_attempt_id=attempt,
            ttl=60,
        )
        handler._record_successful_job.side_effect = lambda *_, expected_attempt: (
            handler._sem_untrack(
                job,
                expected_attempt=expected_attempt,
            )
        )
        server = grpc.aio.server()
        servers.append(server)
        jina_pb2_grpc.add_JinaSingleDataRequestRPCServicer_to_server(leaf, server)
        jina_pb2_grpc.add_JinaDiscoverEndpointsRPCServicer_to_server(leaf, server)
        port = server.add_insecure_port('127.0.0.1:0')
        await server.start()
        assert tickets.reserve(
            EXECUTOR, job, node='', owner=job, run_attempt_id=attempt
        )
        request = DataRequest()
        request.header.exec_endpoint = ENDPOINT
        request.header.target_executor = EXECUTOR
        request.parameters = dict(
            job_id=job,
            dag_id=str(dag),
            run_owner='owner',
            run_attempt_id=attempt,
            payload=metadata,
        )
        callbacks = DispatchCallbacks(
            AsyncMock(),
            None,
            AsyncMock(),
            DispatchAdmission(
                False, partial(store.reserve, pool, c.job_id, c.run_attempt_id, 'owner')
            ),
        )
        tasks.append(
            asyncio.create_task(
                dispatch(
                    request,
                    [dict(address=f'127.0.0.1:{port}', endpoint=ENDPOINT)],
                    callbacks,
                )
            )
        )

    try:
        await dispatch_sibling(selected_task)
        selected = claims[0]
        if stage == 'publication':
            publish = SandboxStore.commit_result

            async def hold_publication(store, tx, claim, output):
                if claim.handle.attempt_id == selected.run_attempt_id:
                    publication_reached.set()
                    await resume_publication.wait()
                return await publish(store, tx, claim, output)

            monkeypatch.setattr(SandboxStore, 'commit_result', hold_publication)
        elif stage == 'guardrail':

            async def blocked_guardrail(*args):
                publication_reached.set()
                await asyncio.Future()

            monkeypatch.setattr(
                executors[0], '_run_after_guardrails', blocked_guardrail
            )
        await dispatch_sibling('Complete the sibling canary')
        await asyncio.wait_for(
            (
                publication_reached
                if stage in ('publication', 'guardrail')
                else invocation_sent
            ).wait(),
            25,
        )
        await pool.execute(
            'DELETE FROM marie_runtime.agent_package_rollouts WHERE organization_id=%s',
            org,
        )
        with pytest.raises(ValueError, match='unavailable'):
            await dispatch_sibling('New submission during withdrawal')
        receipt = await request_agent_cancellation(
            JobRepository({}, pool=pool),
            schema=store.schema,
            job_id=selected.job_id,
            organization_id=org,
            requested_by=actor,
            reason='Cancel selected package',
            run_attempt_id=selected.run_attempt_id,
        )
        assert receipt['state'] == 'cancelled'
        resume_publication.set()
        responses = await asyncio.wait_for(asyncio.gather(*tasks), 15)
        assert all(r.status.code == 0 for r in responses)
        leaves[0].handler._record_failed_job.assert_not_awaited()
        leaves[0].handler._record_successful_job.assert_not_awaited()
        leaves[1].handler._record_successful_job.assert_awaited_once()
        assert await pool.fetchval(
            f"""SELECT j.state='cancelled' AND j.output IS NULL AND NOT j.sandbox ? 'published'
                AND a.terminal_status='STOPPED' AND r.cleanup='confirmed'
                FROM {store.schema}.job j JOIN {store.schema}.job_attempt a ON a.job_id=j.id
                JOIN {store.schema}.execution_resource r ON r.run_attempt_id=a.run_attempt_id WHERE j.id=%s""",
            selected.job_id,
        )
        assert await pool.fetchval(
            f"""SELECT output->>'text'='canary passed' AND dag_id=%s
                FROM {store.schema}.job WHERE id=%s""",
            dag,
            claims[1].job_id,
        )
        assert len(boots) == 2 and len(supervisor.slots) == 2
        assert not provider.sessions and not supervisor.active
        for c in claims:
            assert not tickets.validate_holder(
                EXECUTOR,
                str(c.job_id),
                owner=str(c.job_id),
                run_attempt_id=str(c.run_attempt_id),
            )
    finally:
        resume_publication.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for server in servers:
            await server.stop(None)
        for executor in executors:
            await executor.aclose()
        etcd.close()
