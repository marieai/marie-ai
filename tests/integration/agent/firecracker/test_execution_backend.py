from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import socket
import subprocess
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deploy.firecracker import guest
from deploy.firecracker.supervisor import Supervisor, SupervisorClient
from deploy.firecracker.transport import Channel
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
@pytest.mark.parametrize('runtime', ['socketpair', 'kvm', 'jailed-kvm'])
async def test_native_guest_uses_scheduler_task_and_host_pinned_model(
    tmp_path, monkeypatch, runtime
):
    from deploy.firecracker.runner import FirecrackerRunner

    assets = os.getenv('MARIE_FIRECRACKER_ASSETS')
    real_vm = runtime != 'socketpair'
    if real_vm and not assets:
        pytest.skip('set MARIE_FIRECRACKER_ASSETS to boot the image')
    if runtime == 'jailed-kvm':
        kernel = os.getenv('MARIE_TEST_WORKER_KERNEL')
        if not kernel:
            pytest.skip('set MARIE_TEST_WORKER_KERNEL to boot a disposable jailer host')
        if not shutil.which('qemu-system-x86_64'):
            pytest.fail('qemu-system-x86_64 is required for the nested jailer test')
        disk = tmp_path / 'jailed-worker.ext4'
        subprocess.run(
            [Path(__file__).with_name('build-test-worker.sh'), assets, disk], check=True
        )

    seen = []

    class Completion(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path, body))
            result = {
                'id': 'response',
                'created': 1,
                'object': 'chat.completion',
                'model': 'fixture',
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': 'Wednesday'},
                        'finish_reason': 'stop',
                    }
                ],
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    server = ThreadingHTTPServer(('127.0.0.1', 0), Completion)
    Thread(target=server.serve_forever, daemon=True).start()
    key = Ed25519PrivateKey.generate()
    profile = {
        'model': 'fixture',
        'model_url': f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
        'sdk_version': '1.69.0',
        **{
            name + '_sha256': 'a' * 64
            for name in ('firecracker', 'kernel', 'jailer', 'rootfs')
        },
    }
    if real_vm:
        for name in ('firecracker', 'kernel', 'jailer', 'rootfs'):
            with (Path(assets) / name).open('rb') as image:
                profile[name + '_sha256'] = hashlib.file_digest(
                    image, 'sha256'
                ).hexdigest()
    manifest = json.dumps(profile).encode()
    (tmp_path / 'profile.json').write_bytes(manifest)
    (tmp_path / 'profile.sig').write_bytes(base64.b64encode(key.sign(manifest)))
    digest = hashlib.sha256(manifest).hexdigest()
    job_id, attempt = str(uuid4()), str(uuid4())

    @contextmanager
    def launch(key, slot, seconds, fd):
        assert fd is None
        if runtime == 'jailed-kvm':
            from tests.integration.agent.firecracker.nested_jailer import (
                open_jailed_worker,
            )

            with open_jailed_worker(
                Path(kernel), disk, Path(assets) / 'rootfs', key, seconds, logs=tmp_path
            ) as connection:
                yield connection
            return
        if real_vm:
            root = Path(assets)
            runner = FirecrackerRunner(
                root / 'firecracker', root / 'kernel', root / 'rootfs', tmp_path
            )
            with runner.open(seconds) as connection:
                yield connection
            return
        host, vm = socket.socketpair()
        with host, vm:
            worker = Thread(target=lambda: asyncio.run(guest.run(Channel(vm))))
            worker.start()
            try:
                yield host
            finally:
                host.shutdown(socket.SHUT_RDWR)
                worker.join(5)
                assert not worker.is_alive()

    def authorized(j, a, owner, task_digest):
        return (j, a, owner, task_digest) == (
            job_id,
            attempt,
            'scheduler',
            hashlib.sha256(b'Which day follows Tuesday?').hexdigest(),
        )

    supervisor = Supervisor(
        os.getuid(), digest, 1, authorized, launch, claim=authorized
    )
    path = tmp_path / 'control'

    # This unprivileged test exercises peer credentials against the current UID.
    def test_client(*args, **kwargs):
        return SupervisorClient(*args, **kwargs, expected_uid=os.getuid())

    monkeypatch.setattr('deploy.firecracker.supervisor.SupervisorClient', test_client)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(path))
            listener.listen()

            def accept():
                control, _ = listener.accept()
                with control:
                    supervisor.handle(control)

            node = Thread(target=accept, daemon=True)
            node.start()
            worker = AgentExecutor(
                firecracker={
                    'supervisor_socket': str(path),
                    'profile_dir': str(tmp_path),
                    'profile_digest': digest,
                    'profile_public_key': base64.b64encode(
                        key.public_key().public_bytes_raw()
                    ).decode(),
                },
                system_message='Keep it short.',
            )

            class WorkerStream:
                async def process_single_data(self, *, request, send_callback):
                    assert request.header.target_executor == 'agent_executor'
                    assert request.header.exec_endpoint == '/agent/execute'
                    completion = []

                    async def record(output, error):
                        completion.append((output, error))

                    await worker.__acall__(
                        request.header.exec_endpoint,
                        completion_callback=record,
                        docs=request.docs,
                        parameters=request.parameters,
                        tracing_context=None,
                    )
                    ((output, error),) = completion
                    if error:
                        raise error
                    return output

            distributor = GatewayJobDistributor(
                gateway_streamer=WorkerStream(),
                deployment_nodes={'agent_executor': [{'endpoint': '/agent/execute'}]},
            )
            job = JobInfo(
                status=JobStatus.PENDING,
                entrypoint='agent_executor://agent/execute',
                metadata={
                    'metadata': {
                        'op_params': {
                            'task': 'Which day follows Tuesday?',
                            'store_response': True,
                        }
                    },
                    'node_task_id': job_id,
                    'run_owner': 'scheduler',
                    'run_attempt_id': attempt,
                },
            )
            docs = await distributor.send(job_id, job, send_callback=lambda: None)
            local_model = ReplyModel('Wednesday')
            worker = AgentExecutor(model=local_model, system_message='Keep it short.')
            local_docs = await distributor.send(job_id, job, send_callback=lambda: None)
            assert local_model.requests[0][0]['content'] == [
                {'text': 'Which day follows Tuesday?'}
            ]
            assert local_docs[0].text == docs[0].text
            assert (
                local_docs[0].job_output == docs[0].job_output == {'text': 'Wednesday'}
            )
            assert local_docs[0].tags['execution_id'] == docs[0].tags['execution_id']
            node.join(5)
            assert not node.is_alive()
    finally:
        server.shutdown()
        server.server_close()
    assert docs[0].text.strip() == 'Wednesday'
    assert docs[0].tags['execution_id'] == job_id
    assert docs[0].tags['status'] == 'completed'
    assert docs[0].tags['tool_calls'] == 0
    [(url, request)] = seen
    assert url == '/v1/chat/completions'
    assert request['model'] == 'fixture'
    assert 'Which day follows Tuesday?' in str(request['messages'])
    assert 'Keep it short.' in str(request['messages'])
    assert 'tools' not in request


@pytest.mark.asyncio
async def test_supervisor_authorizes_only_the_active_owner_and_route():
    from deploy.firecracker import service
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    port = os.getenv('MARIE_FIRECRACKER_TEST_PG_PORT')
    if not port:
        pytest.skip('requires disposable PostgreSQL via MARIE_FIRECRACKER_TEST_PG_PORT')
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(f'postgresql://postgres@127.0.0.1:{int(port)}/postgres')
    schema = 'fc_' + uuid4().hex
    job, attempt, dag = (str(uuid4()) for _ in range(3))
    sql = Path(__file__).resolve().parents[4] / 'config/psql/schema'
    try:
        for name in (
            '001_schema',
            '002_enums',
            '005_job',
            '065_job_attempt',
            '130_execution_resource',
        ):
            [script] = sql.glob(name + '*.sql')
            await pool.execute(script.read_text().replace('{schema}', schema))
        await pool.execute(
            f"""INSERT INTO {schema}.job(id,dag_id,name,state,run_owner,run_attempt_id,run_lease_expires_at,data)
            VALUES (%s,%s,'agent','active','scheduler',%s,now()+interval '1 minute',%s::jsonb)""",
            job,
            dag,
            attempt,
            json.dumps(
                {
                    'metadata': {
                        'on': 'agent_executor://agent/execute',
                        'op_params': {'task': 'Monday'},
                    },
                }
            ),
        )
        await pool.execute(
            f"""INSERT INTO {schema}.job_attempt(job_id,dag_id,job_name,run_attempt_id,run_owner,scheduler_lease_owner,executor)
            VALUES (%s,%s,'agent',%s,'scheduler','scheduler','agent_executor')""",
            job,
            dag,
            attempt,
        )

        async def check(
            node, *, claim=False, owner='scheduler', attempt_id=attempt, task='Monday'
        ):
            return await service.authorize_attempt(
                pool,
                schema,
                job,
                attempt_id,
                owner,
                task_digest=hashlib.sha256(task.encode()).hexdigest(),
                node=node,
                profile='a' * 64,
                claim=claim,
            )

        assert not await check('node-a', claim=True, task='Changed in transit')
        assert not await check('node-a')
        first, second = await asyncio.gather(
            check('node-a', claim=True), check('node-b', claim=True)
        )
        assert first != second
        winner, loser = ('node-a', 'node-b') if first else ('node-b', 'node-a')
        assert await check(winner)
        assert not await check(loser)
        assert not await check(winner, claim=True)
        assert not await check(loser, claim=True)
        assert not await check(winner, owner='another-owner')
        assert not await check(winner, attempt_id=str(uuid4()))
        await pool.execute(f"UPDATE {schema}.job SET data='{{}}'")
        assert not await check(winner)
    finally:
        await pool.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')
        await pool.close()
