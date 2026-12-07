"""Scheduled invoice acceptance using PostgreSQL, versioned S3, AIMock and real KVM."""

from __future__ import annotations

import asyncio
import base64
import os
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path
from threading import Event, Thread

import boto3
import httpx
import pytest
from fastapi import FastAPI
from reportlab.pdfgen.canvas import Canvas

from deploy.firecracker.runner import FirecrackerRunner
from deploy.firecracker.supervisor import Supervisor, SupervisorClient
from marie.api.routes.agent_reviews import register_agent_review_routes
from marie.executor.agent import AgentExecutor
from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint
from marie.executor.agent.invoice_inputs import InvoiceInputs
from marie.executor.agent.invoice_runtime import InvoiceRuntime
from marie.query_planner.invoice_review_planner import QUEUE
from marie.scheduler.invoice_worker import poll_once, submit
from tests.integration.agent.firecracker.nested_jailer import open_jailed_worker
from tests.unit.api.test_agent_reviews import (
    CONFIG,
    ISSUER,
    bearer,
)

pytest_plugins = (
    'tests.integration.agent.firecracker.test_kvm',
    'tests.integration.scheduler.test_invoice_review_repository',
    'tests.unit.api.test_agent_reviews',
)


@pytest.fixture(scope='module')
def inputs():
    if not os.getenv('MARIE_FIRECRACKER_ASSETS') or not os.getenv(
        'MARIE_INVOICE_TEST_PORT'
    ):
        pytest.skip('requires real KVM guest assets and isolated PostgreSQL')
    env = {
        **os.environ,
        'MINIO_ROOT_USER': 'invoice-test',
        'MINIO_ROOT_PASSWORD': secrets.token_hex(22),
        'MINIO_KMS_SECRET_KEY': 'synthetic:'
        + base64.b64encode(secrets.token_bytes(32)).decode(),
    }
    container = subprocess.check_output(
        [
            'docker',
            'run',
            '--rm',
            '-d',
            '-p',
            '127.0.0.1::9000',
            '-e',
            'MINIO_ROOT_USER',
            '-e',
            'MINIO_ROOT_PASSWORD',
            '-e',
            'MINIO_KMS_SECRET_KEY',
            'minio/minio@sha256:a1a8bd4ac40ad7881a245bab97323e18f971e4d4cba2c2007ec1bedd21cbaba2',
            'server',
            '/data',
        ],
        env=env,
        text=True,
    ).strip()
    try:
        port = (
            subprocess.check_output(
                ['docker', 'port', container, '9000/tcp'], text=True
            )
            .strip()
            .rsplit(':', 1)[1]
        )
        endpoint = 'http://127.0.0.1:' + port
        for _ in range(80):
            try:
                if (
                    httpx.get(
                        endpoint + '/minio/health/ready', timeout=1, trust_env=False
                    ).status_code
                    == 200
                ):
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        else:
            pytest.fail('disposable MinIO did not become ready')
        client = boto3.client(
            's3',
            endpoint_url=endpoint,
            region_name='us-east-1',
            aws_access_key_id=env['MINIO_ROOT_USER'],
            aws_secret_access_key=env['MINIO_ROOT_PASSWORD'],
        )
        client.create_bucket(Bucket='synthetic-invoices')
        client.put_bucket_versioning(
            Bucket='synthetic-invoices', VersioningConfiguration={'Status': 'Enabled'}
        )
        yield client
    finally:
        subprocess.run(
            ['docker', 'stop', '-t', '2', container],
            check=True,
            stdout=subprocess.DEVNULL,
        )


@pytest.fixture(scope='module', params=('direct', 'jailed'))
def jailed_worker(request, tmp_path_factory) -> tuple[Path, Path] | None:
    if request.param == 'direct':
        return None
    kernel = os.getenv('MARIE_TEST_WORKER_KERNEL')
    if not kernel:
        pytest.skip('set MARIE_TEST_WORKER_KERNEL to qualify the production jailer')
    if not shutil.which('qemu-system-x86_64'):
        pytest.fail('install qemu-system-x86_64 to run the jailed worker')
    assets = os.environ['MARIE_FIRECRACKER_ASSETS']
    worker_disk = tmp_path_factory.mktemp('jailed-worker') / 'worker.ext4'
    script = Path(__file__).parent / 'firecracker' / 'build-test-worker.sh'
    subprocess.run([script, assets, worker_disk], check=True)
    return Path(kernel).resolve(strict=True), worker_disk


@pytest.mark.parametrize('decision,total', [('approve', '117.80'), ('deny', '209.93')])
async def test_invoice_dag_survives_worker_replacement(
    lane,
    inputs,
    assets,
    aimock,
    jailed_worker,
    tmp_path: Path,
    signing_key,
    trusted_keys,
    decision,
    total,
    monkeypatch,
):
    repo, pool, schema, _ = lane
    inputs = InvoiceInputs(
        inputs, 'synthetic-invoices', 'tenant', await repo.storage_namespace()
    )
    profile = 'a' * 64
    pdf = tmp_path / 'source.pdf'
    canvas = Canvas(str(pdf))
    canvas.drawString(45, 50, 'Invoice total ' + total)
    canvas.save()
    ids = await submit(repo, inputs, pdf, 'doc', profile)
    await pool.execute(
        f"INSERT INTO {schema}.invoice_reviewer_grant(tenant_id,document_id,issuer,subject) VALUES ('tenant','doc',%s,'reviewer-1')",
        ISSUER,
    )
    run_dir = tmp_path / 'vms'
    run_dir.mkdir(mode=0o700)
    vm = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', run_dir
    )
    key = secrets.token_bytes(32)

    async def poll(node):
        async with httpx.AsyncClient(trust_env=False) as client:
            loop = asyncio.get_running_loop()

            def verify(job, attempt):
                future = asyncio.run_coroutine_threadsafe(
                    repo.validate_attempt(job, attempt, node, image_digest=profile),
                    loop,
                )
                try:
                    return future.result(2)
                except TimeoutError:
                    future.cancel()
                    return None

            def launch(key, slot, timeout, fd):
                assert fd is not None
                if jailed_worker:
                    return open_jailed_worker(
                        *jailed_worker, assets / 'rootfs', key, timeout, fd, tmp_path
                    )
                return vm.open(
                    timeout,
                    input_image=Path(f'/proc/self/fd/{fd}').resolve(strict=True),
                )

            service = Supervisor(os.getuid(), profile, 1, verify, launch)

            def factory(job, attempt):
                return SupervisorClient(control, job, attempt, profile, os.getuid())

            runtime = InvoiceRuntime(
                repository=repo,
                runner=factory,
                inputs=inputs,
                checkpoints=ReviewCheckpoint(key),
                client=client,
                model_url=aimock + '/v1/chat/completions',
                model='aimock',
                profile=profile,
                node=node,
                queue=QUEUE,
                tenant='tenant',
            )
            with AgentExecutor(
                invoice_runtime=runtime, enable_conversation_store=False
            ) as executor:
                control = run_dir / 'ctl'
                with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
                    listener.bind(str(control))
                    listener.listen()
                    listener.settimeout(0.15)
                    stop = Event()

                    def serve():
                        while not stop.is_set():
                            try:
                                conn, _ = listener.accept()
                            except TimeoutError:
                                continue
                            with conn:
                                service.handle(conn)

                    thread = Thread(target=serve)
                    thread.start()
                    try:
                        return await poll_once(runtime, executor)
                    finally:
                        stop.set()
                        await asyncio.to_thread(thread.join, 5)
                        assert not thread.is_alive()
                        control.unlink()

    (parked,) = await poll('worker-a')
    assert parked['state'] == 'waiting_review' and list(run_dir.iterdir()) == []
    assert await pool.fetchval(
        f'SELECT run_attempt_id IS NULL FROM {schema}.job WHERE id=%s', ids['job_id']
    )
    assert await poll('worker-b') == []
    app = FastAPI()
    register_agent_review_routes(app, {**CONFIG, 'schema': schema}, lambda: pool)
    path = '/api/agent-reviews/' + parked['review_id']
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='https://test'
    ) as api:
        headers = bearer(signing_key)
        review = await api.get(path, headers=headers)
        assert review.status_code == 200
        assert review.json()['note'] == 'Invoice total ' + total
        vote = await api.post(
            path + '/decision',
            headers=headers,
            json={
                'decision': decision,
                'proposal_digest': review.json()['proposal_digest'],
                'idempotency_key': 'vote-1',
            },
        )
        assert vote.status_code == 200
    if decision == 'approve':
        publish = repo.publish

        async def lose_ack(*args, **kwargs):
            await publish(*args, **kwargs)
            raise ConnectionResetError('Synthetic loss after PostgreSQL commit')

        with monkeypatch.context() as failure:
            failure.setattr(repo, 'publish', lose_ack)
            assert await poll('worker-b') == [{'state': 'resume_ready'}]
        assert (
            await pool.fetchval(
                f'SELECT count(*) FROM {schema}.invoice_receipt WHERE job_id=%s',
                ids['job_id'],
            )
            == 1
        )
    (resumed,) = await poll('replacement-worker')
    assert resumed['state'] == ('published' if decision == 'approve' else 'denied')
    (consumed,) = await poll('worker-c')
    assert consumed['disposition'] == resumed['state']
    assert bool(consumed['receipt_id']) == (decision == 'approve')
    assert await poll('worker-a') == []
    assert await pool.fetchval(
        f'SELECT count(*) FROM {schema}.invoice_receipt WHERE job_id=%s', ids['job_id']
    ) == int(decision == 'approve')
    assert (
        await pool.fetchval(
            f'SELECT count(*) FROM {schema}.invoice_consumption WHERE job_id=%s',
            ids['job_id'],
        )
        == 1
    )
    assert await pool.fetchval(
        f'SELECT bool_and(acknowledged_at IS NOT NULL) FROM {schema}.invoice_cleanup WHERE job_id=%s',
        ids['job_id'],
    )
    assert list(run_dir.iterdir()) == []
    assert (
        await pool.fetchval(
            f'SELECT state FROM {schema}.dag WHERE id=%s', ids['dag_id']
        )
        == 'completed'
    )


async def test_input_gc_spares_referenced_versions_and_serializes_submission(
    lane, inputs, tmp_path
):
    from datetime import datetime, timedelta, timezone

    from marie.scheduler.invoice_worker import collect_inputs, input_maintenance_lock
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, pool, schema, _ = lane
    inputs = InvoiceInputs(
        inputs, 'synthetic-invoices', 'tenant', await repo.storage_namespace()
    )
    document = tmp_path / 'input.pdf'
    document.write_bytes(b'%PDF-1.4 synthetic')
    unused, _, _ = inputs.capture(document)
    ids = await submit(repo, inputs, document, 'doc', 'a' * 64)
    cutoff = datetime.now(timezone.utc) + timedelta(minutes=1)
    async with input_maintenance_lock(repo, inputs, exclusive=False):
        with pytest.raises(ReviewConflict):
            await collect_inputs(repo, inputs, cutoff)
    assert await collect_inputs(repo, inputs, cutoff) >= 1
    obj = await pool.fetchval(
        f'SELECT input_version FROM {schema}.invoice_workflow WHERE job_id=%s',
        ids['job_id'],
    )
    versions = inputs.client.list_object_versions(Bucket=inputs.bucket)['Versions']
    assert obj in {v['VersionId'] for v in versions} and unused not in {
        v['VersionId'] for v in versions
    }
