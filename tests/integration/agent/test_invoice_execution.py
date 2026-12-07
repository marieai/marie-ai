from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from docarray import DocList

from marie.api import AssetKeyDoc
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.query_planner.base import PlannerInfo


def test_invoice_plan_uses_separate_dependent_and_does_not_accept_route_override():
    from marie.query_planner.invoice_review_planner import invoice_review_plan

    info = PlannerInfo(name='invoice_tool_review', base_id=str(uuid4()))
    first, consumer = invoice_review_plan(info).nodes
    assert consumer.dependencies == [first.task_id]
    assert (
        first.definition.endpoint == 'firecracker_agent_executor://agent/invoice-review'
    )
    assert consumer.definition.endpoint.endswith('/consume-invoice-review')
    info.metadata = {'on': 'agent_executor://agent/execute'}
    with pytest.raises(ValueError):
        invoice_review_plan(info)


def test_isolated_executor_never_routes_to_default():
    distributor = GatewayJobDistributor(
        deployment_nodes={'firecracker_agent_executor': [{'endpoint': '/default'}]}
    )
    with pytest.raises(RuntimeError):
        distributor._resolve_endpoint(
            'job', 'firecracker_agent_executor://agent/invoice-review'
        )


async def test_late_gateway_completion_preserves_successor(monkeypatch):
    distributor = GatewayJobDistributor()
    releases = [asyncio.Event(), asyncio.Event()]

    async def deliver(submission_id, job_info, send_callback):
        await releases[int(job_info.metadata['run_attempt_id'])].wait()

    monkeypatch.setattr(distributor, 'send', deliver)
    tasks = []
    for attempt in range(2):
        info = JobInfo(
            status=JobStatus.PENDING,
            entrypoint='x',
            metadata={'run_attempt_id': str(attempt)},
        )
        tasks.append(await distributor.send_nowait('job', info, lambda: None))
    releases[0].set()
    await tasks[0]
    await asyncio.sleep(0)
    assert not distributor.cancel_job('job', run_attempt_id='0')
    assert distributor.cancel_job('job', run_attempt_id='1')
    with pytest.raises(asyncio.CancelledError):
        await tasks[1]


async def test_invoice_executor_only_accepts_job_locator():
    runtime = AsyncMock()
    runtime.execute.return_value = {'state': 'waiting_review'}
    with AgentExecutor(
        invoice_runtime=runtime, enable_conversation_store=False
    ) as executor:
        job = str(uuid4())

        async def propagate(result, error):
            if error:
                raise error

        args = dict(
            docs=DocList[AssetKeyDoc](),
            tracing_context=None,
            completion_callback=propagate,
        )
        result = await executor.__acall__(
            '/agent/invoice-review', parameters={'job_id': job}, **args
        )
        assert result[0].tags == {'state': 'waiting_review'}
        runtime.execute.assert_awaited_once_with(job)
        with pytest.raises(ValueError):
            await executor.__acall__(
                '/agent/invoice-review',
                parameters={'job_id': job, 'tenant': 'fake'},
                **args,
            )
    with AgentExecutor() as executor, pytest.raises(ValueError, match='isolated'):
        await executor.__acall__(
            '/agent/invoice-review', parameters={'job_id': job}, **args
        )


def test_verified_pdf_image_and_digest(tmp_path: Path):
    import subprocess

    from marie.executor.agent.invoice_inputs import invoice_image

    content = b'%PDF-1.4 fixture'
    source = tmp_path / 'invoice.pdf'
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    image = invoice_image(source, digest, tmp_path / 'disk')
    read = subprocess.check_output(
        ['debugfs', '-R', 'cat /invoice.pdf', image], stderr=subprocess.DEVNULL
    )
    assert read == content
    with pytest.raises(ValueError, match='digest'):
        invoice_image(source, 'a' * 64, tmp_path / 'second')


def test_signed_profile_rejects_modified_asset(tmp_path):
    import base64
    import json

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from deploy.firecracker.profile import load_profile

    data = dict(
        model='aimock',
        model_url='http://127.0.0.1:4010/v1/chat/completions',
        sdk_version='1.69.0',
    )
    for asset in ('firecracker', 'jailer', 'kernel', 'rootfs'):
        (tmp_path / asset).write_bytes(asset.encode())
        data[asset + '_sha256'] = hashlib.sha256(asset.encode()).hexdigest()
    raw = json.dumps(data).encode()
    key = Ed25519PrivateKey.generate()
    pub = base64.b64encode(key.public_key().public_bytes_raw()).decode()
    (tmp_path / 'profile.json').write_bytes(raw)
    (tmp_path / 'profile.sig').write_bytes(base64.b64encode(key.sign(raw)))
    pin = hashlib.sha256(raw).hexdigest()
    assert load_profile(tmp_path, pin, pub) == data
    (tmp_path / 'kernel').write_bytes(b'changed')
    with pytest.raises(ValueError, match='kernel'):
        load_profile(tmp_path, pin, pub)
