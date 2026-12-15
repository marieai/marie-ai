"""Connect the scheduler test transport to the shared sandbox worker and a local KVM node."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from deploy.firecracker.jailer import JailedRunner
from deploy.firecracker.sandbox_supervisor import SandboxSupervisor
from deploy.firecracker.service import sandbox_authority
from marie.executor.agent import AgentExecutor, sandbox_contracts
from marie.executor.agent.sandbox_firecracker import FirecrackerProvider
from tests.integration.agent.firecracker.test_claimed_sandbox import Leaf


def invoice_node(pool, assets, directory, node, launch, monkeypatch):
    profile = (assets / 'profile.json').read_bytes()
    runner = JailedRunner(assets, directory, 'test-' + uuid4().hex, 2000, 2000)

    @contextmanager
    def boot(command, root, seconds, **options):
        with (
            (root / 'input').open('rb') as drive,
            launch(root.parent.name, 0, seconds, drive.fileno()) as stream,
        ):
            yield stream

    monkeypatch.setattr('deploy.firecracker.jailer.running_vm', boot)
    return SandboxSupervisor(
        os.getuid(),
        hashlib.sha256(profile).hexdigest(),
        1,
        sandbox_authority(pool, 'marie_scheduler'),
        runner,
        node,
        json.loads(profile),
    )


def invoice_executor(assets, directory, endpoint, node, dsn_env):
    os.environ['MARIE_FIRECRACKER_NODE'] = node
    release = json.loads((Path(assets) / 'releases/sandbox-canary.json').read_text())
    config = sandbox_contracts.Release.model_validate(release)
    worker = AgentExecutor(
        sandbox=dict(
            runtime=config.runtime.model_dump(),
            image_digest=config.image_digest,
            bindings=[
                dict(
                    contract='application',
                    workload='invoice',
                    policy='box',
                    profile_digest=config.workloads['invoice'],
                )
            ],
            input_roots={'invoice': str(directory)},
            database_dsn_env=dsn_env,
            timeout_seconds=45,
            max_input_bytes=12 << 20,
            max_output_bytes=1 << 20,
        )
    )
    worker._attempt_worker.provider = FirecrackerProvider(Path(endpoint), os.getuid())
    return worker


async def forward_invoice(worker, pool, tickets, request):
    """Use the real admission and terminal handlers with the harness's transport callbacks."""
    params = request.parameters
    attempt = worker._attempt_worker
    proof = uuid4().hex
    assert await attempt.lifecycle.store.reserve(
        pool,
        params['job_id'],
        params['run_attempt_id'],
        params['run_owner'],
        0,
        attempt.incarnation,
        proof,
    )
    done = AsyncMock()
    leaf = Leaf(worker, tickets, AsyncMock(), done)
    context = SimpleNamespace(
        invocation_metadata=lambda: [
            ('marie-worker', str(attempt.incarnation)),
            ('marie-proof', proof),
            ('marie-epoch', '1'),
        ],
        send_initial_metadata=AsyncMock(),
    )
    await attempt.handle(leaf.handler, [request], context)
    done.assert_awaited_once()
    return done.await_args.args[3]
