from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.agent import AgentExecutor
from tests.agent.reply_model import ReplyModel


def test_missing_release_stops_worker_before_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marie.executor.agent import sandbox_contracts
    from marie.parsers import set_pod_parser
    from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler

    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', tmp_path)
    monkeypatch.delenv('MARIE_LOCAL_FIRECRACKER_DIR', raising=False)
    ready = MagicMock()
    monkeypatch.setattr(WorkerRequestHandler, '_claim_and_mark_ready', ready)
    args = set_pod_parser().parse_args(
        ['--uses', 'AgentExecutor', '--name', 'agent_executor']
    )
    with pytest.raises(RuntimeError, match='MARIE_LOCAL_FIRECRACKER_DIR'):
        WorkerRequestHandler(
            args, MagicMock(), deployment_name='agent_executor', node_info={}
        )
    ready.assert_not_called()


def test_missing_local_release_explains_install_at_configured_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marie.executor.agent import sandbox_contracts

    configured = tmp_path / 'sandbox directory'
    configured.mkdir()
    monkeypatch.setenv('MARIE_LOCAL_FIRECRACKER_DIR', str(configured))
    monkeypatch.delenv('MARIE_SANDBOX_RELEASE_DIR', raising=False)
    with pytest.raises(FileNotFoundError) as missing:
        sandbox_contracts.AttemptDeployment.for_saved_agents()
    message = str(missing.value)
    assert str(configured / 'assets/releases/local-repository-agent.json') in message
    assert f".venv/bin/python -m deploy.firecracker.install_local '{configured}'" in message
    assert 'deploy/firecracker/README.md' in message
    assert 'Restart AgentExecutor' in message

    override = tmp_path / 'other'
    monkeypatch.setenv('MARIE_SANDBOX_RELEASE_DIR', str(override))
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', override)
    with pytest.raises(FileNotFoundError, match='Unset MARIE_SANDBOX_RELEASE_DIR'):
        sandbox_contracts.AttemptDeployment.for_saved_agents()


def _write_guest(assets: Path) -> None:
    from deploy.firecracker.profile import ASSETS, LOCAL_PROFILE
    from marie.executor.agent.sandbox_contracts import Release

    directory = assets / 'releases'
    directory.mkdir(parents=True)
    manifest = {'profile': LOCAL_PROFILE, 'capability': 'sandbox'}
    for name in ASSETS:
        data = name.encode()
        (assets / name).write_bytes(data)
        manifest[f'{name}_sha256'] = hashlib.sha256(data).hexdigest()
    raw = json.dumps(manifest).encode()
    (assets / 'profile.json').write_bytes(raw)
    release = Release(
        runtime=dict(
            provider='self_hosted',
            profile=LOCAL_PROFILE,
            profile_digest=hashlib.sha256(raw).hexdigest(),
        ),
        image_digest=manifest['rootfs_sha256'],
        workloads={'repository-agent': 'c' * 64, 'python': 'd' * 64},
        packages={},
    )
    (directory / f'{LOCAL_PROFILE}.json').write_text(release.model_dump_json())
    (assets / 'firecracker').chmod(0o500)


@pytest.mark.skipif(os.getuid() == 0, reason='Local Firecracker runs as a non-root user')
def test_local_installer_is_atomic_and_repeatable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deploy.firecracker import install_local

    root = tmp_path / 'worker'
    root.mkdir()
    root.chmod(0o775)
    image = 'sha256:' + 'a' * 64
    builds = []

    def build(command: list, *, cwd: Path, check: bool) -> None:
        assert check
        assert not (root / 'assets').exists()
        if command[0] == 'docker':
            command[command.index('--iidfile') + 1].write_text(image)
            return
        assert command[2:] == ['--sandbox', image, 'local-repository-agent']
        builds.append(command[1])
        _write_guest(command[1])
        if len(builds) == 1:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(install_local.subprocess, 'run', build)
    with pytest.raises(subprocess.CalledProcessError):
        install_local.install(root)
    assert not list(root.iterdir())
    install_local.install(root)
    assert root.stat().st_mode & 0o777 == 0o700
    install_local.install(root)
    assert len(builds) == 2

    kernel = root / 'assets/kernel'
    kernel.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Invalid kernel asset'):
        install_local.install(root)
    assert kernel.read_bytes() == b'changed'


async def test_agent_logs_resolved_sandbox_once_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('MARIE_AGENT_TRACE_WRITER', str(tmp_path / 'retired.json'))
    monkeypatch.setenv('MARIE_LOCAL_FIRECRACKER_DIR', str(tmp_path))
    monkeypatch.delenv('MARIE_SANDBOX_RELEASE_DIR', raising=False)
    _write_guest(tmp_path / 'assets')
    executor = AgentExecutor(
        backend_config={
            'base_url': 'http://localhost:4512/v1/',
            'api_key': 'private-credential',
            'system_message': 'private-instructions',
        }
    )
    log = MagicMock()
    monkeypatch.setattr(executor.logger, 'info', log)
    try:
        executor.configure_attempt_worker()
        executor.configure_attempt_worker()
        log.assert_called_once()
        message = ' '.join(log.call_args.args[0].split())
        assert 'AgentExecutor sandbox configured' in message
        assert 'Mode shared (/agent/execute)' in message
        assert 'Provider self_hosted' in message
        assert 'Profile local-repository-agent' in message
        assert f'Host {socket.gethostname()}' in message
        assert 'Workloads repository-agent' in message
        assert 'Timeout 60s' in message
        assert f'Guest image sha256:{hashlib.sha256(b"rootfs").hexdigest()[:12]}' in message
        assert f'Firecracker directory {tmp_path}' in message
        assert 'Supervisor socket control.sock' in message
        assert 'Model relay http://127.0.0.1:4512/v1' in message
        assert 'private-' not in message
    finally:
        await executor.aclose()


@pytest.mark.parametrize('changed_asset', [None, 'kernel', 'rootfs', 'permissions'])
async def test_local_release_uses_installed_contract_and_requires_valid_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_asset: str | None
) -> None:
    from deploy.firecracker.profile import LOCAL_PROFILE
    from marie.executor.agent.sandbox_contracts import AttemptDeployment

    monkeypatch.setenv('MARIE_LOCAL_FIRECRACKER_DIR', str(tmp_path))
    monkeypatch.delenv('MARIE_SANDBOX_RELEASE_DIR', raising=False)
    _write_guest(tmp_path / 'assets')
    if changed_asset == 'permissions':
        tmp_path.chmod(0o775)
    elif changed_asset:
        (tmp_path / 'assets' / changed_asset).write_bytes(b'changed')
    deployment = AttemptDeployment.for_saved_agents()
    assert deployment.runtime.profile == LOCAL_PROFILE
    (binding,) = deployment.bindings
    assert binding.contract == 'repository_agent'
    executor = AgentExecutor(
        model=ReplyModel('available'),
        backend_config={'base_url': 'http://127.0.0.1:4000/v1', 'timeout_seconds': 180},
    )
    try:
        if changed_asset == 'permissions':
            with pytest.raises(ValueError, match='0775.*0700'):
                executor.configure_attempt_worker()
            return
        if changed_asset:
            with pytest.raises(ValueError, match=f'Invalid {changed_asset} asset'):
                executor.configure_attempt_worker()
            assert getattr(executor, '_attempt_worker', None) is None
            return
        executor.configure_attempt_worker()
        assert executor._attempt_worker.host_id == socket.gethostname()
        assert executor._attempt_worker.provider.complete.port == 4000
        assert executor._attempt_worker.config.timeout_seconds == 180
        docs = DocList[TextDoc]([TextDoc(text='Hello')])
        with pytest.raises(PermissionError, match='claimed sandbox'):
            await executor.execute_endpoint(
                docs, {'payload': {'ref_type': 'agent_turn'}}
            )
        result = await executor.execute_endpoint(docs)
        assert result[0].text == 'available'
    finally:
        await executor.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize('doc_text', [None, 'Existing document'])
async def test_local_executor_keeps_existing_document_and_content_items(doc_text):
    model = ReplyModel('received')
    worker = AgentExecutor(model=model)
    docs = DocList[TextDoc]([TextDoc(text=doc_text)] if doc_text else [])
    await worker.execute_endpoint(
        docs,
        {
            'payload': {'op_params': {'task': 'Incidental metadata'}},
            'content_items': [{'text': 'Existing content'}],
        },
    )
    text = [block['text'] for block in model.requests[0][0]['content']]
    assert text == ([doc_text] if doc_text else []) + ['Existing content']


@pytest.mark.parametrize('old', [{}, {'capability': 'text'}, {'capability': 'invoice'}])
def test_retired_firecracker_configuration_points_to_sandbox_release(old):
    with pytest.raises(ValueError, match='sandbox.release'):
        AgentExecutor(firecracker=old)


@pytest.mark.parametrize(
    'overrides',
    [
        {'tools': ['calculator']},
        {'model': ReplyModel('local')},
        {'dynamic_batching': {'/agent/execute': {'preferred_batch_size': 5}}},
        {'requests': {'/agent/execute': 'chat_endpoint'}},
    ],
)
def test_sandbox_refuses_local_or_remapped_execution(overrides):
    with pytest.raises(ValueError, match='Marie Sandbox'):
        AgentExecutor(sandbox={'release': 'unused'}, **overrides)
