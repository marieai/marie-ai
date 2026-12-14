"""Guest adapter tests with a synthetic command and an in-process VM boundary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from deploy.firecracker.supervisor import SupervisorError
from deploy.marie_sandbox import guest, plugin_handler
from deploy.marie_sandbox.protocol import result_text
from marie.executor.agent.sandbox_provider import Observation


async def test_five_workloads_five_guests(
    local_node, tmp_path: Path, monkeypatch
) -> None:
    provider, service, boots, allocation = local_node
    daemon_starts = 0

    def fail(*args: object) -> None:
        nonlocal daemon_starts
        daemon_starts += 1
        pytest.fail('unexpected daemon')

    monkeypatch.setattr(plugin_handler, 'invoke_plugin', fail)
    # Exercise the real renderer, stdin, stdout and one-use workspace contract.
    # The fixture executable doesn't require a privileged Box runtime.
    command = tmp_path / 'box'
    workspaces = tmp_path / 'workspaces'
    command.write_text(
        f"""#!{sys.executable}
import json, os, sys, tomllib
settings = tomllib.load(open(sys.argv[3], 'rb'))
assert settings['agent']['workspace'] == os.getcwd()
with open({str(workspaces)!r},'a') as log:
    log.write(os.getcwd()+'\\n')
request = json.load(sys.stdin)
assert request['system_message'] == 'Run'
if request['task'] == 'controlled failure':
    sys.exit(1)
print(6 * 7 if request['task'] == 'print(6 * 7)' else request['task'],end='')
"""
    )
    command.chmod(0o700)
    monkeypatch.setattr(guest, 'BINARY', command)
    for name, task in [
        ('python', 'print(6 * 7)'),
        ('echo', 'native'),
        ('wasm', 'fixture'),
        ('default', 'controlled failure'),
        ('default', 'retry'),
    ]:
        item = allocation(name)
        data = json.dumps(
            {'workload': name, 'task': task, 'system_message': 'Run'}
        ).encode()
        await provider.start(item)
        assert item.provider_data == {'settled': True}
        try:
            if task == 'controlled failure':
                with pytest.raises(EOFError):
                    await provider.invoke(item, data)
            else:
                reply = await provider.invoke(item, data)
                assert result_text(reply) == ('42' if name == 'python' else task)
                with pytest.raises(SupervisorError):
                    await provider.invoke(item, data)
        finally:
            assert await provider.dispose(item) == Observation.DISPOSED
    guest_ids = [b.attempt for b in boots]
    assert len(set(guest_ids)) == 5 and daemon_starts == 0
    assert len({b.key for b in boots}) == 5
    paths = workspaces.read_text().splitlines()
    assert len(set(paths)) == 5 and all(not Path(p).exists() for p in paths)


async def test_denied_selector_and_tampered_profile(
    local_node, monkeypatch, tmp_path: Path
) -> None:
    provider, _, _, allocation = local_node
    item = allocation()
    await provider.start(item)
    with pytest.raises(ValueError, match='outside binding'):
        await provider.invoke(
            item, b'{"workload":"echo","task":"anything","system_message":"Run"}'
        )
    assert await provider.dispose(item) == Observation.DISPOSED
    monkeypatch.setattr(guest, 'PROFILES', tmp_path)
    (tmp_path / 'python').mkdir()
    (tmp_path / 'python/box.toml').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='Unapproved installed'):
        guest.check_handler(item.binding.model_dump(mode='json'))


def test_real_sandbox_kvm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Boot a local signed-release candidate without a privileged node supervisor."""
    import hashlib
    import os
    from uuid import uuid4

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.sandbox_channel import Boot, connect_guest, exchange

    location = os.getenv('MARIE_SANDBOX_TEST_KVM')
    if not location:
        pytest.skip('requires a disposable Linux KVM host and sandbox image')
    assets = Path(location)
    manifest = (assets / 'profile.json').read_bytes()
    profile = json.loads(manifest)
    assert profile['capability'] == 'sandbox'
    for asset in ('firecracker', 'kernel', 'rootfs'):
        with (assets / asset).open('rb') as stream:
            assert (
                hashlib.file_digest(stream, 'sha256').hexdigest()
                == profile[asset + '_sha256']
            )
    import subprocess
    from tempfile import NamedTemporaryFile

    from tests.integration.agent.firecracker.nested_jailer import open_jailed_worker

    kernel = os.getenv('MARIE_TEST_WORKER_KERNEL')
    if kernel:
        disk = tmp_path / 'jailed-worker.ext4'
        subprocess.run(
            [Path(__file__).with_name('build-test-worker.sh'), assets, disk], check=True
        )
    directory = tmp_path / 'run'
    directory.mkdir()
    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', directory
    )
    tasks = [('python', 'print(6 * 7, end="")'), ('echo', 'native')]
    from marie.executor.agent import AGENT_ENDPOINT, sandbox_contracts

    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', assets / 'releases')
    if profile['profile'] == 'sandbox-canary':
        tasks.extend(
            [
                (
                    'wasm',
                    json.dumps(
                        {
                            'env': json.dumps(
                                {
                                    'method': 'GET',
                                    'url': 'https://api.example.org/health',
                                }
                            )
                        }
                    ),
                ),
                ('default', 'canary'),
                ('python', 'print(6 * 7, end="")'),
            ]
        )
    deployment = sandbox_contracts.AttemptDeployment.from_config(
        {
            'release': profile['profile'],
            'workloads': sorted({name for name, _ in tasks}),
            'max_input_bytes': 512,
            'max_output_bytes': 512,
            'timeout_seconds': 20,
        }
    )
    assert deployment.runtime.profile_digest == hashlib.sha256(manifest).hexdigest()
    assert deployment.image_digest == profile['rootfs_sha256']
    for workload, task in tasks:
        binding = sandbox_contracts.resolve_binding(
            deployment, AGENT_ENDPOINT, workload, organization_id=uuid4()
        ).model_dump(mode='json')
        boot = Boot.create(binding, str(uuid4()))
        if kernel:
            turn = open_jailed_worker(
                Path(kernel),
                disk,
                assets / 'rootfs',
                hashlib.sha256(boot.attempt.encode()).hexdigest(),
                30,
                logs=tmp_path,
                sandbox_boot=boot.drive(),
            )
        with NamedTemporaryFile(dir=tmp_path) as drive:
            if not kernel:
                drive.write(boot.drive())
                drive.flush()
                turn = runner.open(20, input_image=Path(drive.name))
            with turn as sock:
                key = connect_guest(sock, boot)
                data = json.dumps(
                    {
                        'workload': workload,
                        'task': task,
                        'system_message': 'Run',
                        **(
                            {'model': 'deployment-model'}
                            if workload == 'default'
                            else {}
                        ),
                    }
                ).encode()
                result = result_text(exchange(sock, key, boot, data))
                if workload == 'python':
                    assert result == '42'
                elif workload == 'wasm':
                    [item] = json.loads(result)['items']
                    assert json.loads(item['json'])['body'] == 'ready'
                elif workload == 'default':
                    assert result == 'canary passed'
                else:
                    assert json.loads(result) == {
                        'task': 'native',
                        'system_message': 'Run',
                    }
        assert list(directory.iterdir()) == []
