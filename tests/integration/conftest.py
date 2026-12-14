import os
import time

import pytest


@pytest.fixture()
def docker_image_name():
    return 'jina/replica-exec'


@pytest.fixture()
def docker_image_built(docker_image_name):
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    import docker

    client = docker.from_env()
    client.images.build(
        path=os.path.join(cur_dir, 'replica-exec'), tag=docker_image_name
    )
    client.close()
    yield
    time.sleep(2)
    client = docker.from_env()
    client.containers.prune()


@pytest.fixture
def sandbox_releases(tmp_path, monkeypatch):
    """Install synthetic build outputs outside the deployment YAML."""
    import json
    from pathlib import Path

    from marie.executor.agent import sandbox_contracts
    from marie.executor.agent.sandbox_gce import GCEConfig

    directory = tmp_path / 'releases'
    directory.mkdir()
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', directory)

    config = json.loads(Path('deploy/marie_sandbox/gce/example.json').read_bytes())
    gce = GCEConfig(**config, release_digest='a' * 64)
    (directory / 'example.json').write_text(gce.model_dump_json())
    for name in (
        'sandbox-canary',
        'signed-application-guest',
        'aws-canary',
        'gce-canary',
    ):
        if name == 'aws-canary':
            runtime = dict(
                provider='agentcore',
                runtime_arn='arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/marie_example',
                qualifier='CANARY',
            )
        elif name == 'gce-canary':
            runtime = dict(provider='gce', profile='example', profile_digest=gce.digest)
        else:
            runtime = dict(
                provider='self_hosted', profile=name, profile_digest='e' * 64
            )
        release = sandbox_contracts.Release(
            runtime=runtime,
            image_digest=gce.release_digest,
            workloads=dict.fromkeys(('python', 'default', 'wasm', 'echo'), 'a' * 64),
            packages={
                'marie/document-extraction': 'b' * 64,
                'marie/validator': 'c' * 64,
            },
            box_policy='d' * 64,
        )
        (directory / f'{name}.json').write_text(release.model_dump_json())
    return directory
