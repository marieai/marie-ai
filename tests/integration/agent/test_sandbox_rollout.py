"""Only workers resolve the installed release and workload catalog."""

from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from marie.executor.agent.sandbox_allocation import APPLICATION, snapshot
from marie.executor.agent.sandbox_contracts import AttemptDeployment, resolve_binding

ROOT = Path('deploy/marie_sandbox')


def application(filename: str) -> AttemptDeployment:
    doc = yaml.safe_load((ROOT / filename).read_text())
    executor = doc['with'] if doc['jtype'] == 'Deployment' else doc['executors'][0]
    return AttemptDeployment.from_config(executor['uses']['with']['sandbox'])


@pytest.mark.parametrize('filename', ['flow-canary.yml', 'worker-deployment.yml'])
def test_worker_binds_gateway_organization(
    filename: str, sandbox_releases: Path
) -> None:
    deployment = application(filename)
    assert 'organizations' not in deployment.model_dump()
    for org in (uuid4(), uuid4()):
        binding = resolve_binding(
            deployment, APPLICATION, 'python', organization_id=org
        )
        assert binding.organization_id == org
    with pytest.raises(ValueError):
        resolve_binding(deployment, APPLICATION, 'other', organization_id=uuid4())
    for field in ['organization_id', 'runtime']:
        with pytest.raises(ValueError):
            snapshot(
                {
                    'metadata': {
                        'on': APPLICATION,
                        'op_params': {'task': 'hi', field: 'other'},
                    }
                }
            )


def test_release_is_the_only_source_of_artifact_identities(
    sandbox_releases: Path,
) -> None:
    from marie.executor.agent.sandbox_contracts import (
        AttemptDeployment,
        parse_deployment,
    )

    config = {'release': 'sandbox-canary', 'workloads': ['python']}
    deployment = parse_deployment(config)
    assert isinstance(deployment, AttemptDeployment)
    assert deployment.database_dsn_env is None
    assert [b.selector for b in deployment.bindings] == ['python']
    for invalid in [
        {'release': '../sandbox-canary'},
        {'workloads': ['other']},
        {'workloads': ['python', 'python']},
        {'workloads': []},
        {'runtime': {}},
        {'image_digest': 'a' * 64},
        {'bindings': []},
    ]:
        with pytest.raises(ValueError):
            parse_deployment({**config, **invalid})
    with pytest.raises(FileNotFoundError):
        parse_deployment({**config, 'release': 'missing'})


def test_release_change_prevents_claiming_previous_jobs(sandbox_releases: Path) -> None:
    import json

    org = uuid4()

    def current():
        return resolve_binding(
            application('flow-canary.yml'), APPLICATION, 'python', organization_id=org
        )

    initial = current().digest
    path = sandbox_releases / 'sandbox-canary.json'
    release = json.loads(path.read_text())
    release['workloads']['python'] = '9' * 64
    path.write_text(json.dumps(release))
    assert initial != current().digest
    from marie.executor.agent.sandbox_contracts import load_deployment

    fragment = (
        (ROOT / 'README.md')
        .read_text()
        .split('For extraction, declare')[1]
        .split('```yaml')[1]
        .split('```')[0]
    )
    (program,) = load_deployment(fragment).bindings
    assert [(g.package, g.policy) for g in program.packages] == [
        ('marie/document-extraction', 'direct'),
        ('marie/validator', 'box'),
    ]
    for key in ['box_policy', 'packages']:
        path.write_text(
            json.dumps({**release, key: None if key == 'box_policy' else {}})
        )
        with pytest.raises(ValueError):
            load_deployment(fragment)
