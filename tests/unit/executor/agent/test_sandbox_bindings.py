"""Offline deployment and attempt contracts for scheduled sandbox work."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import yaml
from marie.executor.agent.config import AgentConfig
from pydantic import ValidationError

from deploy.marie_sandbox.protocol import MAX_TEXT_BYTES, invocation, result_text
from marie.executor.agent.sandbox_contracts import (
    Claim,
    ClaimInput,
    derive_handle,
    load_deployment,
    parse_deployment,
    resolve_binding,
)

FIXTURES = Path(__file__).resolve().parents[4] / 'tests/fixtures/sandbox'
ORG = UUID(int=1)
APP = 'agent_executor://agent/execute'
EXTRACT = 'extract_t://document/extract'
ENTRY = 'marie/document-extraction:extract'


def test_binding_is_deployment_owned() -> None:
    request = {'workload': 'python', 'task': 'print(42)', 'system_message': 'Run'}
    assert invocation(json.dumps(request).encode()) == request
    for key in ('provider', 'policy', 'package_path', 'command', 'socket'):
        with pytest.raises(ValueError):
            invocation(json.dumps({**request, key: 'override'}).encode())
    for raw in (
        b'{"workload":"python","workload":"echo","task":"x","system_message":"x"}',
        json.dumps(request).encode('utf-16'),
        b'{"workload":"python","task":"\xff","system_message":"x"}',
    ):
        with pytest.raises(ValueError):
            invocation(raw)


def test_bounded_text_result() -> None:
    text = 'é' * (MAX_TEXT_BYTES // 2)
    assert result_text(json.dumps({'text': text}).encode()) == text
    with pytest.raises(ValueError):
        result_text(json.dumps({'text': text + 'x'}).encode())
    with pytest.raises(ValueError):
        result_text(b'{"text":"first","text":"last"}')


def config(name: str = 'plugins') -> dict:
    return yaml.safe_load((FIXTURES / f'{name}.yml').read_text())['sandbox']


@pytest.mark.parametrize('name', ['plugins', 'application'])
def test_deployment_round_trip_without_enabling_workers(name: str) -> None:
    deployment = load_deployment((FIXTURES / f'{name}.yml').read_text())
    encoded = yaml.safe_dump(deployment.model_dump(mode='json', exclude_none=True))
    assert parse_deployment(yaml.safe_load(encoded)) == deployment
    assert AgentConfig(sandbox=config(name)).sandbox == config(name)
    with pytest.raises(ValidationError):
        parse_deployment({**config(name), 'firecracker': {}})
    with pytest.raises(ValidationError):
        deployment.timeout_seconds = 12


def test_socket_migration_is_explicit() -> None:
    legacy = {
        'database_dsn_env': 'DB',
        'runtime': {'provider': 'self_hosted', 'socket': '/run/legacy.sock'},
    }
    with pytest.raises(ValidationError):
        parse_deployment(legacy)
    with pytest.raises(ValidationError, match='profile'):
        parse_deployment({**legacy, 'runtime': {'provider': 'self_hosted'}})
    migrated = config()
    assert 'isolation' not in parse_deployment(migrated).model_dump()
    migrated['runtime']['socket'] = '/run/legacy.sock'
    with pytest.raises(ValidationError, match='socket'):
        parse_deployment(migrated)


def test_sandbox_has_no_isolation_selector() -> None:
    from marie.executor.agent.sandbox_contracts import AttemptDeployment

    assert 'isolation' not in AttemptDeployment.model_json_schema()['properties']
    with pytest.raises(ValidationError, match='isolation'):
        parse_deployment({**config(), 'isolation': 'anything'})


def test_application_is_bound_to_the_installed_profile() -> None:
    deployment = parse_deployment(config('application'))
    binding = resolve_binding(deployment, APP, 'python', organization_id=ORG)
    assert binding.target.policy == 'box'
    binding.verify_application(binding.image_digest, binding.target.profile_digest)
    with pytest.raises(ValueError):
        binding.verify_application('0' * 64, binding.target.profile_digest)
    with pytest.raises(ValueError):
        binding.verify_application(binding.image_digest, '0' * 64)
    with pytest.raises(ValueError):
        resolve_binding(deployment, APP, 'uninstalled', organization_id=ORG)
    with pytest.raises(ValueError):
        resolve_binding(deployment, EXTRACT, 'python', organization_id=ORG)
    with pytest.raises(ValueError):
        binding.authorize_plugin(
            'marie/document-extraction',
            'extract',
            '1' * 64,
            image_digest=binding.image_digest,
        )
    for key in ('provider', 'policy', 'package_path', 'command', 'socket'):
        data = config('application')
        data['bindings'][0][key] = 'direct'
        with pytest.raises(ValueError):
            parse_deployment(data)


def test_one_binding_two_packages() -> None:
    binding = resolve_binding(
        parse_deployment(config()), EXTRACT, ENTRY, organization_id=ORG
    )
    # Compatibility with signed grants issued for the checked-in fixture.
    assert (
        binding.digest
        == '153c855622b4dc0b7ce5f21bd89364702532c5a670d24f4e19d0490b1a3166a3'
    )
    first, second = binding.target.packages
    for action in ('capabilities', 'extract'):
        grant = binding.authorize_plugin(
            first.package, action, first.digest, image_digest=binding.image_digest
        )
        assert grant.policy == 'direct'
    grant = binding.authorize_plugin(
        second.package,
        'validate',
        second.digest,
        second.policy_digest,
        image_digest=binding.image_digest,
    )
    assert grant.policy == 'box'
    for package, action, digest, policy in [
        (first.package, 'validate', first.digest, None),
        ('marie/other', 'validate', second.digest, second.policy_digest),
        (second.package, 'validate', first.digest, second.policy_digest),
        (second.package, 'validate', second.digest, None),
        (second.package, 'validate', second.digest, '0' * 64),
    ]:
        with pytest.raises(ValueError):
            binding.authorize_plugin(
                package, action, digest, policy, image_digest=binding.image_digest
            )
    with pytest.raises(ValidationError):
        second.policy = 'direct'
    with pytest.raises(ValueError):
        resolve_binding(
            parse_deployment(config()),
            EXTRACT,
            'marie/validator:validate',
            organization_id=ORG,
        )
    changed = config()
    changed['bindings'][0]['packages'][1]['actions'].append('inspect')
    assert (
        resolve_binding(
            parse_deployment(changed), EXTRACT, ENTRY, organization_id=ORG
        ).digest
        != binding.digest
    )


@pytest.mark.parametrize(
    'route',
    [
        '/default',
        'extract_t://default',
        'agent_executor://agent/run',
        'extract_t://document/extract-direct',
        'extract_t://document/extract-fixed',
        'agent_executor://agent/execute',
        'extract_t://document/extract?override=1',
    ],
)
def test_route_must_be_explicit(route: str) -> None:
    with pytest.raises(ValueError):
        resolve_binding(parse_deployment(config()), route, ENTRY, organization_id=ORG)


def test_invalid_catalog_is_rejected() -> None:
    def invalid_examples() -> Iterator[dict]:
        for key in ('max_input_bytes', 'max_output_bytes', 'image_digest'):
            data = config()
            del data[key]
            yield data
        for bad in ('', 'not-a-sha', 'a' * 63):
            yield {**config(), 'image_digest': bad}
        for provider in ('gce', 'other'):
            yield {**config(), 'runtime': {'provider': provider, 'profile': 'test'}}
        for timeout in (0, 301):
            yield {**config(), 'timeout_seconds': timeout}
        data = config()
        data['bindings'] *= 2
        yield data
        data = config()
        data['bindings'][0]['packages'][0]['actions'] = ['capabilities']
        yield data
        data = config()
        data['bindings'][0]['packages'][1].pop('policy_digest')
        yield data
        data = config()
        data['bindings'][0]['packages'][1]['policy'] = 'direct'
        yield data
        data = config()
        packages = data['bindings'][0]['packages']
        packages.append({**packages[1], 'package': packages[0]['package']})
        yield data

    for invalid in invalid_examples():
        with pytest.raises(ValidationError):
            parse_deployment(invalid)


def test_claim_identity_and_stable_handles() -> None:
    claim_input = ClaimInput(
        job_id=uuid4(),
        run_attempt_id=uuid4(),
        run_owner='owner',
        organization_id=ORG,
        route=EXTRACT,
        dispatch_epoch=1,
        host_id='node-1',
        worker_incarnation=uuid4(),
        input_digest='a' * 64,
    )
    for invalid in (
        {'organization_id': UUID(int=0)},
        {'tenant_id': uuid4()},
        {'workspace_id': uuid4()},
        {'dispatch_epoch': -1},
        {'run_owner': ' padded '},
    ):
        with pytest.raises(ValidationError):
            ClaimInput(**{**claim_input.model_dump(), **invalid})
    binding = resolve_binding(
        parse_deployment(config()), EXTRACT, ENTRY, organization_id=ORG
    )
    claim = Claim.bind(claim_input, binding)
    assert claim.binding_digest == binding.digest
    assert claim.handle == derive_handle(claim_input, binding)
    assert claim.handle.provider == 'self_hosted'
    app = resolve_binding(
        parse_deployment(config('application')), APP, 'python', organization_id=ORG
    )
    with pytest.raises(ValueError):
        Claim.bind(claim_input, app)
    aws_input = ClaimInput(**{**claim_input.model_dump(), 'route': APP})
    aws = derive_handle(aws_input, app)
    assert aws.provider == 'agentcore'
    assert aws.attempt_id == aws_input.run_attempt_id
    assert aws.target == app.runtime.runtime_arn
    assert aws.qualifier == app.runtime.qualifier


def test_handle_is_pure() -> None:
    snippet = """
import sys, yaml
from uuid import UUID
from marie.executor.agent.sandbox_contracts import (
    ClaimInput, derive_handle, gce_request_ids, parse_deployment, resolve_binding
)
binding = resolve_binding(parse_deployment(yaml.safe_load(sys.stdin)['sandbox']),
                          'extract_t://document/extract', 'marie/document-extraction:extract', organization_id=UUID(int=1))
uid = UUID(int=1)
claim = ClaimInput(job_id=uid, run_attempt_id=uid, run_owner='worker',
    organization_id=uid, dispatch_epoch=1, host_id='node-1', worker_incarnation=uid,
    input_digest='b'*64, route='extract_t://document/extract')
assert 'marie.executor.agent.box_runtime' not in sys.modules
assert 'marie.executor.agent.sandbox_worker' not in sys.modules
print(derive_handle(claim, binding).model_dump_json())
print(binding.digest)
print(*gce_request_ids(uid))
"""

    def run() -> str:
        return subprocess.check_output(
            [sys.executable, '-c', snippet],
            text=True,
            input=(FIXTURES / 'plugins.yml').read_text(),
        )

    first = run()
    assert first == run()
    insert, delete = map(UUID, first.splitlines()[-1].split())
    assert insert.int and delete.int and insert != delete


@pytest.mark.parametrize('name', ['../python', ' python', 'x/python', 'Apython'])
def test_reject_noncanonical_workload(name: str) -> None:
    data = config('application')
    data['bindings'][0]['workload'] = name
    with pytest.raises(ValidationError):
        parse_deployment(data)


def test_extraction_does_not_ignore_sandbox() -> None:
    # Exercise the real constructor without importing the GPU stack in this suite.
    probe = """
import sys
from unittest.mock import MagicMock, patch
from marie.executor.marie_executor import MarieExecutor
import yaml

for name in ('torch', 'marie.boxes', 'marie.models.utils', 'marie.ocr', 'marie.pipe'):
    sys.modules[name] = MagicMock()
from marie.executor.text.text_extraction_executor import TextExtractionExecutor

with patch.object(MarieExecutor, '__init__', side_effect=AssertionError('host init')):
    try:
        TextExtractionExecutor(sandbox=yaml.safe_load(sys.stdin)['sandbox'])
    except ValueError as exc:
        assert 'sandbox' in str(exc)
    else:
        raise AssertionError('Expected offline configuration rejection')
"""
    subprocess.run(
        [sys.executable, '-c', probe],
        check=True,
        text=True,
        input=(FIXTURES / 'plugins.yml').read_text(),
    )


def test_reject_oversize_wire_payload() -> None:
    from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES

    with pytest.raises(ValueError):
        result_text(b' ' * MAX_WIRE_BYTES + b'{"text":"ok"}')


def test_deeply_nested_wire_payload_is_rejected() -> None:
    for decode in (invocation, result_text):
        with pytest.raises(ValueError):
            decode(b'[' * 100_000)


def test_duplicate_yaml_key_is_rejected() -> None:

    source = (FIXTURES / 'plugins.yml').read_text()
    duplicate = source.replace(
        '          digest:', '          digest: wrong\n          digest:', 1
    )
    with pytest.raises(ValueError, match='Duplicate'):
        load_deployment(duplicate)
    with pytest.raises(ValueError, match='firecracker'):
        load_deployment(source + 'firecracker: {}\n')


def test_plugin_route_rejects_a_different_granted_action() -> None:
    data = config()
    entry = 'marie/validator:validate'
    data['bindings'][0]['entry'] = entry
    deployment = parse_deployment(data)
    with pytest.raises(ValueError, match='Plugin entry'):
        resolve_binding(deployment, EXTRACT, entry, organization_id=ORG)


def test_plugin_requires_installed_image() -> None:
    binding = resolve_binding(
        parse_deployment(config()), EXTRACT, ENTRY, organization_id=ORG
    )
    grant = binding.target.packages[0]
    with pytest.raises(ValueError):
        binding.authorize_plugin(
            grant.package, 'extract', grant.digest, image_digest='0' * 64
        )


def test_claim_outside_organization_scope_is_rejected() -> None:
    deployment = parse_deployment(config())
    organization = uuid4()
    binding = resolve_binding(deployment, EXTRACT, ENTRY, organization_id=organization)
    other = resolve_binding(deployment, EXTRACT, ENTRY, organization_id=uuid4())
    assert other.digest != binding.digest
    claim_input = ClaimInput(
        job_id=uuid4(),
        run_attempt_id=uuid4(),
        run_owner='owner',
        organization_id=organization,
        route=EXTRACT,
        dispatch_epoch=1,
        host_id='host-1',
        worker_incarnation=uuid4(),
        input_digest='a' * 64,
    )
    with pytest.raises(ValueError, match='organization'):
        Claim.bind(claim_input, other)


def test_profile_requires_a_digest_and_timeout_is_numeric() -> None:
    deployment = config()
    deployment['runtime'].pop('profile_digest', None)
    with pytest.raises(ValidationError):
        parse_deployment(deployment)
    with pytest.raises(ValidationError):
        parse_deployment({**config(), 'timeout_seconds': True})


def test_build_measures_installed_packages_and_policies(tmp_path: Path) -> None:
    import hashlib
    import zipfile

    from deploy.marie_sandbox.release import inventory
    from marie.plugins.embedded import inspect_archive

    runtime = config()['runtime']
    catalog = tmp_path / 'marie/plugins'
    catalog.mkdir(parents=True)
    archive = catalog / 'package.zip'
    with zipfile.ZipFile(archive, 'w') as package:
        package.writestr('marie-extension.yaml', 'metadata: {id: ext.marie.validator}')
    with pytest.raises(ValueError, match='mismatched'):
        inventory(tmp_path, runtime, 'a' * 64)
    digest = inspect_archive(str(archive))[1].split(':')[1]
    archive.rename(catalog / (digest + '.zip'))
    policy = hashlib.sha256(b'policy').hexdigest()
    path = catalog / (policy + '.toml')
    path.write_bytes(b'policy')
    release = inventory(tmp_path, runtime, 'a' * 64)
    assert release.packages == {'marie/validator': digest}
    assert release.box_policy == policy
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='policy'):
        inventory(tmp_path, runtime, 'a' * 64)


@pytest.mark.parametrize('provider', ['agentcore', 'gce'])
def test_cloud_build_resolves_image_and_profiles(
    tmp_path: Path, monkeypatch, provider: str
) -> None:
    from marie.executor.agent.sandbox_gce import GCEConfig

    from deploy.marie_sandbox import release
    from marie.executor.agent import sandbox_contracts

    root = Path('deploy/marie_sandbox')
    output = tmp_path / 'canary.json'
    args = ['release', str(output), '--image', 'marie:test']
    if provider == 'gce':
        args.extend(['--gce', str(root / 'gce/example.json')])
        fragment = root / 'gce/canary.yml'
    else:
        args.extend(
            [
                '--agentcore',
                config('application')['runtime']['runtime_arn'],
                '--qualifier',
                'TEST',
            ]
        )
        fragment = root / 'aws-canary.yml'

    def docker(*cmd: str) -> str:
        if cmd[0] == 'image':
            return (
                json.dumps(['example@sha256:' + 'e' * 64])
                if 'RepoDigests' in cmd[-1]
                else 'sha256:' + 'f' * 64 + ' arm64'
            )
        if cmd[0] == 'cp':
            profile = Path(cmd[-1]) / 'opt/workloads/python'
            profile.mkdir(parents=True)
            (profile / 'box.toml').write_text('test')
        return 'container'

    monkeypatch.setattr(release, '_docker', docker)
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', tmp_path)
    release.main()
    data = yaml.safe_load(fragment.read_text())['sandbox']
    data['release'] = 'canary'
    worker = parse_deployment(data)
    assert worker.runtime.provider == provider
    if provider == 'gce':
        profile = GCEConfig.model_validate_json(
            output.with_suffix('.gce.json').read_bytes()
        )
        assert worker.runtime.profile_digest == profile.digest
        assert worker.image_digest == profile.release_digest == 'f' * 64
    else:
        assert worker.image_digest == 'e' * 64
        assert worker.runtime.qualifier == 'TEST'
