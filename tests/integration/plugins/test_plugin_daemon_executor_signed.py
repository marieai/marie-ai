"""Verify executor requests against the daemon's real signature verifier."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import secrets
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pytest
import yaml
from docarray import DocList
from docarray.documents import TextDoc
from marie.job.common import JobInfo, JobStatus
from marie.plugin_daemon import (
    PluginInvocationSpec,
    build_invocation_envelope,
    sign_envelope,
)
from marie.plugins.embedded import inspect_archive

from marie.executor.extensions.plugin_daemon_executor import MariePluginDaemonExecutor
from marie.job.gateway_job_distributor import GatewayJobDistributor

DAEMON_DIR = Path(__file__).resolve().parents[3] / 'packages' / 'marie-plugin-daemon'


@pytest.fixture(scope='module')
def daemon_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which('go') is None or shutil.which('uv') is None:
        pytest.skip('Go and uv are required for the real daemon test')
    binary = tmp_path_factory.mktemp('signed-plugin-daemon') / 'marie-plugin-daemon'
    subprocess.run(
        ['go', 'build', '-o', str(binary), './cmd/server'],
        cwd=DAEMON_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


@pytest.mark.parametrize('mode', ['sidecar', 'child', 'helm'])
@pytest.mark.timeout(60)
def test_scheduled_executor_invokes_secured_daemon(
    mode: str,
    daemon_binary: Path,
    tmp_path: Path,
    unused_tcp_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action_type = 'tool'
    addr = f'127.0.0.1:{unused_tcp_port}'
    url = f'http://{addr}'
    key_id = 'executor-integration-test'
    secret = secrets.token_urlsafe(32)
    env = {
        **os.environ,
        'MARIE_PLUGIN_DAEMON_URL': url,
        'MARIE_PLUGIN_DAEMON_SIGNING_KEY_ID': key_id,
        'MARIE_PLUGIN_DAEMON_SIGNING_SECRET': secret,
        'MARIE_PLUGIN_DAEMON_DEV_INSECURE': 'false',
        'MARIE_PLUGIN_STORAGE_ROOT': str(tmp_path / 'storage'),
        'MARIE_PLUGIN_DAEMON_LOG_LEVEL': 'ERROR',
    }
    daemon = None
    executor = None
    try:
        if mode in ('sidecar', 'helm'):
            daemon = subprocess.Popen([str(daemon_binary), '--addr', addr], env=env)
            if mode == 'helm':
                chart = DAEMON_DIR.parents[1] / 'deploy/helm/charts/marie'
                values = tmp_path / 'executor.yaml'
                values.write_text(
                    yaml.safe_dump(
                        {
                            'executor': {
                                'pools': [
                                    {
                                        'name': 'plugins',
                                        'enabled': True,
                                        'replicas': 1,
                                        'configFile': '/etc/marie/plugin-executor.yml',
                                        'pluginRuntime': {
                                            'serviceName': 'scheduled-plugins',
                                            'signingSecret': 'execution-signing',
                                        },
                                        'resources': {},
                                    }
                                ]
                            }
                        }
                    )
                )
                output = subprocess.run(
                    [
                        'helm',
                        'template',
                        'proof',
                        str(chart),
                        '--namespace',
                        'child-proof',
                        '-f',
                        str(values),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=20,
                )
                worker = next(
                    doc
                    for doc in yaml.safe_load_all(output.stdout)
                    if doc
                    and doc['kind'] == 'Deployment'
                    and doc['metadata'].get('labels', {}).get('marie.ai/pool')
                    == 'plugins'
                )
                fixture_secret = {'key-id': key_id, 'secret': secret}
                client_env = {}
                for entry in worker['spec']['template']['spec']['containers'][0]['env']:
                    if not entry['name'].startswith('MARIE_PLUGIN_DAEMON_'):
                        continue
                    if 'value' in entry:
                        client_env[entry['name']] = entry['value']
                    else:
                        ref = entry['valueFrom']['secretKeyRef']
                        assert ref['name'] == 'execution-signing'
                        client_env[entry['name']] = fixture_secret[ref['key']]
                assert (
                    client_env['MARIE_PLUGIN_DAEMON_URL']
                    == 'http://scheduled-plugins.child-proof.svc:8099'
                )
                # Replace only cluster transport; signing references come from the real chart.
                client_env['MARIE_PLUGIN_DAEMON_URL'] = url
                executor = MariePluginDaemonExecutor(start=False, env=client_env)
            else:
                monkeypatch.setenv('MARIE_PLUGIN_DAEMON_SIGNING_KEY_ID', key_id)
                monkeypatch.setenv('MARIE_PLUGIN_DAEMON_SIGNING_SECRET', secret)
                executor = MariePluginDaemonExecutor(daemon_url=url, start=False)
        else:
            monkeypatch.setenv('MARIE_PLUGIN_DAEMON_SIGNING_KEY_ID', 'parent-key')
            monkeypatch.setenv(
                'MARIE_PLUGIN_DAEMON_SIGNING_SECRET', secrets.token_urlsafe(32)
            )
            del env['MARIE_PLUGIN_DAEMON_URL']
            executor = MariePluginDaemonExecutor(
                daemon_bin=str(daemon_binary), daemon_addr=addr, env=env
            )

        deadline = time.monotonic() + 5
        while True:
            try:
                with urlopen(f'{url}/health', timeout=0.2):
                    break
            except (OSError, URLError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

        archive = tmp_path / 'plugin.zip'
        with zipfile.ZipFile(archive, 'w') as package:
            for name in ('marie-extension.yaml', 'main.py', 'requirements.txt'):
                package.write(DAEMON_DIR / 'testdata' / 'fixture-plugin' / name, name)
        package_ref, digest = inspect_archive(str(archive))
        spec = PluginInvocationSpec(
            action_type=action_type,
            action_id=f'{action_type}s/echo',
            install_id='fixture-install',
            package_ref=package_ref,
            package_digest=digest,
            package_id='fixture-package',
        )
        install_envelope = sign_envelope(
            build_invocation_envelope(
                spec,
                payload={},
                organization_id='test-org',
                workspace_id='test-ws',
            ),
            key_id=key_id,
            secret=secret,
        )
        request = Request(
            f'{url}/v1/plugins/install',
            data=archive.read_bytes(),
            headers={'X-Marie-Envelope': json.dumps(install_envelope)},
        )
        with urlopen(request, timeout=20) as response:
            assert response.status == 200

        source = tmp_path / 'source.json'
        source.write_text('{}')
        job = JobInfo(
            status=JobStatus.PENDING,
            entrypoint='plugin_daemon_executor://execute',
            metadata={
                'metadata': {
                    'uri': source.as_uri(),
                    'op_params': {
                        'plugin': {
                            **(
                                {'tool_ref': 'echo'}
                                if action_type == 'tool'
                                else {
                                    'action_type': 'datasource',
                                    'action_id': 'datasources/echo',
                                }
                            ),
                            'install_id': 'fixture-install',
                            'package_ref': package_ref,
                            'package_digest': digest,
                            'package_id': 'fixture-package',
                        },
                        'organization_id': 'test-org',
                        'workspace_id': 'test-ws',
                        'source_id': 'test-source',
                        'url': 'https://example.com/signed?name=caf\u00e9&limit=2',
                    },
                }
            },
        )
        parameters, _ = asyncio.run(
            GatewayJobDistributor()._build_payload('signed-job', job)
        )
        docs = asyncio.run(
            executor.invoke_plugin(DocList[TextDoc]([]), parameters=parameters)
        )
        frames = [json.loads(doc.text) for doc in docs]
        assert [frame['type'] for frame in frames] == ['stream', 'end'], frames
        assert (
            frames[0]['data']['echo']['url']
            == 'https://example.com/signed?name=caf\u00e9&limit=2'
        )
        assert frames[0]['requestId'] == 'signed-job'

        wrong_version = copy.deepcopy(parameters)
        wrong_version['payload']['op_params']['plugin']['package_digest'] = (
            'sha256:' + '0' * 64
        )
        docs = asyncio.run(
            executor.invoke_plugin(DocList[TextDoc]([]), parameters=wrong_version)
        )
        assert len(docs) == 1
        assert json.loads(docs[0].text)['error']['message'] == (
            'daemon invoke returned HTTP 409'
        )

        wrong_key = MariePluginDaemonExecutor(
            daemon_url=url,
            start=False,
            env={
                **env,
                'MARIE_PLUGIN_DAEMON_SIGNING_SECRET': secrets.token_urlsafe(32),
            },
        )
        try:
            docs = asyncio.run(
                wrong_key.invoke_plugin(DocList[TextDoc]([]), parameters=parameters)
            )
            assert (
                json.loads(docs[0].text)['error']['message']
                == 'daemon invoke returned HTTP 401'
            )
        finally:
            wrong_key.shutdown()
    finally:
        if executor is not None:
            executor.shutdown()
        if daemon is not None:
            daemon.terminate()
            try:
                daemon.wait(timeout=15)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=5)


@pytest.mark.skipif(
    not os.environ.get('MARIE_PLUGIN_TEST_PORT'),
    reason='Requires empty disposable PostgreSQL',
)
async def test_organization_tool_rechecks_saved_job(
    daemon_binary: Path,
    tmp_path: Path,
    unused_tcp_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hashlib import sha256
    from uuid import uuid4

    from marie.constants import DEFAULT_TENANT_UUID

    db_config = dict(
        hostname='127.0.0.1',
        port=int(os.environ['MARIE_PLUGIN_TEST_PORT']),
        database='postgres',
        username='postgres',
        password='',
        enabled=False,
    )
    addr = f'127.0.0.1:{unused_tcp_port}'
    url = f'http://{addr}'
    secret = secrets.token_urlsafe(32)
    env = {
        **os.environ,
        'MARIE_DEFAULT_MOUNT': str(tmp_path),
        'MARIE_EXTENSION_PACKAGE_STORE': '',
        'MARIE_PLUGIN_STORAGE_ROOT': str(tmp_path),
        'MARIE_PLUGIN_DAEMON_SIGNING_KEY_ID': 'test',
        'MARIE_PLUGIN_DAEMON_SIGNING_SECRET': secret,
        'MARIE_PLUGIN_DAEMON_DEV_INSECURE': 'false',
    }
    executor = MariePluginDaemonExecutor(
        daemon_url=url, start=False, env=env, storage={'psql': db_config}
    )
    pool = await executor._plugin_pool()
    daemon = subprocess.Popen([str(daemon_binary), '--addr', addr], env=env)
    try:
        deadline = time.monotonic() + 5
        while True:
            try:
                with urlopen(f'{url}/health', timeout=0.2):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(0.05)
        await pool.execute("""CREATE SCHEMA marie_scheduler; CREATE SCHEMA marie_runtime;
        CREATE TABLE marie_scheduler.job(id uuid, organization_id uuid, data jsonb, state text,
            run_attempt_id uuid, run_owner text, run_lease_expires_at timestamptz);
        CREATE TABLE marie_runtime.organization_extension_tools(organization_id uuid,install_id uuid,
            package_id uuid,package_ref text,source_digest text,trust_level text,provider_id uuid,
            provider_ref text,tool_ref text);
        CREATE TABLE marie_runtime.extension_credential_requirements(id uuid,provider_id uuid,name text,required boolean);
        CREATE TABLE marie_runtime.extension_credential_bindings(id uuid,requirement_id uuid,organization_id uuid,
            install_id uuid,status text,workspace_id uuid,owner_type text,secret_ref text);""")
        archive = tmp_path / 'echo.zip'
        with zipfile.ZipFile(archive, 'w') as package:
            for name in ('marie-extension.yaml', 'main.py', 'requirements.txt'):
                package.write(DAEMON_DIR / 'testdata' / 'fixture-plugin' / name, name)
        ref, digest = inspect_archive(str(archive))
        source = sha256(archive.read_bytes()).hexdigest()
        provider, package_id, requirement = uuid4(), uuid4(), uuid4()
        await pool.execute(
            "INSERT INTO marie_runtime.extension_credential_requirements VALUES ($1,$2,'token',true)",
            requirement,
            provider,
        )

        async def invoke(parameters: dict) -> dict:
            docs = await executor.invoke_plugin(
                DocList[TextDoc]([]), parameters=parameters
            )
            return json.loads(docs[0].text)

        jobs = []
        for label in ('A', 'B'):
            org, install, job, attempt = uuid4(), uuid4(), uuid4(), uuid4()
            root = (
                tmp_path / 'organizations' / str(org) / DEFAULT_TENANT_UUID / 'plugins'
            )
            # B uses the shared package with its own install, credentials and runtime.
            packages = (
                root / 'packages'
                if label == 'A'
                else (
                    tmp_path
                    / 'organizations'
                    / DEFAULT_TENANT_UUID
                    / DEFAULT_TENANT_UUID
                    / 'plugins'
                    / 'packages'
                )
            )
            packages.mkdir(parents=True)
            shutil.copyfile(archive, packages / f'{source}.zip')
            monkeypatch.setenv(f'PLUGIN_TEST_{label}', f'private-token-{label}')
            await pool.execute(
                """INSERT INTO marie_runtime.organization_extension_tools
                VALUES ($1,$2,$3,$4,$5,'local_development',$6,'provider/test','tools/echo')""",
                org,
                install,
                package_id,
                ref,
                source,
                provider,
            )
            await pool.execute(
                """INSERT INTO marie_runtime.extension_credential_bindings
                VALUES ($1,$2,$3,$4,'active',NULL,'organization',$5)""",
                uuid4(),
                requirement,
                org,
                install,
                f'env:PLUGIN_TEST_{label}',
            )
            plugin = dict(
                install_id=str(install),
                package_id=str(package_id),
                provider_id=str(provider),
                package_ref=ref,
                package_digest=digest,
                tool_ref='tools/echo',
            )
            metadata = dict(
                on='plugin_daemon_executor://execute',
                op_params=dict(plugin=plugin, query=label),
            )
            await pool.execute(
                """INSERT INTO marie_scheduler.job VALUES
                    ($1,$2,$3::jsonb,'active',$4,'worker',now()+interval '5 minutes')""",
                job,
                org,
                json.dumps({'metadata': metadata}),
                attempt,
            )
            info = JobInfo(
                status=JobStatus.PENDING,
                entrypoint=metadata['on'],
                metadata=dict(
                    metadata=metadata, run_owner='worker', run_attempt_id=str(attempt)
                ),
            )
            params, _ = await GatewayJobDistributor()._build_payload(str(job), info)
            jobs.append(params)
            spec = PluginInvocationSpec(
                action_type='tool', action_id='tools/echo', **plugin
            )
            envelope = sign_envelope(
                build_invocation_envelope(
                    spec,
                    payload={},
                    organization_id=str(org),
                    workspace_id=DEFAULT_TENANT_UUID,
                ),
                key_id='test',
                secret=secret,
            )
            with urlopen(
                Request(
                    f'{url}/v1/plugins/install',
                    data=archive.read_bytes(),
                    headers={'X-Marie-Envelope': json.dumps(envelope)},
                ),
                timeout=20,
            ) as response:
                assert response.status == 200
            assert (root / 'runtime' / f'{ref}.json').is_file()
            frame = await invoke(params)
            assert frame['type'] == 'stream', frame
            assert frame['data']['echo']['tool_parameters'] == {'query': label}
            assert frame['data']['echo']['credentials'] == {'token': '[REDACTED]'}

        a, b = jobs
        for change in (
            {'organization_id': str(org)},
            {'run_attempt_id': str(uuid4())},
            {'payload': b['payload']},
        ):
            assert (await invoke({**a, **change}))['error'][
                'code'
            ] == 'tool_unavailable'
        forged = copy.deepcopy(a)
        forged['payload']['op_params']['credential_requirements'] = [
            {'name': 'token', 'secret_ref': 'env:PLUGIN_TEST_B'}
        ]
        assert (await invoke(forged))['error']['code'] == 'tool_unavailable'
        await pool.execute(
            "UPDATE marie_runtime.extension_credential_bindings SET status='revoked' WHERE organization_id=$1",
            org,
        )
        assert (await invoke(b))['error']['code'] == 'tool_unavailable'
        assert (await invoke(a))['type'] == 'stream'
        await pool.execute(
            "UPDATE marie_scheduler.job SET run_lease_expires_at=now() WHERE id=$1",
            a['job_id'],
        )
        assert (await invoke(a))['error']['code'] == 'tool_unavailable'
        await pool.execute(
            "UPDATE marie_scheduler.job SET run_lease_expires_at=now()+interval '5 minutes' WHERE id=$1",
            a['job_id'],
        )
        await pool.execute('DELETE FROM marie_runtime.organization_extension_tools')
        assert (await invoke(a))['error']['code'] == 'tool_unavailable'
    finally:
        executor.shutdown()
        daemon.terminate()
        daemon.wait(timeout=10)
        await pool.close()
