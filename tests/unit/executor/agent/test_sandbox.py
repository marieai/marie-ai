from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import boto3
import httpx
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from deploy.marie_sandbox.service import agentcore_app, create_app, self_hosted_app
from marie.executor.agent.box_runtime import AgentCoreRuntime
from marie.executor.agent.config import AgentConfig, AgentCoreBox
from marie.serve.executors import __dry_run_endpoint__
from pydantic import ValidationError

from deploy.marie_sandbox.protocol import MAX_TEXT_BYTES, invocation
from marie.executor.agent import AgentExecutor


def test_continuation_counts_towards_the_application_limit() -> None:
    request = dict(
        workload='default', task='é', session='null', system_message='system'
    )
    payload = json.dumps(request).encode()
    assert invocation(payload, max_input_bytes=6) == request
    with pytest.raises(ValueError, match='input limit'):
        invocation(payload, max_input_bytes=5)
    with pytest.raises(ValueError, match='Only the Marie agent'):
        invocation(json.dumps({**request, 'workload': 'python'}).encode())


def test_box_worker_registration(tmp_path: Path, monkeypatch) -> None:
    import yaml

    from tests.unit.executor.agent.test_sandbox_bindings import FIXTURES

    config = AgentConfig(sandbox=yaml.safe_load((FIXTURES / 'application.yml').read_text())['sandbox'])
    monkeypatch.setenv('MARIE_FIRECRACKER_NODE', 'test-node')
    path = tmp_path / 'agent.yaml'
    config.to_yaml(path)
    assert AgentConfig(strands_box=config.sandbox).sandbox == config.sandbox
    for worker in (
        AgentExecutor.from_config(config),
        AgentExecutor(config_path=str(path)),
        AgentExecutor(strands_box=config.sandbox),
    ):
        assert set(worker.requests) == {
            '/agent/execute',
            '/status',
            __dry_run_endpoint__,
        }
    with pytest.raises(ValueError, match='sandbox.release'):
        AgentExecutor(sandbox=config.sandbox, firecracker={})
    with pytest.raises(ValueError, match='Marie Sandbox'):
        AgentExecutor(
            sandbox=config.sandbox, requests={'/agent/execute': 'chat_endpoint'}
        )
    with pytest.raises(ValidationError):
        AgentConfig(
            sandbox={
                'database_dsn_env': 'DB',
                'runtime': {'provider': 'self_hosted', 'socket': 'relative'},
            }
        )


@pytest.mark.parametrize(
    'filename', ['worker-deployment.yml', 'repository-agent-deployment.yml']
)
def test_standalone_sandbox_deployment_has_one_worker(filename: str) -> None:
    from marie.orchestrate.deployments import Deployment

    deployment = Deployment.load_config(
        str(
            Path(__file__).resolve().parents[4]
            / 'deploy/marie_sandbox'
            / filename
        )
    )
    (worker,) = deployment.all_args
    assert worker.runtime_cls == 'WorkerRuntime'
    assert deployment.args.name == 'agent_executor'


@pytest.fixture
def runtime(tmp_path: Path):
    # A subprocess fixture exercises pipes, termination and limits on hosts without user namespaces.
    tool = tmp_path / 'test-box'
    tool.write_text(
        f'#!{sys.executable}\n'
        + """
import json, os, sys, time
from pathlib import Path
import tomllib
assert sys.argv[1:3] == ['run', '--config']
profile = tomllib.loads(Path(sys.argv[3]).read_text())
task = json.load(sys.stdin)['task']
if task == 'wait':
    Path(profile['marker']).write_text(str(os.getpid()))
    time.sleep(30)
elif task.startswith('hold-'):
    marker = Path(profile['marker']).parent
    (marker / task).write_text(str(os.getpid()))
    while not (marker / 'release').is_file():
        time.sleep(0.01)
    print(profile['agent']['workspace'])
elif task == 'json-result':
    print(json.dumps({'value': 'é' * 32768}, ensure_ascii=False))
elif task == 'overflow':
    print('x' * 100000)
elif task == 'fail':
    print('private diagnostic', file=sys.stderr)
    sys.exit(42)
else:
    print(task)
"""
    )
    tool.chmod(0o700)
    folder = tmp_path / 'profiles' / 'test'
    folder.mkdir(parents=True)
    marker = tmp_path / 'pid'
    (folder / 'box.toml').write_text(
        'box_dir = "{{run_dir}}/state"\nmarker = '
        + json.dumps(str(marker))
        + '\n[agent]\nworkspace = "{{run_dir}}/workspace"\n'
    )
    return create_app(tool, folder.parent, timeout=1), marker


@pytest.mark.parametrize('name', ['parcel-review', 'invoice'])
def test_admitted_structured_output(runtime, monkeypatch, name: str) -> None:
    from deploy.marie_sandbox import guest
    from deploy.marie_sandbox.protocol import application_result, wire_limit
    from marie.executor.agent import AGENT_ENDPOINT, sandbox_contracts

    _, marker = runtime
    root = marker.parent
    profiles = root / 'profiles'
    profile = profiles / name / 'box.toml'
    profile.parent.mkdir()
    profile.write_bytes((profiles / 'test/box.toml').read_bytes())
    profile_digest = hashlib.sha256(profile.read_bytes()).hexdigest()
    release = sandbox_contracts.Release(
        runtime={
            'provider': 'self_hosted',
            'profile': 'test',
            'profile_digest': 'a' * 64,
        },
        image_digest='b' * 64,
        workloads={name: profile_digest, 'test': profile_digest},
        packages={},
    )
    (root / 'test.json').write_text(release.model_dump_json())
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', root)
    monkeypatch.setattr(guest, 'BINARY', root / 'test-box')
    monkeypatch.setattr(guest, 'PROFILES', profiles)
    entry = name if name == 'invoice' else {'workload': name, 'output_format': 'json'}
    deployment = sandbox_contracts.AttemptDeployment.from_config(
        dict(release='test', workloads=[entry, 'test'], input_roots={'invoice': root})
    )
    org = uuid4()
    plain = sandbox_contracts.resolve_binding(
        deployment, AGENT_ENDPOINT, 'test', organization_id=org
    )
    assert plain.max_output_bytes == MAX_TEXT_BYTES
    assert 'output_format' not in plain.model_dump()['target']

    payload = dict(workload=name, task='json-result', system_message='Run')
    if name == 'invoice':
        payload.update(model='fixture', invoice={})
    else:
        encoded = json.dumps(payload).encode()
        with pytest.raises(ValueError, match='output format'):
            invocation(encoded, workload=name, configured_output='json')
        payload['output_format'] = 'json'
        with pytest.raises(ValueError, match='Invalid Box invocation'):
            invocation(json.dumps(payload).encode(), workload=name)
    expected = {'value': 'é' * 32768}
    size = len((json.dumps(expected, ensure_ascii=False) + '\n').encode())
    for budget in (size, size - 1):
        binding = sandbox_contracts.resolve_binding(
            deployment.model_copy(update={'max_output_bytes': budget}),
            AGENT_ENDPOINT,
            name,
            organization_id=org,
        )
        grant = binding.model_dump(mode='json')
        assert binding.target.result_format == 'json'
        assert wire_limit(grant, 'output') == budget
        if budget < size:
            with pytest.raises(ValueError, match=f'exceeded {budget} bytes'):
                guest.invoke_handler(grant, str(uuid4()), json.dumps(payload).encode())
        else:
            data = guest.invoke_handler(
                grant, str(uuid4()), json.dumps(payload).encode()
            )
            assert len(data) == size
            assert (
                application_result(data, binding.target.result_format, budget)
                == expected
            )
            with pytest.raises(ValueError):
                application_result(data, binding.target.result_format, budget - 1)
            for malformed in ('broken', '[]', '{"field":1,"field":2}', '{"value":NaN}'):
                data = guest.invoke_handler(
                    grant,
                    str(uuid4()),
                    json.dumps({**payload, 'task': malformed}).encode(),
                )
                with pytest.raises(ValueError):
                    application_result(data, binding.target.result_format, budget)


async def test_service_bounds_and_private_errors(runtime) -> None:
    app, _ = runtime
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://runtime'
    ) as client:
        payload = {'workload': 'test', 'task': 'hello', 'system_message': 'system'}
        response = await client.post('/invocations', json=payload)
        assert response.json() == {'text': 'hello\n'}
        for change in (
            {'workload': '../test'},
            {'workload': 'missing'},
            {'binary': '/bin/sh'},
            {'task': 'x' * (MAX_TEXT_BYTES + 1)},
        ):
            assert (
                await client.post('/invocations', json={**payload, **change})
            ).status_code == 400
        for task in ('overflow', 'fail'):
            response = await client.post('/invocations', json={**payload, 'task': task})
            assert response.status_code == 502
            assert response.json() == {'error': 'Box execution failed'}


async def test_timeout_reaps_process_and_releases_capacity(runtime) -> None:
    app, marker = runtime
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://runtime'
    ) as client:
        payload = {'workload': 'test', 'task': 'wait', 'system_message': 'system'}
        task = asyncio.create_task(client.post('/invocations', json=payload))
        async with asyncio.timeout(2):
            while not marker.exists():
                await asyncio.sleep(0.01)
        assert (await client.get('/ping')).json() == {'status': 'HealthyBusy'}
        assert (await client.post('/invocations', json=payload)).status_code == 429
        assert (await task).status_code == 504
        assert (await client.get('/ping')).json() == {'status': 'Healthy'}
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)


@pytest.mark.parametrize(
    'factory,slots,overlap_status',
    [(self_hosted_app, 5, 200), (agentcore_app, 1, 429)],
    ids=['self-hosted-scheduler-admission', 'agentcore-session'],
)
async def test_hosting_capacity(
    runtime, monkeypatch, factory, slots, overlap_status
) -> None:
    _, marker = runtime
    folder = marker.parent
    monkeypatch.setenv('MARIE_SANDBOX_BINARY', str(folder / 'test-box'))
    monkeypatch.setenv('MARIE_SANDBOX_PROFILES', str(folder / 'profiles'))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=factory()), base_url='http://runtime'
    ) as client:
        payload = {'workload': 'test', 'task': 'next', 'system_message': 'system'}
        tasks = [
            asyncio.create_task(
                client.post('/invocations', json={**payload, 'task': f'hold-{i}'})
            )
            for i in range(slots)
        ]
        try:
            async with asyncio.timeout(5):
                while len(list(folder.glob('hold-*'))) < slots:
                    await asyncio.sleep(0.01)
            assert len({path.read_text() for path in folder.glob('hold-*')}) == slots
            assert (
                await client.post('/invocations', json=payload)
            ).status_code == overlap_status
        finally:
            (folder / 'release').touch()
            responses = await asyncio.gather(*tasks)
        workspaces = {response.json()['text'].strip() for response in responses}
        assert len(workspaces) == slots
        assert all(not Path(path).exists() for path in workspaces)
        assert (await client.post('/invocations', json=payload)).status_code == 200


@pytest.mark.parametrize(
    'body,status,wrong_session,valid',
    [
        (b'{"text":"completed"}', 200, False, True),
        (b'{}', 200, False, False),
        (b'{"text":"completed"}', 200, True, False),
        (b'{"text":"completed"}', 202, False, False),
    ],
)
async def test_agentcore_invokes_and_stops_exact_attempt(
    monkeypatch, body: bytes, status: int, wrong_session: bool, valid: bool
) -> None:
    arn = 'arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/Example-Abcde12345'
    runtime = AgentCoreRuntime(
        AgentCoreBox(provider='agentcore', runtime_arn=arn, qualifier='TEST'), 10
    )
    session = str(uuid4())
    target = {'agentRuntimeArn': arn, 'runtimeSessionId': session, 'qualifier': 'TEST'}
    client = boto3.client(
        'bedrock-agentcore',
        region_name='us-east-1',
        aws_access_key_id='test',
        aws_secret_access_key='test',
    )
    monkeypatch.setattr(runtime, '_client', lambda: client)
    with Stubber(client) as stub:
        stub.add_response(
            'invoke_agent_runtime',
            {
                'statusCode': status,
                **({'runtimeSessionId': str(uuid4())} if wrong_session else {}),
                'contentType': 'application/json',
                'response': StreamingBody(io.BytesIO(body), len(body)),
            },
            {
                **target,
                'contentType': 'application/json',
                'accept': 'application/json',
                'payload': b'{}',
            },
        )
        stub.add_response(
            'stop_runtime_session',
            {'statusCode': 200, 'runtimeSessionId': session},
            target,
        )
        if valid:
            assert await runtime.invoke(session, b'{}') == 'completed'
        else:
            with pytest.raises(ValueError):
                await runtime.invoke(session, b'{}')
        stub.assert_no_pending_responses()


async def test_agentcore_cancellation_stops_a_starting_session(monkeypatch) -> None:
    from threading import Event
    from unittest.mock import Mock

    runtime = AgentCoreRuntime(
        AgentCoreBox(
            provider='agentcore',
            runtime_arn='arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/Example-Abcde12345',
        ),
        10,
    )
    started = Event()
    stopped = Event()
    body = b'{"text":"done"}'

    def invoke(**_):
        started.set()
        assert stopped.wait(3)
        return {
            'statusCode': 200,
            'response': StreamingBody(io.BytesIO(body), len(body)),
        }

    client = Mock()
    client.invoke_agent_runtime.side_effect = invoke
    client.stop_runtime_session.side_effect = lambda **_: stopped.set()
    monkeypatch.setattr(runtime, '_client', lambda: client)
    session = str(uuid4())
    task = asyncio.create_task(runtime.invoke(session, b'{}'))
    assert await asyncio.to_thread(started.wait, 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()
    assert client.stop_runtime_session.call_count == 2
    assert all(
        call.kwargs['runtimeSessionId'] == session
        for call in client.stop_runtime_session.call_args_list
    )
    client.close.assert_called_once()
