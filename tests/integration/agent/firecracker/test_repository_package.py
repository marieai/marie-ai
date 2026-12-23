"""Run Studio-built, post-image packages through a scheduler claim on Firecracker."""

import json
import os
import shutil
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4
from zipfile import ZipFile

import pytest

from deploy.marie_sandbox.agent_package import package_root, read_package, sha256
from marie.organization_paths import organization_root
from marie.scheduler.agent_models import bind_agent_models
from tests.fixtures.agent_traces import agent_traces as agent_traces
from tests.fixtures.agent_traces import export_attempts
from tests.integration.agent.firecracker.conftest import local_node as local_node
from tests.integration.agent.firecracker.test_claimed_sandbox import (
    run_claimed_application,
)
from tests.integration.scheduler.test_sandbox_allocations import ROUTE
from tests.integration.scheduler.test_sandbox_allocations import db as db


@pytest.fixture
def package_paths():
    paths = os.getenv('MARIE_TEST_BUILT_PACKAGES', '').split(os.pathsep)
    if len(paths) != 2:
        pytest.skip('requires two new Studio-built package directories')
    return [Path(path) for path in paths]


@pytest.fixture
async def catalog(db):
    # CREATE refuses to replace an existing installation's catalog.
    pool, _ = db
    await pool.execute('CREATE SCHEMA marie_runtime')
    try:
        await pool.execute("""
            CREATE TABLE marie_runtime.fabric_groups (group_id text PRIMARY KEY, is_enabled boolean);
            INSERT INTO marie_runtime.fabric_groups VALUES ('default',true);
            CREATE FUNCTION marie_runtime.agent_composition_timeout(text)
                RETURNS int LANGUAGE sql AS 'SELECT 60';
            CREATE FUNCTION marie_runtime.agent_package_model_allowed(fabric text, model text, settings jsonb, output_kind text)
                RETURNS boolean LANGUAGE sql AS $$
                    SELECT EXISTS (SELECT FROM marie_runtime.fabric_groups WHERE group_id=fabric AND is_enabled)
                      AND output_kind='text' AND settings-'temperature'='{}'::jsonb
                $$;
            CREATE TABLE marie_runtime.agent_package_access (
                id uuid, organization_id uuid, created_by_id uuid, visibility text, package_digest text);
            CREATE TABLE marie_runtime.agent_package_sessions (
                thread_id uuid, organization_id uuid, agent_id uuid, manifest_digest text, runtime_group_id text);
            CREATE TABLE marie_runtime.agent_thread (
                id uuid, organization_id uuid, user_id uuid, pending_turn_id uuid, pending_job_id uuid, is_archived boolean, agent_snapshot bytea, updated_at timestamptz, last_message_at timestamptz);
            CREATE TABLE marie_runtime.agent_message (id uuid DEFAULT gen_random_uuid(), thread_id uuid, role text, content text, turn_id uuid, job_id uuid, run_attempt_id uuid, tool_call_id text, tool_name text, tool_success boolean, created_at timestamptz);
            CREATE TABLE marie_runtime.organization_membership (user_id uuid, organization_id uuid, status text);
        """)
        yield pool
    finally:
        await pool.execute('DROP SCHEMA marie_runtime CASCADE')


def test_repository_launcher_requires_bound_package():
    from marie.executor.agent.sandbox_contracts import (
        ApplicationProfile,
        RepositoryLauncher,
    )

    settings = {
        'workload': 'repository-agent',
        'policy': 'box',
        'profile_digest': 'c' * 64,
    }
    with pytest.raises(ValueError, match='Binding kind'):
        ApplicationProfile(contract='application', **settings)
    assert (
        RepositoryLauncher(contract='repository_agent', **settings).workload
        == settings['workload']
    )


@pytest.mark.parametrize('index', [0, 1])
async def test_repository_package(
    db, catalog, local_node, tmp_path, monkeypatch, index, package_paths, agent_traces
):
    package = package_paths[index]
    raw = (package / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    digest = sha256(raw)
    org, agent = UUID(manifest['organizationId']), UUID(manifest['agentId'])
    root = tmp_path / 'store'
    dest = organization_root(org, root) / '.agent-packages' / str(agent) / digest
    shutil.copytree(package, dest)
    monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(root))
    pool, _ = db
    task = 'Summarize the canary receiving notice.'
    job = {
        'organization_id': org,
        'data': {
            'metadata': {
                'on': ROUTE,
                'op_params': {
                    'workload': 'repository-agent',
                    'task': task,
                    'agent_id': str(agent),
                    'store_response': True,
                },
            }
        },
    }
    await pool.execute(
        "INSERT INTO marie_runtime.agent_package_access (id,organization_id,visibility,package_digest) VALUES (%s,%s,'organization',%s)",
        agent,
        org,
        digest,
    )
    async with pool.acquire() as conn:
        job['data']['metadata']['fabric_group_id'] = 'default'
        with pytest.raises(ValueError, match='unavailable'):
            await bind_agent_models(conn, [job], fabric_group_id='other')
        await bind_agent_models(conn, [job], fabric_group_id='default')
    assert job['data']['metadata']['agent_package_digest'] == digest
    # A later Save must not change what this job executes.
    await pool.execute(
        "UPDATE marie_runtime.agent_package_access SET package_digest=%s", '0' * 64
    )
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=2,
        workload={'workload': 'repository-agent', 'contract': 'repository_agent'},
        task=task,
        expected_text='canary passed',
        package_job=job,
    )

    (span,) = [s for s in agent_traces.get_finished_spans() if s.name == 'agent.invoke']
    assert span.attributes['llm.token_count.total'] == 3
    assert span.attributes['marie.agent_id'] == str(agent)
    assert span.attributes['session.id'] == span.attributes['marie.dag_id']
    export_attempts(agent_traces)


def test_only_read_pinned_private_objects(
    package_paths: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = (package_paths[0] / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    org, agent, digest = manifest['organizationId'], manifest['agentId'], sha256(raw)
    zero = str(UUID(int=0))
    mount = tmp_path / 'custom'
    monkeypatch.setenv('MARIE_DEFAULT_MOUNT', str(tmp_path))
    monkeypatch.delenv('MARIE_AGENT_PACKAGE_ROOT', raising=False)
    assert package_root() == tmp_path
    monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(mount))
    assert package_root() == mount
    tenant = mount / 'organizations' / org
    suffix = Path('.agent-packages') / agent / digest
    shared = mount / 'organizations' / zero / zero
    for base in (tenant, shared, tenant / str(uuid4())):
        shutil.copytree(package_paths[0], base / suffix)
    current = tenant / zero / 'agents' / agent
    current.parent.mkdir(parents=True)
    current.symlink_to(shared / suffix)
    with pytest.raises(FileNotFoundError):
        read_package(package_root(), org, agent, digest)
    with pytest.raises(ValueError, match='organization'):
        read_package(mount, zero, agent, digest)
    for invalid in ('../escape', 'not-an-id'):
        with pytest.raises(ValueError):
            read_package(mount, invalid, agent, digest)
        with pytest.raises(ValueError):
            read_package(mount, org, invalid, digest)
    with pytest.raises(ValueError, match='digest'):
        read_package(mount, org, agent, '../escape')
    folder = tenant / zero / suffix
    folder.parent.mkdir(parents=True)
    folder.symlink_to(shared / suffix)
    with pytest.raises(ValueError, match='symlinks'):
        read_package(mount, org, agent, digest)
    folder.unlink()
    shutil.copytree(package_paths[0], folder)
    original = read_package(mount, org, agent, digest)
    assert original[0] == raw
    dist = folder / 'dist'
    name = manifest['wheel']['filename']
    if not dist.exists():
        dist.mkdir()
        (folder / name).rename(dist / name)
    assert read_package(mount, org, agent, digest) == original
    (dist / name).rename(folder / name)
    with pytest.raises(FileNotFoundError):
        read_package(mount, org, agent, digest)
    dist.rmdir()
    assert read_package(mount, org, agent, digest) == original
    dist.symlink_to(folder)
    with pytest.raises(ValueError, match='directory'):
        read_package(mount, org, agent, digest)
    other = str(uuid4())
    shutil.copytree(package_paths[0], organization_root(other, mount) / suffix)
    with pytest.raises(ValueError, match='recipient'):
        read_package(mount, other, agent, digest)


def test_reject_mismatched_or_unsupported_artifacts(package_paths):
    from deploy.marie_sandbox.agent_package import (
        WHEEL_LIMIT,
        package_sources,
        validate_manifest,
    )

    folder = package_paths[0]
    raw = (folder / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    org, agent = manifest['organizationId'], manifest['agentId']
    wheel_dir = folder / 'dist' if (folder / 'dist').is_dir() else folder
    wheel = (wheel_dir / manifest['wheel']['filename']).read_bytes()

    def binding(raw_manifest):
        return {
            'organization_id': org,
            'target': {'agent_id': agent, 'manifest_digest': sha256(raw_manifest)},
        }

    files = package_sources(raw, wheel, binding(raw))
    expected = {
        f"{manifest['moduleName']}/{name}"
        for name in manifest['sourceFiles']
        if name.endswith(('.py', '/SKILL.md'))
    }
    if manifest['schemaVersion'] == 2:
        assert '__main__.py' not in manifest['sourceFiles']
        assert files['manifest.json'] == raw
        expected.add('manifest.json')
    assert set(files) == expected
    for name in (
        '__main__.py' if manifest['schemaVersion'] == 2 else 'launcher.py',
        'tools/../other.py',
        'other/module.py',
        'models/data.txt',
        'prompts/a/b.py',
        'skills/../SKILL.md',
        'skills/undeclared-skill/SKILL.md',
        'skills/review-model-spend/scripts/run.py',
    ):
        sources = {**manifest['sourceFiles'], name: sha256(b'')}
        invalid = json.dumps(
            {
                **manifest,
                'sourceFiles': sources,
                'sourceDigest': sha256(
                    json.dumps(sources, sort_keys=True, separators=(',', ':')).encode()
                ),
            }
        ).encode()
        with pytest.raises(ValueError, match='source digests'):
            validate_manifest(invalid, org, agent, sha256(invalid))
    with pytest.raises(ValueError, match='recipient'):
        validate_manifest(raw, agent, org, sha256(raw))
    with pytest.raises(ValueError, match='digest'):
        package_sources(raw, wheel[:-1], binding(raw))
    for overrides in (
        {'schemaVersion': 3},
        {'schemaVersion': True},
        {'factory': manifest['moduleName'] + '.agent:other'},
        {'factory': 'other.agent:build_agent'},
        {'requiresPython': '>=3.11'},
        {'requirements': ['marie-agent[openai]>=0.1.0']},
        {'requirements': ['marie-agent[openai]==0.1.0', 'extra']},
        {'requirements': []},
        {'tools': ['unadmitted']},
        {'skills': ['../unsafe']},
        {'skills': ['duplicate', 'duplicate']},
        {'skills': [{'path': 'file'}]},
        {'skills': ['one'], 'skillDescriptions': {'other': 'Unassigned'}},
        {'skills': ['one'], 'skillDescriptions': {'one': '  '}},
        {'skills': ['one'], 'skillDescriptions': {'one': 'x' * 1025}},
        {'wheel': {**manifest['wheel'], 'size': WHEEL_LIMIT + 1}},
    ):
        modified = json.dumps({**manifest, **overrides}).encode()
        with pytest.raises(ValueError):
            validate_manifest(modified, org, agent, sha256(modified))
    for extra_entry in (True, False):
        destination = BytesIO()
        with ZipFile(BytesIO(wheel)) as source, ZipFile(destination, 'w') as archive:
            for name in source.namelist():
                data = source.read(name)
                if not extra_entry and name.endswith('/agent.py'):
                    data += b'\n'
                archive.writestr(name, data)
            if extra_entry:
                archive.writestr('extra.txt', b'')
        modified_wheel = destination.getvalue()
        descriptor = {
            **manifest['wheel'],
            'size': len(modified_wheel),
            'sha256': sha256(modified_wheel),
        }
        modified = json.dumps({**manifest, 'wheel': descriptor}).encode()
        with pytest.raises(ValueError, match='Unexpected files|source bytes'):
            package_sources(modified, modified_wheel, binding(modified))


async def test_repository_session_grants_and_pin(
    db, catalog, local_node, tmp_path, monkeypatch, package_paths
):
    from marie.scheduler.repository_agents import authorized_package

    package = package_paths[0]
    raw = (package / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    org, agent = UUID(manifest['organizationId']), UUID(manifest['agentId'])
    actor, thread, message, job_id = (uuid4() for _ in range(4))
    digest = sha256(raw)
    root = tmp_path / 'store'
    dest = organization_root(org, root) / '.agent-packages' / str(agent) / digest
    shutil.copytree(package, dest)
    monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(root))
    pool, _ = db
    task = 'Review the canary delivery'
    metadata = {
        'on': ROUTE,
        'ref_type': 'agent_turn',
        'ref_id': str(message),
        'op_params': {'task': task},
        'agent_package_digest': '0' * 64,
    }
    await pool.execute(
        "INSERT INTO marie_runtime.agent_package_access VALUES (%s,%s,%s,'personal',%s)",
        agent,
        org,
        actor,
        '1' * 64,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_package_sessions VALUES (%s,%s,%s,%s,'default')",
        thread,
        org,
        agent,
        digest,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_thread (id,organization_id,user_id,pending_turn_id,pending_job_id,is_archived) VALUES (%s,%s,%s,%s,NULL,false)",
        thread,
        org,
        actor,
        message,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_message (id,thread_id,role,content) VALUES (%s,%s,'user',%s)",
        message,
        thread,
        task,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.organization_membership VALUES (%s,%s,'active')",
        actor,
        org,
    )
    async with pool.acquire() as conn:
        job = {'organization_id': org, 'data': {'metadata': deepcopy(metadata)}}
        with pytest.raises(PermissionError, match='unavailable'):
            await bind_agent_models(
                conn, [deepcopy(job)], agent_turn=True, fabric_group_id='other'
            )
        await bind_agent_models(conn, [job], agent_turn=True, fabric_group_id='default')
        bound = job['data']['metadata']
        assert bound['agent_package_digest'] == digest
        assert bound['op_params'] == {
            'task': task,
            'agent_id': str(agent),
            'workload': 'repository-agent',
        }
        with pytest.raises(PermissionError):
            await authorized_package(conn, org, agent)  # Generic DAG has no actor.
        with pytest.raises(PermissionError):
            await authorized_package(conn, uuid4(), agent, message=message, task=task)
        with pytest.raises(PermissionError):
            await authorized_package(
                conn, org, agent, message=message, task='different'
            )
        await conn.execute(
            "UPDATE marie_runtime.agent_thread SET pending_job_id=%s", job_id
        )
        with pytest.raises(PermissionError):
            await authorized_package(
                conn, org, agent, message=message, task=task, job=uuid4()
            )
        assert (
            await authorized_package(
                conn, org, agent, message=message, task=task, job=job_id
            )
            == digest
        )
        await conn.execute(
            "UPDATE marie_runtime.organization_membership SET status='revoked'"
        )
        with pytest.raises(PermissionError):
            await authorized_package(
                conn, org, agent, message=message, task=task, job=job_id
            )
        await conn.execute(
            "UPDATE marie_runtime.agent_package_access SET visibility='organization'"
        )
        fresh = {
            'organization_id': org,
            'data': {
                'metadata': {
                    'on': ROUTE,
                    'op_params': {
                        'task': task,
                        'agent_id': str(agent),
                        'workload': 'repository-agent',
                    },
                }
            },
        }
        with pytest.raises(FileNotFoundError):
            await bind_agent_models(
                conn, [fresh], fabric_group_id='default'
            )  # The replacement digest has no immutable files.
        assert 'agent_package_digest' not in fresh['data']['metadata']

    await pool.execute(
        "UPDATE marie_runtime.organization_membership SET status='active'"
    )
    await pool.execute("UPDATE marie_runtime.agent_thread SET pending_job_id=NULL")
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=2,
        workload={'workload': 'repository-agent', 'contract': 'repository_agent'},
        task=task,
        expected_text='canary passed',
        package_job=job,
    )
    snapshot = json.loads(
        await pool.fetchval("SELECT agent_snapshot FROM marie_runtime.agent_thread")
    )
    assert snapshot['owner']['thread_id'] == str(thread)
    assert set(snapshot['data']) == {
        'messages',
        'state',
        'conversation_manager_state',
        'model_state',
        'interrupt_state',
    }
    assert [m['role'] for m in snapshot['data']['messages']] == ['user', 'assistant']

    # The model accepts only requests whose history contains “canary”. This
    # follow-up must restore the previous turn to get an answer.
    next_message, next_task = uuid4(), 'Confirm the receipt'
    await pool.execute(
        "UPDATE marie_runtime.agent_thread SET pending_turn_id=%s WHERE id=%s",
        next_message,
        thread,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_message (id,thread_id,role,content) VALUES (%s,%s,'user',%s)",
        next_message,
        thread,
        next_task,
    )
    next_job = {
        'organization_id': org,
        'data': {
            'metadata': {
                'on': ROUTE,
                'ref_type': 'agent_turn',
                'ref_id': str(next_message),
                'op_params': {'task': next_task},
            }
        },
    }
    async with pool.acquire() as conn:
        await bind_agent_models(
            conn, [next_job], agent_turn=True, fabric_group_id='default'
        )
    assert next_job['data']['metadata']['agent_package_digest'] == digest
    second = tmp_path / 'next'
    second.mkdir()
    await run_claimed_application(
        db,
        local_node,
        second,
        monkeypatch,
        count=2,
        workload={'workload': 'repository-agent', 'contract': 'repository_agent'},
        task=next_task,
        expected_text='canary passed',
        package_job=next_job,
    )
    checkpoint = json.loads(
        await pool.fetchval("SELECT agent_snapshot FROM marie_runtime.agent_thread")
    )
    assert [m['content'][0]['text'] for m in checkpoint['data']['messages']] == [
        task,
        'canary passed',
        next_task,
        'canary passed',
    ]


async def test_package_transfer_cancellation_and_concurrency(
    local_node, tmp_path, monkeypatch, package_paths
):
    import asyncio
    import threading
    from dataclasses import replace

    from deploy.firecracker import sandbox_channel
    from deploy.marie_sandbox import guest
    from marie.executor.agent.sandbox_contracts import Binding, Claim
    from marie.executor.agent.sandbox_firecracker import FirecrackerProvider
    from marie.executor.agent.sandbox_provider import Observation

    provider, service, _, allocate = local_node
    # Separate host slots accept two independent attempts at the same time.
    service.slots.add(1)
    store = tmp_path / 'store'
    monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(store))
    profile = sha256((guest.PROFILES / 'repository-agent' / 'box.toml').read_bytes())
    allocations, modules = [], []
    for path in package_paths:
        raw = (path / 'manifest.json').read_bytes()
        manifest = json.loads(raw)
        org, agent = manifest['organizationId'], manifest['agentId']
        dest = organization_root(org, store) / '.agent-packages' / agent / sha256(raw)
        shutil.copytree(path, dest)
        seed = allocate()
        target = {
            'contract': 'repository_agent',
            'workload': 'repository-agent',
            'policy': 'box',
            'profile_digest': profile,
            'agent_id': agent,
            'manifest_digest': sha256(raw),
        }
        binding = Binding.model_validate(
            {**seed.binding.model_dump(), 'organization_id': org, 'target': target}
        )
        claim_input = seed.claim.claim_input.model_copy(
            update={'organization_id': UUID(org)}
        )
        allocations.append(
            replace(seed, claim=Claim.bind(claim_input, binding), binding=binding)
        )
        modules.append(manifest['moduleName'])

    async def read_only_module(*args, package_files, **kwargs):
        folders = {Path(name).parent.name for name in package_files}
        assert len(folders) == 1
        return folders.pop()

    monkeypatch.setattr(guest, 'run_workload', read_only_module)
    request = b'{"workload":"repository-agent","task":"read","system_message":"Review"}'
    await asyncio.gather(*(provider.start(item) for item in allocations))
    original_send = sandbox_channel._send
    began, resume = threading.Event(), threading.Event()

    def paused_send(sock, key, role, data, limit):
        if role == b'wheel':
            began.set()
            resume.wait(3)
        return original_send(sock, key, role, data, limit)

    try:
        with monkeypatch.context() as paused:
            paused.setattr(sandbox_channel, '_send', paused_send)
            task = asyncio.create_task(provider.invoke(allocations[0], request))
            assert await asyncio.to_thread(began.wait, 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            resume.set()
        # A new provider can recover the cancelled attempt from durable ownership.
        restarted = FirecrackerProvider(provider.endpoint, provider.expected_uid)
        assert await restarted.dispose(allocations[0]) == Observation.DISPOSED
        assert json.loads(await provider.invoke(allocations[1], request)) == {
            'text': modules[1]
        }
    finally:
        resume.set()
        await asyncio.gather(*(provider.dispose(item) for item in allocations))
    assert await provider.available()

    async def retry(item):
        seed = allocate()
        incoming = seed.claim.claim_input.model_copy(
            update={'organization_id': item.binding.organization_id}
        )
        fresh = replace(
            seed, claim=Claim.bind(incoming, item.binding), binding=item.binding
        )
        try:
            await provider.start(fresh)
            return json.loads(await provider.invoke(fresh, request))['text']
        finally:
            assert await provider.dispose(fresh) == Observation.DISPOSED

    assert await asyncio.gather(*(retry(item) for item in allocations)) == modules
    assert await provider.available() and not provider.sessions and not service.active


async def install_specialists(
    pool, tmp_path: Path, monkeypatch, *, swarm: dict | None = None
) -> tuple[UUID, UUID, UUID, UUID, str]:
    import asyncio

    checkout = os.getenv('MARIE_STUDIO_TEST_CHECKOUT')
    if not checkout:
        pytest.skip('requires a Studio package builder')
    api = Path(checkout) / 'packages/api'
    org, agent, reader, occurrence = (uuid4() for _ in range(4))
    monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(tmp_path))
    for ident in (reader, agent):
        definition = dict(
            organizationId=str(org),
            agentId=str(ident),
            kind='single',
            output='text',
            modelId='deployment-model',
            name='Test',
            role='Clerk',
            goal='Check records',
        )
        if ident == agent:
            definition.update(
                goal='private parent',
                members=[
                    {
                        'id': str(occurrence),
                        'agentId': str(reader),
                        'toolIds': [],
                        'name': 'Reader',
                        'description': 'Look up receiving records',
                    }
                ],
            )
            if swarm is not None:
                peer = definition['members'][0]
                peer.update(name='Researcher', description='Check records')
                definition['members'].insert(
                    0, dict(peer, id=str(uuid4()), name='Coder')
                )
                definition['composition'] = (
                    dict(
                        kind='swarm',
                        entry=str(occurrence),
                        maxTransfers=4,
                        maxTurns=5,
                        timeout=20,
                        memberTimeout=10,
                        window=0,
                        minUnique=0,
                    )
                    | swarm
                )
        source = tmp_path / 'definition.json'
        source.write_text(json.dumps(definition))
        output = tmp_path / 'package'
        process = await asyncio.create_subprocess_exec(
            str(api / 'node_modules/.bin/tsx'),
            'scripts/render-agent-package.ts',
            '--build',
            str(source),
            str(output),
            cwd=api,
        )
        assert await process.wait() == 0
        digest = sha256((output / 'manifest.json').read_bytes())
        folder = organization_root(org, tmp_path) / '.agent-packages' / str(ident)
        folder.mkdir(parents=True)
        output.rename(folder / digest)
        await pool.execute(
            "INSERT INTO marie_runtime.agent_package_access (id,organization_id,visibility,package_digest) VALUES (%s,%s,'organization',%s)",
            ident,
            org,
            digest,
        )
    return org, agent, reader, occurrence, digest


@pytest.mark.parametrize('count', [0, 1, 2])
async def test_specialist_calls(
    db, catalog, local_node, tmp_path, monkeypatch, agent_traces, count
):
    pool, _ = db
    org, agent, reader, occurrence, _ = await install_specialists(
        pool, tmp_path, monkeypatch
    )
    task = 'delegate canary ' + ['zero', 'once', 'twice'][count]
    job = {
        'organization_id': org,
        'data': {
            'metadata': {
                'on': ROUTE,
                'op_params': {
                    'workload': 'repository-agent',
                    'task': task,
                    'agent_id': str(agent),
                    'store_response': True,
                },
            }
        },
    }
    async with pool.acquire() as conn:
        monkeypatch.setenv('MARIE_AGENT_SPECIALISTS_ENABLED', 'false')
        with pytest.raises(ValueError, match='Specialist admission is disabled'):
            await bind_agent_models(conn, [job], fabric_group_id='default')
        monkeypatch.setenv('MARIE_AGENT_SPECIALISTS_ENABLED', 'true')
        await bind_agent_models(conn, [job], fabric_group_id='default')
        monkeypatch.setenv('MARIE_AGENT_SPECIALISTS_ENABLED', 'false')
        await conn.execute(
            "UPDATE marie_runtime.agent_package_access SET package_digest=repeat('0',64) WHERE id=%s",
            reader,
        )
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=2,
        workload={'workload': 'repository-agent', 'contract': 'repository_agent'},
        task=task,
        package_job=job,
        expected_text=[
            'No lookup',
            'Parent received evidence 1',
            'Parent received evidence 1, evidence 2',
        ][count],
    )
    spans = agent_traces.get_finished_spans()
    (parent,) = [s for s in spans if s.name == 'agent.invoke']
    children = [s for s in spans if s.name == 'agent.specialist']
    assert (
        len(children)
        == len({s.attributes['marie.visit_id'] for s in children})
        == count
    )
    assert parent.attributes['llm.token_count.total'] == 3 * (count + 1)
    for child in children:
        assert child.parent.span_id == parent.context.span_id
        assert child.attributes['marie.agent_id'] == str(reader)
        assert child.attributes['marie.member_path'] == str(occurrence)
        assert child.attributes['llm.token_count.total'] == 3
        assert child.status.is_ok
    export_attempts(agent_traces)


@pytest.mark.parametrize(
    ('limits', 'reason', 'count'),
    [
        ({'maxTransfers': 0}, 'maxTransfers', 1),
        ({'maxTurns': 2}, 'maxTurns', 2),
        ({'memberTimeout': 1}, 'memberTimeout', 1),
        ({'memberTimeout': 1, 'timeout': 1}, 'timeout', 1),
    ],
)
async def test_swarm_stops_before_another_member(
    db, catalog, local_node, tmp_path, monkeypatch, agent_traces, limits, reason, count
):
    pool, store = db
    org, agent, _, _, _ = await install_specialists(
        pool, tmp_path, monkeypatch, swarm=limits
    )
    task = 'swarm canary'
    if 'memberTimeout' in limits:
        task += ' Hold this canary model call for cancellation'
    job = {
        'organization_id': org,
        'data': {
            'metadata': {
                'on': ROUTE,
                'op_params': {
                    'workload': 'repository-agent',
                    'task': task,
                    'agent_id': str(agent),
                    'store_response': True,
                },
            }
        },
    }
    async with pool.acquire() as conn:
        await bind_agent_models(conn, [job], fabric_group_id='default')
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=1,
        workload={'workload': 'repository-agent', 'contract': 'repository_agent'},
        task=task,
        package_job=job,
        expected_text='',
        expect_failure=True,
    )
    (root,) = [s for s in agent_traces.get_finished_spans() if s.name == 'agent.invoke']
    assert root.attributes['marie.stop_reason'] == reason
    summary = await pool.fetchval(
        f"""SELECT a.metadata->'agent_composition_run'
        FROM {store.schema}.job_attempt a JOIN {store.schema}.job j ON j.id=a.job_id
        WHERE j.organization_id=%s AND j.data#>'{{metadata,agent_composition_run}}'=a.metadata->'agent_composition_run'""",
        org,
    )
    assert summary['stopReason'] == reason
    assert len(summary['visits']) == count and summary['transfers'] == count - 1
