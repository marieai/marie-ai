"""Withdraw a package cohort while an admitted job retries and resumes."""

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from marie.scheduler.models import WorkInfo
from marie.scheduler.state import WorkState
from marie.scheduler.suspension import SuspensionStore
from tests.integration.scheduler._queue_consumer_harness import owned_database

from deploy.marie_sandbox.agent_package import read_package, sha256
from marie.organization_paths import organization_root
from marie.query_planner.base import AgentQueryDefinition, Query, QueryPlan
from tests.integration.scheduler.test_durable_suspension import activate, request, wake


@pytest.mark.parametrize('withdraw', ['rollout', 'model'])
async def test_withdrawal_preserves_admitted_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, withdraw: str
) -> None:
    studio = os.getenv('MARIE_STUDIO_TEST_CHECKOUT')
    packages = os.getenv('MARIE_TEST_BUILT_PACKAGES')
    if not studio or not packages:
        pytest.skip('requires Studio rollout migration and a built package')
    pkg = Path(packages.split(os.pathsep)[0])
    raw = (pkg / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    org, agent, digest = manifest['organizationId'], manifest['agentId'], sha256(raw)
    shutil.copytree(
        pkg, organization_root(org, tmp_path) / '.agent-packages' / agent / digest
    )
    monkeypatch.setenv('MARIE_AGENT_PACKAGE_ROOT', str(tmp_path))
    migration = (
        Path(studio)
        / 'packages/@marie/db/prisma/migrations/20261215_agent_packages_rollout/migration.sql'
    )
    endpoint = 'agent_executor://agent/execute'
    async with owned_database() as (repo, conn, _):
        await conn.execute(migration.read_text())
        await conn.execute('CREATE SCHEMA marie_studio')
        await conn.execute('CREATE TABLE marie_studio.agent_definitions (id uuid)')
        settings_migration = (
            migration.parents[1] / '20261215_agent_packages_settings/migration.sql'
        )
        await conn.execute(settings_migration.read_text())
        await conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org',%s,%s)",
            org,
            org,
            uuid4(),
        )
        await conn.execute(
            "INSERT INTO marie_runtime.fabric_groups(group_id,name) VALUES ('rollout','Rollout')"
        )
        await conn.execute(
            'CREATE TABLE marie_runtime.agent_package_access (id uuid, organization_id uuid, visibility text, package_digest text)'
        )
        await conn.execute(
            "INSERT INTO marie_runtime.agent_package_access VALUES (%s,%s,'organization',%s)",
            agent,
            org,
            digest,
        )
        capabilities = {
            'id': manifest['modelId'],
            'temperature': True,
            'structuredOutput': True,
            'reasoningEffort': ['low', 'medium', 'high'],
            'verbosity': ['low', 'medium', 'high'],
        }

        async def configure(model: dict) -> None:
            await conn.execute(
                "UPDATE marie_runtime.fabric_groups SET metadata=%s::jsonb WHERE group_id='rollout'",
                json.dumps(
                    {'agentModels': {'defaultModelId': model['id'], 'models': [model]}}
                ),
            )

        await configure(capabilities)
        await repo.create_queue('agent')

        async def submit(dag: str) -> str:
            now = datetime.now(timezone.utc)
            node = WorkInfo(
                id=str(uuid4()),
                dag_id=dag,
                name='agent',
                routing_fabric_group_id='rollout',
                data={
                    'metadata': {
                        'on': endpoint,
                        'agent_model_selection': {'modelId': 'caller-override'},
                        'op_params': {
                            'workload': 'repository-agent',
                            'agent_id': agent,
                            'task': 'Review',
                        },
                    }
                },
                state=WorkState.CREATED,
                retry_limit=2,
                retry_delay=0,
                retry_backoff=False,
                start_after=now,
                expire_in_seconds=60,
                keep_until=now + timedelta(days=1),
            )
            node._organization_id = UUID(org)
            plan = QueryPlan(
                nodes=[
                    Query(
                        task_id=node.id,
                        query_str='Review',
                        definition=AgentQueryDefinition(agent_id=agent),
                    )
                ]
            )
            assert await repo.create_dag_with_jobs(dag, plan, [node], node) == (
                True,
                dag,
            )
            return node.id

        enable = "INSERT INTO marie_runtime.agent_package_rollouts VALUES (%s,'rollout','self_hosted','single')"
        await conn.execute(enable, org)
        if (
            manifest.get('output', 'text') != 'text'
            or manifest.get('modelSettings')
            or 'modelSettings' not in manifest
        ):
            # The model remains present when all of its optional capabilities are withdrawn.
            await configure({'id': manifest['modelId']})
            with pytest.raises(ValueError, match='settings are unavailable'):
                await submit(str(uuid4()))
            await configure(capabilities)
        job = await submit(str(uuid4()))
        attempt = await activate(conn, job)
        if withdraw == 'model':
            await configure({'id': 'replacement'})
        else:
            await conn.execute(
                "DELETE FROM marie_runtime.agent_package_rollouts WHERE organization_id=%s",
                org,
            )
        rejected = str(uuid4())
        with pytest.raises(ValueError, match='unavailable'):
            await submit(rejected)
        assert not await conn.fetchval(
            'SELECT true FROM marie_scheduler.dag WHERE id=%s', rejected
        )
        assert not await conn.fetchval(
            'SELECT true FROM marie_scheduler.job WHERE dag_id=%s', rejected
        )

        await repo.fail_job(
            job, 'agent', run_owner='owner', run_attempt_id=str(attempt)
        )
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'retry'
        )
        retry = await activate(conn, job)
        waits = SuspensionStore(repo._pool)
        pending = await waits.suspend(**request(job, retry))
        await waits.confirm_cleanup(pending['id'], run_attempt_id=str(retry))
        await waits.resume(pending['id'], event=wake(), organization_id=org)
        resumed = await activate(conn, job)
        assert len({attempt, retry, resumed}) == 3
        row = await repo.get_job_by_id(job)
        retained = row.data['metadata']['agent_package_digest']
        assert retained == digest
        _, wheel = read_package(tmp_path, org, agent, retained)
        assert sha256(wheel) == manifest['wheel']['sha256']
        assert row.data['metadata']['agent_model_selection'] == {
            'modelId': manifest['modelId'],
            'modelSettings': manifest.get('modelSettings', {}),
            'output': manifest.get('output', 'text'),
        }
        if withdraw == 'model':
            await configure(capabilities)
        else:
            await conn.execute(enable, org)
        assert await submit(rejected) != job
