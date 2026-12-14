from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from uuid import uuid4

import pytest
import uvicorn
from docarray import DocList
from docarray.documents import TextDoc

from deploy.marie_sandbox.service import create_app
from marie.executor.agent import AgentExecutor
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


@pytest.mark.parametrize('revoke', [False, True])
async def test_scheduler_dispatches_a_claimed_box_workload(
    tmp_path: Path, monkeypatch, revoke: bool
) -> None:
    port = os.environ.get('MARIE_SANDBOX_TEST_PG_PORT')
    if not port:
        pytest.skip('set MARIE_SANDBOX_TEST_PG_PORT to a disposable PostgreSQL port')
    dsn = f'postgresql://postgres@127.0.0.1:{int(port)}/postgres'
    monkeypatch.setenv('BOX_TEST_SCHEDULER_DSN', dsn)
    schema = 'box_' + uuid4().hex
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(dsn)
    job, attempt, dag = (str(uuid4()) for _ in range(3))
    task = {'task': 'Process this text', 'workload': 'custom', 'store_response': True}
    profile = tmp_path / 'custom'
    profile.mkdir()
    (profile / 'box.toml').write_text(
        'box_dir="{{run_dir}}/state"\n[agent]\nworkspace="{{run_dir}}/workspace"\n'
    )
    marker = tmp_path / 'pid'
    binary = tmp_path / 'box'
    binary.write_text(
        f'#!{sys.executable}\nimport os, sys, json, time\nfrom pathlib import Path\nPath({str(marker)!r}).write_text(str(os.getpid()))\n'
        + ('time.sleep(20)\n' if revoke else '')
        + 'print(json.load(sys.stdin)["task"])\n'
    )
    binary.chmod(0o700)
    worker = AgentExecutor(
        sandbox={
            'runtime': {'provider': 'self_hosted', 'socket': tmp_path / 'box.sock'},
            'database_dsn_env': 'BOX_TEST_SCHEDULER_DSN',
            'schema_name': schema,
        }
    )
    server = uvicorn.Server(
        uvicorn.Config(create_app(binary, tmp_path), lifespan='off', access_log=False)
    )
    sql = Path(__file__).resolve().parents[3] / 'config/psql/schema'

    async def execute(op_params: dict):
        return await worker.execute_endpoint(
            DocList[TextDoc]([]),
            {
                'job_id': job,
                'node_task_id': job,
                'run_attempt_id': attempt,
                'run_owner': 'scheduler',
                'payload': {'op_params': op_params},
            },
        )

    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(tmp_path / 'box.sock'))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            for name in (
                '001_schema',
                '002_enums',
                '005_job',
                '065_job_attempt',
                '130_execution_resource',
            ):
                [script] = sql.glob(name + '*.sql')
                await pool.execute(script.read_text().replace('{schema}', schema))
            await pool.execute(
                f"""INSERT INTO {schema}.job(id,dag_id,name,state,run_owner,run_attempt_id,run_lease_expires_at,data)
                VALUES (%s,%s,'agent','active','scheduler',%s,now()+interval '1 minute',%s::jsonb)""",
                job,
                dag,
                attempt,
                json.dumps(
                    {
                        'metadata': {
                            'on': 'agent_executor://agent/execute',
                            'op_params': task,
                        }
                    }
                ),
            )
            await pool.execute(
                f"""INSERT INTO {schema}.job_attempt(job_id,dag_id,job_name,run_attempt_id,run_owner,scheduler_lease_owner,executor)
                VALUES (%s,%s,'agent',%s,'scheduler','scheduler','agent_executor')""",
                job,
                dag,
                attempt,
            )
            for forged in (
                {**task, 'workload': 'default'},
                {**task, 'task': 'wrong task'},
            ):
                with pytest.raises(ValueError, match='Unowned or spent'):
                    await execute(forged)
            assert not marker.exists()
            turn = asyncio.create_task(execute(task))
            async with asyncio.timeout(5):
                while not marker.exists():
                    await asyncio.sleep(0.02)
            if revoke:
                await pool.execute(
                    f"UPDATE {schema}.job SET run_lease_expires_at=clock_timestamp()"
                )
                with pytest.raises(ValueError, match='Unowned or spent'):
                    await turn
                async with asyncio.timeout(3):
                    while Path('/proc', marker.read_text()).exists():
                        await asyncio.sleep(0.02)
            else:
                (result,) = await turn
                assert result.job_output == {'text': 'Process this text\n'}
                assert result.tags['execution_id'] == job
                with pytest.raises(ValueError, match='Unowned or spent'):
                    await execute(task)
        finally:
            server.should_exit = True
            await serving
            await worker.aclose()
            await pool.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')
            await pool.close()
