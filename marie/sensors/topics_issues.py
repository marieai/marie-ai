"""Run the managed Issue investigator through Marie's schedule and DAG admission."""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import UUID

from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.query_planner.template import instantiate_query_plan
from marie.scheduler.models import WorkInfo
from marie.scheduler.planner_util import query_plan_work_items
from marie.scheduler.repository.async_job_repository import AsyncJobRepository
from marie.sensors.context import SensorEvaluationContext
from marie.sensors.daemon.worker import SensorWorker
from marie.sensors.definitions.schedule_sensor import ScheduleSensor
from marie.sensors.registry import register_sensor
from marie.sensors.state.psql_storage import PostgreSQLSensorStorage
from marie.sensors.types import SensorResult, SensorType
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

TARGET = 'topics_issue_sweep'
FAILURE = 'Agent turn failed'

# Authority comes from an owner-approved binding, never from sensor run_config.
BINDING = """
 SELECT b.*, s.config FROM marie_studio.topic_issue_schedule b
 JOIN marie_scheduler.sensor s ON s.id=b.sensor_id AND s.external_id=b.trigger_id
 JOIN marie_studio.trigger_config t ON t.id=s.external_id AND t.workspace_id=b.workspace_id
   AND t.backend_sensor_id=s.id AND t.status='active' AND t.config=s.config
 JOIN marie_studio.workspaces w ON w.id=b.workspace_id AND w.organization_id=b.organization_id
   AND w.status='active' AND w.kind='main' AND w.owner_id=b.activated_by
 JOIN marie_runtime.organization o ON o.id=b.organization_id AND o.owner_id=b.activated_by
 JOIN marie_runtime.organization_membership m ON m.organization_id=b.organization_id
   AND m.user_id=b.activated_by AND m.status='active'
 JOIN marie_runtime."user" u ON u.id=b.activated_by AND u.is_active
 JOIN marie_runtime.workspace_service_principal sp ON sp.id=b.workspace_id
   AND sp.workspace_id=w.id AND sp.organization_id=w.organization_id
   AND sp.status='active' AND 'studio:submit'=ANY(sp.grants)
 JOIN marie_studio.query_plan_templates p ON p.id=b.plan_id AND p.workspace_id=w.id
   AND p.plan_definition=b.plan_snapshot AND p.blueprint_ref='bp.marie.topics-engine:query-plan/topics-issue-investigator'
 JOIN marie_runtime.agent_package_access a ON a.id=b.agent_id AND a.organization_id=b.organization_id
   AND a.visibility='organization' AND a.package_digest=b.package_digest
 JOIN marie_runtime.fabric_groups g ON g.group_id='default' AND g.is_default AND g.is_enabled
 WHERE b.sensor_id=%s AND s.status='active' AND s.sensor_type='schedule'
   AND s.target_job_name='topics_issue_sweep'
   AND s.config='{"subtype":"topics_issue_sweep","cron":"30 * * * *","timezone":"UTC","fabric_group_id":"default"}'::jsonb
"""

EVIDENCE = """
 SELECT j.id::text AS id, j.state::text AS state
 FROM marie_scheduler.job j
 -- The gateway stamps the workspace and principal. Require the saved session too.
 JOIN marie_runtime.agent_message m ON m.id::text=j.data#>>'{metadata,ref_id}' AND m.role='user'
 JOIN marie_runtime.agent_thread t ON t.id=m.thread_id AND t.organization_id=j.organization_id
   AND t.user_id::text=j.data#>>'{metadata,user_id}'
 JOIN marie_runtime.agent_package_sessions p ON p.thread_id=m.thread_id AND p.organization_id=j.organization_id
   AND p.runtime_group_id='default' AND p.agent_id::text=j.data#>>'{metadata,op_params,agent_id}'
 WHERE j.organization_id=%s AND j.name='agent_turn' AND j.id=j.dag_id
   AND j.data#>>'{metadata,ref_type}'='agent_turn' AND j.data#>>'{metadata,organization_id}'=j.organization_id::text
   AND j.state IN ('completed','failed')
   AND j.completed_on >= %s::timestamptz - interval '48 hours' AND j.completed_on < %s
   AND j.data#>>'{metadata,workspace_id}'=%s
   AND j.data#>>'{metadata,service_principal_id}'=%s
   AND j.data#>>'{metadata,fabric_group_id}'='default'
   AND j.data#>>'{metadata,op_params,agent_id}' <> %s
 ORDER BY j.completed_on DESC,j.id DESC LIMIT 32
"""


async def snapshot(
    storage: PostgreSQLSensorStorage, sensor: str, at: datetime
) -> tuple[dict, list]:
    binding = await storage.fetchrow(BINDING, UUID(sensor))
    if not binding:
        raise PermissionError(
            'Topics schedule or approved package changed. Review in Studio.'
        )
    workspace = str(binding['workspace_id'])
    rows = await storage.fetch(
        EVIDENCE,
        binding['organization_id'],
        at,
        at,
        workspace,
        workspace,
        str(binding['agent_id']),
    )
    return binding, rows


@register_sensor(SensorType.SCHEDULE, subtype=TARGET)
class IssueSchedule(ScheduleSensor):
    async def evaluate(self, context: SensorEvaluationContext) -> SensorResult:
        result = await super().evaluate(context)
        if not result.has_run_requests():
            return result
        storage = context.resources['postgres_pool']
        at = datetime.fromisoformat(result.cursor)
        binding, rows = await snapshot(storage, self.sensor_id, at)
        if not rows:
            return SensorResult.skip(
                'No eligible agent turns in the last 48 hours', cursor=result.cursor
            )
        previous = await storage.fetchrow(
            """SELECT evidence,status,package_digest FROM marie_studio.topic_issue_run
               WHERE workspace_id=%s ORDER BY scheduled_at DESC LIMIT 1""",
            binding['workspace_id'],
        )
        if previous and (
            previous['status'] == 'running'
            or (
                previous['status'] == 'verified'
                and previous['evidence'] == rows
                and previous['package_digest'] == binding['package_digest']
            )
        ):
            return SensorResult.skip(
                'Investigation pending or evidence unchanged', cursor=result.cursor
            )
        return result


def packet(rows: list[dict]) -> dict:
    """Use short, run-local references. The receipt maps each reference to a real job."""
    return {
        'findings': [
            {
                'traceId': f'J{i}',
                'symptom': FAILURE if row['state'] == 'failed' else None,
            }
            for i, row in enumerate(rows, 1)
        ]
    }


def bind_plan(plan: dict, agent: str, rows: list[dict]) -> dict:
    """Resolve exactly one evidence input without exposing general interpolation."""
    start, step, finish = plan['nodes']
    if (
        not rows
        or len(rows) > 32
        or step['definition']
        != {
            'method': 'AGENT',
            'endpoint': 'agent_executor://agent/execute',
            'agent_id': agent,
            'task_input': 'topics.issueEvidence',
            'params': {'store_response': True},
        }
        or any(
            node['definition']
            != {'method': 'NOOP', 'endpoint': 'noop://noop', 'params': {}}
            for node in (start, finish)
        )
        or start['dependencies']
        or step['dependencies'] != [start['task_id']]
        or finish['dependencies'] != [step['task_id']]
    ):
        raise ValueError('Invalid Issue investigator plan or input')
    definition = dict(step['definition'])
    del definition['task_input']
    definition['task_description'] = json.dumps(packet(rows), separators=(',', ':'))
    return {'nodes': [start, {**step, 'definition': definition}, finish]}


class IssueAdmission:
    def __init__(
        self, storage: PostgreSQLSensorStorage, repository: AsyncJobRepository
    ) -> None:
        self.storage = storage
        self.repository = repository

    async def get_sensor_job_state(
        self, job: str, sensor: str, key: str, name: str | None
    ) -> str | None:
        row = await self.storage.fetchrow(
            """SELECT r.status FROM marie_studio.topic_issue_run r
            JOIN marie_studio.topic_issue_schedule b USING(workspace_id,organization_id)
            WHERE r.dag_id=%s AND b.sensor_id=%s AND r.scheduled_at=%s""",
            UUID(str(job)),
            UUID(sensor),
            datetime.fromisoformat(key.removeprefix(f'schedule:{sensor}:')),
        )
        return (
            ('active' if row['status'] == 'running' else 'completed') if row else None
        )

    async def submit_sensor_job(self, work: WorkInfo) -> str:
        sensor = work.data['sensor_id']
        at = datetime.fromisoformat(work.data['run_config']['scheduled_at'])
        key = work.data['run_key']
        if (
            work.name != TARGET
            or key != f'schedule:{sensor}:{at.isoformat()}'
            or at.minute != 30
            or at.second
            or at.microsecond
            or at.utcoffset() != timedelta()
            or at > datetime.now(timezone.utc)
        ):
            raise ValueError('Invalid Topics occurrence')
        if await self.get_sensor_job_state(work.id, sensor, key, None):
            return work.id
        b, rows = await snapshot(self.storage, sensor, at)
        agent = str(b['agent_id'])
        workspace = str(b['workspace_id'])
        plan = bind_plan(b['plan_snapshot'], agent, rows)
        work.name = 'extract'
        work.retry_limit = 1
        work.routing_fabric_group_id = 'default'
        work._organization_id = b['organization_id']
        work.data['metadata'] = {
            'planner': 'topics-issue-investigator',
            'project_id': 'topics-issue-investigator',
            'ref_type': 'agent-workflow',
            'ref_id': str(b['plan_id']),
            'agent_packages': [agent],
            'organization_id': str(work._organization_id),
            'workspace_id': workspace,
            'service_principal_id': workspace,
            'fabric_group_id': 'default',
        }
        work._event_plan = instantiate_query_plan(
            plan, work.id, root_is_submission=True
        )
        compiled, jobs = query_plan_work_items(work)
        (agent_job,) = (
            node
            for node in jobs
            if node.data['metadata'].get('on') == 'agent_executor://agent/execute'
        )
        for job in jobs:
            job.dag_id = work.id

        async def receipt(conn: AsyncPostgresConnection) -> None:
            # A concurrent pause or package change must roll back admission too.
            if not await conn.fetchrow(
                BINDING
                + " AND b.package_digest=%s AND b.plan_snapshot=%s FOR SHARE OF b,s,t,w,p",
                UUID(sensor),
                b['package_digest'],
                Jsonb(b['plan_snapshot']),
            ):
                raise PermissionError('Topics authorization changed')
            await conn.execute(
                """INSERT INTO marie_studio.topic_issue_run
                (dag_id,workspace_id,organization_id,job_id,scheduled_at,package_digest,evidence,status)
                SELECT j.dag_id,%s,j.organization_id,j.id,%s,%s,%s,'running' FROM marie_scheduler.job j
                WHERE j.id=%s AND j.dag_id=%s AND j.organization_id=%s
                AND j.data#>>'{metadata,agent_package_digest}'=%s""",
                b['workspace_id'],
                at,
                b['package_digest'],
                Jsonb(rows),
                agent_job.id,
                work.id,
                b['organization_id'],
                b['package_digest'],
            )
            if not await conn.fetchval(
                'SELECT 1 FROM marie_studio.topic_issue_run WHERE dag_id=%s', work.id
            ):
                raise PermissionError('Unverified Topics admission')

        added, _ = await self.repository.create_dag_with_jobs(
            work.id, compiled, jobs, work, transaction_callback=receipt
        )
        if not added and not await self.get_sensor_job_state(
            work.id, sensor, key, None
        ):
            raise ValueError('Conflicting Topics DAG')
        return work.id


class IssueWorker(SensorWorker):
    def accepts_sensor(self, sensor: dict[str, Any]) -> bool:
        return (
            sensor.get('target_job_name') == TARGET
            and sensor.get('sensor_type') == 'schedule'
            and sensor.get('config', {}).get('subtype') == TARGET
        )


def verified_report(rows: list[dict], text: str) -> dict:
    """Check the factual fields again after transport, before displaying narrative."""
    report = json.loads(text)
    failed = [f'J{i}' for i, row in enumerate(rows, 1) if row['state'] == 'failed']
    healthy = [f'J{i}' for i, row in enumerate(rows, 1) if row['state'] == 'completed']
    if (
        not isinstance(report, dict)
        or set(report)
        != {'issues', 'isolatedTraceIds', 'unaffectedTraceIds', 'limitations'}
        or report['isolatedTraceIds'] != (failed if len(failed) == 1 else [])
        or report['unaffectedTraceIds'] != healthy
        or not isinstance(report['limitations'], list)
        or not all(isinstance(s, str) for s in report['limitations'])
    ):
        raise ValueError('Inconsistent report')
    issues = report['issues']
    if not isinstance(issues, list) or len(issues) != int(len(failed) > 1):
        raise ValueError('Incorrect recurrence')
    for issue in issues:
        if (
            not isinstance(issue, dict)
            or set(issue)
            != {'symptom', 'traceIds', 'distinctTraceCount', 'hypothesis', 'nextTest'}
            or issue['symptom'] != FAILURE
            or issue['traceIds'] != failed
            or type(issue['distinctTraceCount']) is not int
            or issue['distinctTraceCount'] != len(failed)
            or any(
                issue[k] is not None and not isinstance(issue[k], str)
                for k in ('hypothesis', 'nextTest')
            )
        ):
            raise ValueError('Inconsistent issue')
    return report


async def finalize(pool: AsyncPostgresConnectionPool) -> None:
    runs = await pool.fetch("""SELECT r.dag_id,r.evidence,j.state,j.output->>'text' AS answer
      FROM marie_studio.topic_issue_run r LEFT JOIN marie_scheduler.job j
      ON j.id=r.job_id AND j.dag_id=r.dag_id AND j.organization_id=r.organization_id
      AND j.data#>>'{metadata,workspace_id}'=r.workspace_id::text
      AND j.data#>>'{metadata,agent_package_digest}'=r.package_digest
      WHERE r.status='running' AND (j.id IS NULL OR j.created_on<now()-interval '4 hours' OR j.state::text IN ('completed','failed','cancelled','expired','skipped')) LIMIT 50""")
    for row in runs:
        report = None
        status = 'failed'
        if row['state'] == 'completed':
            try:
                report = verified_report(row['evidence'], row['answer'])
                status = 'verified'
            except (ValueError, TypeError):
                status = 'invalid'
        await pool.execute(
            """UPDATE marie_studio.topic_issue_run SET status=%s,report=%s,finished_at=now()
            WHERE dag_id=%s AND status='running'""",
            status,
            Jsonb(report) if report else None,
            row['dag_id'],
        )


async def main() -> None:
    """Start a dedicated Marie sensor worker. The gateway owns execution."""
    url = urlparse(os.environ.pop('DATABASE_URL'))
    if url.scheme not in ('postgresql', 'postgres') or not url.hostname:
        raise ValueError('Missing PostgreSQL connection')
    # libpq reads TLS options from the standard PGSSL* variables. Do not discard
    # a DSN's certificate verification settings by silently ignoring them.
    from urllib.parse import parse_qsl

    for name, value in parse_qsl(url.query):
        if name not in ('schema', 'connection_limit', 'pool_timeout'):
            if name not in ('sslmode', 'sslrootcert', 'sslcert', 'sslkey'):
                raise ValueError('Unsupported Topics database option')
            os.environ['PG' + name.upper()] = value
    config = {
        'hostname': url.hostname,
        'port': url.port or 5432,
        'username': unquote(url.username or ''),
        'password': unquote(url.password or ''),
        'database': unquote(url.path[1:]),
        'max_connections': 4,
    }
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(config, autocommit=True)
    jobs = AsyncPostgresConnectionPool()
    await jobs.initialize(config, row_factory=tuple_row, autocommit=True)
    storage = PostgreSQLSensorStorage(pool)
    worker = IssueWorker(
        {'fabric_group_id': 'default'},
        IssueAdmission(storage, AsyncJobRepository(config, pool=jobs)),
    )
    worker.set_storage(storage)
    await worker.start()
    try:
        parent = os.getenv('MARIE_TOPICS_PARENT')
        while worker.is_running() and (not parent or os.getppid() == int(parent)):
            if worker._daemon_task and worker._daemon_task.done():
                raise RuntimeError('Sensor worker exited')
            await finalize(pool)
            await asyncio.sleep(5)
    finally:
        await worker.stop()
        await jobs.close()
        await pool.close()


if __name__ == '__main__':
    asyncio.run(main())
