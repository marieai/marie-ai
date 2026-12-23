"""Bind an agent's model to its scheduled job when admitting the workflow."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from deploy.marie_sandbox.protocol import model_name
from deploy.marie_sandbox.workload_contract import contract_for
from marie.scheduler.repository_agents import bind_repository_agent
from marie.storage.database.postgres_pool import AsyncPostgresConnection


def requires_agent_claim(ref_type: str | None, workload: str | None) -> bool:
    """Require a sandbox claim even before the first attempt records one."""
    return ref_type == 'agent_turn' or workload == 'repository-agent'


@asynccontextmanager
async def bind_agent_submission(
    conn: AsyncPostgresConnection,
    jobs: list[dict],
    *,
    metadata: dict,
    has_routes: bool,
    fabric_group_id: str | None,
    schema: str,
) -> AsyncIterator[UUID | None]:
    """Bind models before job insertion and attach the inserted job to its pending message."""
    thread_id = None
    is_turn = metadata.get('ref_type') == 'agent_turn'
    if is_turn:
        if metadata.get('planner') != 'agent_turn' or len(jobs) != 1 or has_routes:
            raise ValueError('Expected a single scheduled agent turn')
        child = jobs[0]['data']['metadata']
        if child.get('ref_type') != 'agent_turn' or child.get('ref_id') != metadata.get(
            'ref_id'
        ):
            raise PermissionError('Unavailable agent turn')
        thread_id = await conn.fetchval(
            """SELECT id FROM marie_runtime.agent_thread
               WHERE pending_turn_id=%s AND organization_id=%s
                 AND pending_job_id IS NULL AND NOT is_archived
               FOR UPDATE""",
            UUID(metadata['ref_id']),
            jobs[0]['organization_id'],
        )
        if not thread_id:
            raise PermissionError('Unavailable agent turn')

    await bind_agent_models(
        conn, jobs, agent_turn=is_turn, fabric_group_id=fabric_group_id
    )
    yield thread_id
    if is_turn:
        await _bind_pending_turn(conn, jobs[0], schema)


async def _bind_pending_turn(
    conn: AsyncPostgresConnection, job: dict, schema: str
) -> None:
    """Claim the reserved message atomically with insertion of its new job."""
    if not await conn.fetchval(
        f"""UPDATE marie_runtime.agent_thread t SET pending_job_id=j.id
           FROM marie_runtime.agent_message m, {schema}.job j
           WHERE j.id=%s AND j.dag_id=%s AND j.organization_id=t.organization_id
             AND (j.data->'metadata'->>'ref_id')::uuid=m.id
             AND j.data->'metadata'->>'ref_type'='agent_turn'
             AND t.pending_job_id IS NULL
             AND t.pending_turn_id=m.id AND m.thread_id=t.id
             AND m.role='user' AND m.content=j.data#>>'{{metadata,op_params,task}}' AND NOT t.is_archived
             AND EXISTS (SELECT FROM marie_runtime.organization_membership member
                         WHERE member.user_id=t.user_id AND member.organization_id=t.organization_id
                           AND member.status='active')
           RETURNING true""",
        job['id'],
        job['dag_id'],
    ):
        raise PermissionError('Unavailable agent turn')


async def bind_agent_models(
    conn: AsyncPostgresConnection,
    jobs: list[dict],
    *,
    agent_turn: bool = False,
    fabric_group_id: str | None = None,
) -> None:
    pending = []
    for job in jobs:
        meta = (job.get('data') or {}).get('metadata') or {}
        meta.pop('agent_member_bundle', None)
        meta.pop('agent_composition_run', None)
        op = meta.get('op_params')
        if (
            isinstance(op, dict)
            and (
                op.get('workload') == 'repository-agent'
                or (agent_turn and meta.get('ref_type') == 'agent_turn')
            )
            and await bind_repository_agent(
                conn,
                job,
                meta,
                op,
                agent_turn=agent_turn,
                fabric_group_id=fabric_group_id,
            )
        ):
            if 'agent_member_bundle' in meta:
                bundle = meta['agent_member_bundle']
                specialists = 'composition' not in bundle or any(
                    len(m['path']) > 1 for m in bundle['members']
                )
                if specialists and os.getenv(
                    'MARIE_AGENT_SPECIALISTS_ENABLED', 'true'
                ).strip().lower() not in ('true', '1', 'yes', 'on'):
                    raise ValueError('Specialist admission is disabled')
                if any(
                    not row['description']
                    for row in meta['agent_member_bundle']['members']
                ):
                    raise ValueError(
                        'Describe when to call each specialist before running'
                    )
            continue
        meta.pop('agent_tool_grants', None)
        if (
            isinstance(op, dict)
            and ('step_tool_ids' in op or 'member_tool_ids' in op)
            and meta.get('on')
            in (
                'agent_executor://agent/execute',
                'agent_executor://agent/execute-reviewed',
            )
        ):
            raise ValueError('Step tool additions require a saved agent step')
        meta.pop('agent_package_digest', None)
        meta.pop('agent_model_selection', None)
        contract = contract_for(
            op.get('workload', 'default') if isinstance(op, dict) else None
        )
        if (
            meta.get('on')
            not in (
                'agent_executor://agent/execute',
                'agent_executor://agent/execute-reviewed',
            )
            or not isinstance(op, dict)
            or 'task' not in op
            or not contract.model
            or op.keys()
            - {'task', 'model', 'agent_id', 'workload', 'store_response'}
            - contract.task_fields
        ):
            continue
        meta.pop('agent_model_source', None)
        if 'model' in op and not op.get('agent_id') and not agent_turn:
            model_name(op['model'])
        else:
            pending.append((job, meta, op))
    if not pending:
        return
    catalog = await conn.fetchval(
        "SELECT to_regclass('marie_runtime.agent_model_default') IS NOT NULL"
    )
    default = (
        await conn.fetchval('SELECT model FROM marie_runtime.agent_model_default')
        if catalog
        else None
    )
    for job, meta, op in pending:
        agent_id = op.pop('agent_id', None)
        actor = None
        if agent_turn:
            thread = await conn.fetchrow(
                """SELECT t.assistant_id, t.user_id FROM marie_runtime.agent_thread t
                   JOIN marie_runtime.agent_message m ON m.thread_id=t.id AND m.id=t.pending_turn_id
                   JOIN marie_runtime.organization_membership members
                     ON members.user_id=t.user_id AND members.organization_id=t.organization_id
                   WHERE t.pending_turn_id=%s AND t.organization_id=%s AND NOT t.is_archived
                     AND m.role='user' AND m.content=%s AND members.status='active'""",
                UUID(meta['ref_id']),
                job['organization_id'],
                op['task'],
            )
            if thread is None:
                raise PermissionError('Unavailable agent turn')
            agent_id, actor = thread
        if not catalog:
            if agent_id:
                raise ValueError('Install the Marie AI runtime agent model catalog')
            continue  # Independent installations can supply a model with the agent.
        model = None
        if agent_id:
            agent = await conn.fetchrow(
                """SELECT model FROM marie_runtime.agent_model_overrides WHERE id=%s
                   AND (visibility='system' OR (organization_id=%s AND
                        (visibility='organization' OR (visibility='personal' AND created_by_id=%s))))""",
                UUID(str(agent_id)),
                job.get('organization_id'),
                actor,
            )
            if agent is None:
                raise ValueError('Selected agent is unavailable to this run')
            (model,) = agent
        if not (model or default):
            if not agent_id and not agent_turn:
                continue  # The executing agent can own its model in its YAML or Python definition.
            raise ValueError(
                'Set a model on the agent or in Studio AI Settings (Chat assistant and agent execution or system default)'
            )
        op['model'] = model_name(model or default)
        if not model:
            meta['agent_model_source'] = 'default'
