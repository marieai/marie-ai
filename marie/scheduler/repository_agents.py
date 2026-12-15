"""Resolve saved agent identities at admission and recheck their grants at claim."""

import asyncio
import json
from uuid import UUID

from psycopg.types.json import Jsonb

from deploy.marie_sandbox.agent_package import WORKLOAD, package_root, read_package
from deploy.marie_sandbox.model_contract import model_selection
from deploy.marie_sandbox.protocol import bounded_text
from deploy.marie_sandbox.tool_contract import BOX_TOOLS, effective_tool_ids
from marie.storage.database.postgres_pool import AsyncPostgresConnection

PACKAGE_UNAVAILABLE = (
    'Saved agent runs are unavailable for this organization on the selected runtime.'
)


async def authorized_package(
    conn: AsyncPostgresConnection,
    org: str | UUID,
    agent: UUID,
    *,
    message: UUID | None = None,
    task: str = '',
    job: UUID | None = None,
    fabric_group_id: str | None = None,
) -> str:
    if message is None:
        digest = await conn.fetchval(
            """SELECT package_digest FROM marie_runtime.agent_package_access
                 WHERE id=%s AND organization_id=%s AND visibility='organization'""",
            agent,
            org,
        )
    else:
        digest = await conn.fetchval(
            """SELECT p.manifest_digest FROM marie_runtime.agent_package_sessions p
                 JOIN marie_runtime.agent_thread t ON t.id=p.thread_id AND t.organization_id=p.organization_id
                 JOIN marie_runtime.agent_message m ON m.id=t.pending_turn_id AND m.thread_id=t.id
                 JOIN marie_runtime.agent_package_access a ON a.id=p.agent_id AND a.organization_id=p.organization_id
                 JOIN marie_runtime.organization_membership member ON member.user_id=t.user_id
                   AND member.organization_id=t.organization_id AND member.status='active'
                 WHERE p.organization_id=%s AND p.agent_id=%s AND m.id=%s AND m.role='user'
                   AND (%s::text IS NULL OR p.runtime_group_id=%s)
                   AND m.content=%s AND NOT t.is_archived AND t.pending_job_id IS NOT DISTINCT FROM %s::uuid
                   AND (a.visibility='organization' OR (a.visibility='personal' AND a.created_by_id=t.user_id))""",
            org,
            agent,
            message,
            fabric_group_id,
            fabric_group_id,
            task,
            job,
        )
    if not digest:
        raise PermissionError('Saved agent is unavailable to this run')
    return digest


async def current_tool_binding(
    conn: AsyncPostgresConnection,
    org: str | UUID,
    agent: UUID,
    tool: str,
    from_step: bool,
    fabric_group_id: str | None,
) -> str:
    binding = await conn.fetchval(
        'SELECT marie_runtime.agent_package_tool_allowed(%s,%s,%s,%s,%s)',
        org,
        agent,
        UUID(tool),
        from_step,
        fabric_group_id,
    )
    if not binding:
        raise PermissionError('The selected library tool is unavailable to this run')
    return binding


async def _admit_tools(
    conn: AsyncPostgresConnection,
    org: str | UUID,
    agent: UUID,
    manifest: dict,
    additions: object,
    fabric_group_id: str | None = None,
) -> list[dict]:
    effective = effective_tool_ids(manifest, additions)
    if not effective:
        return []
    if not await conn.fetchval(
        "SELECT to_regprocedure('marie_runtime.agent_package_tool_allowed(uuid,uuid,uuid,boolean,text)') IS NOT NULL"
    ):
        raise ValueError('The runtime tool catalog is unavailable')

    # Admission also runs in the gateway CPU image, without the Strands worker SDK.
    reviewed = {t['toolId'] for t in manifest['tools'] if t.get('requireApproval')}
    bindings = set()
    grants = []
    for ident, from_step in effective.items():
        binding = await current_tool_binding(
            conn, org, agent, ident, from_step, fabric_group_id
        )
        if binding not in BOX_TOOLS and binding not in {
            'get_node_defaults',
            'get_node_types',
        }:
            raise ValueError('No installed handler for the granted tool')
        if binding in bindings:
            raise ValueError('Duplicate model-facing tool name')
        bindings.add(binding)
        grant = {'toolId': ident, 'binding': binding, 'fromStep': from_step}
        if manifest.get('reviewAllTools') or ident in reviewed:
            grant['requireApproval'] = True
        grants.append(grant)
    return grants


async def bind_repository_agent(
    conn: AsyncPostgresConnection,
    job: dict,
    meta: dict,
    op: dict,
    *,
    agent_turn: bool,
    fabric_group_id: str | None,
) -> bool:
    """Replace any caller-supplied digest with the authenticated organization's selection."""
    meta.pop('agent_tool_grants', None)
    meta.pop('agent_package_digest', None)
    meta.pop('agent_model_selection', None)
    agent = op.get('agent_id')
    message = None
    if agent_turn:
        message = UUID(meta['ref_id'])
        # Old installations can serve conversations without an agent package catalog.
        if await conn.fetchval(
            "SELECT to_regclass('marie_runtime.agent_package_sessions') IS NOT NULL"
        ):
            bound = await conn.fetchval(
                """SELECT p.agent_id FROM marie_runtime.agent_package_sessions p
                    JOIN marie_runtime.agent_thread t ON t.id=p.thread_id AND t.organization_id=p.organization_id
                    WHERE t.pending_turn_id=%s AND p.organization_id=%s""",
                message,
                job['organization_id'],
            )
            if bound:
                if (
                    op.keys() - {'task', 'workload', 'agent_id'}
                    or (agent is not None and UUID(str(agent)) != bound)
                    or op.get('workload', 'default') not in ('default', WORKLOAD)
                ):
                    raise ValueError('Conflicting saved agent selection')
                op.update(workload=WORKLOAD, agent_id=str(bound))
                agent = bound
    if op.get('workload') != WORKLOAD:
        return False
    if (
        meta.get('on') != 'agent_executor://agent/execute'
        or op.keys()
        - {'task', 'workload', 'agent_id', 'store_response', 'step_tool_ids'}
        or (agent_turn and 'step_tool_ids' in op)
        or not agent
        or not job.get('organization_id')
        or ('store_response' in op and type(op['store_response']) is not bool)
        or (meta.get('ref_type') == 'agent_turn') != agent_turn
    ):
        raise ValueError('Invalid repository agent submission')
    bounded_text(op.get('task'))
    if not fabric_group_id or not await conn.fetchval(
        "SELECT to_regprocedure('marie_runtime.single_agent_package_enabled(uuid,text)') IS NOT NULL"
    ):
        raise ValueError(PACKAGE_UNAVAILABLE)
    # Withdrawal must serialize with the transaction inserting this job.
    if not await conn.fetchval(
        'SELECT marie_runtime.single_agent_package_enabled(%s::uuid, %s::text)',
        job['organization_id'],
        fabric_group_id,
    ):
        raise ValueError(PACKAGE_UNAVAILABLE)
    agent_id = UUID(str(agent))
    op['agent_id'] = str(agent_id)
    digest = await authorized_package(
        conn,
        job['organization_id'],
        agent_id,
        message=message,
        task=op['task'],
        fabric_group_id=fabric_group_id,
    )
    # A saved row without its immutable files cannot be admitted for execution.
    raw, _ = await asyncio.to_thread(
        read_package, package_root(), str(job['organization_id']), str(agent_id), digest
    )
    manifest = json.loads(raw)
    selection = model_selection(manifest)
    legacy = 'modelSettings' not in manifest and 'output' not in manifest
    if await conn.fetchval(
        "SELECT to_regprocedure('marie_runtime.agent_package_model_allowed(text,text,jsonb,text)') IS NOT NULL"
    ):
        allowed = await conn.fetchval(
            "SELECT marie_runtime.agent_package_model_allowed(%s,%s,%s,%s)",
            fabric_group_id,
            selection['modelId'],
            # Older Studio wheels set temperature in their source, outside the manifest.
            # Check support for its presence without recording a guessed history value.
            Jsonb({'temperature': 0.7} if legacy else selection['modelSettings']),
            'text' if selection['output'] == 'text' else 'schema',
        )
    else:
        # Older installations can still run their pre-capability text packages.
        allowed = legacy
    if not allowed:
        raise ValueError(
            'The saved model or output settings are unavailable on the selected runtime'
        )
    grants = await _admit_tools(
        conn,
        job['organization_id'],
        agent_id,
        manifest,
        op.get('step_tool_ids', []),
        fabric_group_id,
    )
    if grants:
        meta['agent_tool_grants'] = grants
    meta['agent_model_selection'] = selection
    meta['fabric_group_id'] = fabric_group_id
    meta['agent_package_digest'] = digest
    return True
