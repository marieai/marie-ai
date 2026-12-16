"""Resolve saved agent identities at admission and recheck their grants at claim."""

import asyncio
import json
import os
from uuid import UUID

from deploy.marie_sandbox.model_contract import model_selection
from marie.scheduler.attempt_store import digest as content_digest
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from psycopg.types.json import Jsonb

from deploy.marie_sandbox.agent_package import WORKLOAD, package_root, read_package
from deploy.marie_sandbox.protocol import bounded_text
from deploy.marie_sandbox.tool_contract import (
    BOX_TOOLS,
    effective_tool_ids,
    step_ids,
    tool_id,
)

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


async def _admit_model(
    conn: AsyncPostgresConnection, manifest: dict, fabric_group_id: str
) -> dict:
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
    return selection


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
    meta.pop('agent_member_bundle', None)
    meta.pop('agent_composition_run', None)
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
        - {
            'task',
            'workload',
            'agent_id',
            'store_response',
            'step_tool_ids',
            'member_tool_ids',
        }
        or (agent_turn and ('step_tool_ids' in op or 'member_tool_ids' in op))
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
    selection = await _admit_model(conn, manifest, fabric_group_id)
    grants = await _admit_tools(
        conn,
        job['organization_id'],
        agent_id,
        manifest,
        op.get('step_tool_ids', []),
        fabric_group_id,
    )
    reviewed = any(g.get('requireApproval') for g in grants)
    bundle = None
    if manifest.get('members') or 'member_tool_ids' in op:
        bundle = await _admit_members(
            conn,
            str(job['organization_id']),
            manifest,
            digest,
            fabric_group_id,
            grants,
            op.get('member_tool_ids', []),
        )
        reviewed |= any(
            g.get('requireApproval') for row in bundle['members'] for g in row['grants']
        )
    if bundle and 'composition' in bundle:
        reviewed |= any(n.get('review') for n in bundle['composition'].get('nodes', []))
    if reviewed and os.getenv(
        'MARIE_AGENT_TOOL_REVIEW_ENABLED', 'true'
    ).strip().lower() not in ('1', 'true', 'yes', 'on'):
        raise ValueError('New runs requiring tool review are disabled')
    if bundle:
        meta['agent_member_bundle'] = bundle
    if grants:
        meta['agent_tool_grants'] = grants
    meta['agent_model_selection'] = selection
    meta['fabric_group_id'] = fabric_group_id
    meta['agent_package_digest'] = digest
    return True


def _member_targets(additions: object) -> dict[tuple[str, ...], list[str]]:
    if not isinstance(additions, list) or len(additions) > 32:
        raise ValueError('Invalid member tool additions')
    targets = {}
    for entry in additions:
        if not isinstance(entry, dict) or entry.keys() != {'path', 'toolIds'}:
            raise ValueError('Invalid member tool target')
        if not isinstance(entry['path'], list):
            raise ValueError('Invalid member path')
        path = tuple(tool_id(value) for value in entry['path'])
        ids = step_ids(entry['toolIds'])
        if not 1 <= len(path) <= 8 or not ids or path in targets:
            raise ValueError('Unknown or repeated member tool target')
        targets[path] = ids
    return targets


async def _admit_members(
    conn: AsyncPostgresConnection,
    org: str,
    root: dict,
    root_digest: str,
    group: str,
    root_grants: list[dict],
    additions: object,
) -> dict:
    targets = _member_targets(additions)
    if not root.get('members'):
        raise ValueError('Member tool additions require a composition')
    packages: dict[str, tuple[str, dict, dict]] = {}
    members: list[dict] = []

    async def visit(
        parent: dict,
        path: tuple[str, ...],
        ancestors: set[str],
        unlocked: bool,
        denied: set[str],
        reviewed: set[str],
        review_all: bool,
    ) -> None:
        denied = denied | {t['toolId'] for t in parent['tools'] if not t['enabled']}
        reviewed = reviewed | {
            t['toolId'] for t in parent['tools'] if t.get('requireApproval')
        }
        review_all = review_all or parent.get('reviewAllTools', False)
        for edge in parent.get('members', []):
            child = edge['agentId']
            if child in ancestors:
                raise ValueError('Recursive agent membership')
            if len(path) >= 8 or len(members) >= 32:
                raise ValueError('Agent member roster exceeds its limits')
            if child not in packages:
                pin = await authorized_package(conn, org, UUID(child))
                raw, _ = await asyncio.to_thread(
                    read_package, package_root(), org, child, pin
                )
                manifest = json.loads(raw)
                if 'composition' in manifest:
                    raise ValueError('A member must be a single agent')
                selection = await _admit_model(conn, manifest, group)
                packages[child] = pin, manifest, selection
            pin, manifest, selection = packages[child]
            occurrence = (*path, edge['id'])
            step = targets.pop(occurrence, [])
            allow = unlocked and manifest.get('allowStepTools', False)
            if step and not allow:
                raise ValueError('Member step tools are locked')
            grants = await _admit_tools(
                conn, org, UUID(child), manifest, edge['toolIds'] + step, group
            )
            for grant in grants:
                ident = grant['toolId']
                if ident in denied:
                    raise PermissionError('An enclosing agent disabled a member tool')
                if review_all or ident in reviewed:
                    grant['requireApproval'] = True
            members.append(
                {
                    'path': list(occurrence),
                    'agentId': child,
                    'name': edge['name'],
                    'description': edge.get('description'),
                    'manifestDigest': pin,
                    'model': selection,
                    'grants': grants,
                    'compositionToolIds': edge['toolIds'],
                    'stepToolIds': step,
                    'allowStepTools': allow,
                }
            )
            await visit(
                manifest,
                occurrence,
                ancestors | {child},
                allow,
                denied,
                reviewed,
                review_all,
            )

    await visit(
        root,
        (),
        {root['agentId']},
        root.get('allowStepTools', False),
        set(),
        set(),
        False,
    )
    if targets:
        raise ValueError('Unknown member path')
    body = {
        'organizationId': org,
        'runtimeGroup': group,
        'rootDigest': root_digest,
        'rootGrants': root_grants,
        'members': members,
    }
    if 'composition' in root:
        from marie.agent_composition import build_composition

        spec = root['composition']
        if root_grants or not await conn.fetchval(
            "SELECT to_regprocedure('marie_runtime.agent_composition_enabled(uuid,text,text)') IS NOT NULL"
        ):
            raise ValueError(
                'Composition requires a qualified runtime and member-only tools'
            )
        capacity = await conn.fetchval(
            'SELECT marie_runtime.agent_composition_timeout(%s::text)', group
        )
        outputs = {
            m['path'][0]: m['model']['output'] for m in members if len(m['path']) == 1
        }
        build_composition(root['members'], spec, outputs=outputs, seconds=capacity or 0)
        features = [spec['kind']]
        if any('when' in edge for edge in spec.get('edges', [])):
            features.append('routes')
        if any(n.get('review') for n in spec.get('nodes', [])):
            features.append('member_review')
        if any(g.get('requireApproval') for m in members for g in m['grants']):
            features.append('tool_review')
        for feature in features:
            if not await conn.fetchval(
                'SELECT marie_runtime.agent_composition_enabled(%s::uuid,%s::text,%s::text)',
                org,
                group,
                feature,
            ):
                raise ValueError(f'Runtime unavailable for {feature}')
        body['composition'] = spec
    return {**body, 'digest': content_digest(body)}


async def load_member_package(
    conn: AsyncPostgresConnection,
    *,
    org: str,
    group: str,
    bundle: dict,
    expected_digest: str,
    path: list[str],
) -> tuple[bytes, bytes, list[dict]]:
    """Reopen an exact occurrence using the admission digest and current access."""
    body = {key: value for key, value in bundle.items() if key != 'digest'}
    if (
        not path
        or body.get('organizationId') != org
        or body.get('runtimeGroup') != group
        or bundle.get('digest') != expected_digest
        or content_digest(body) != expected_digest
    ):
        raise PermissionError('Invalid admitted member bundle')
    by_path = {tuple(entry['path']): entry for entry in body['members']}
    for depth in range(1, len(path) + 1):
        row = by_path.get(tuple(path[:depth]))
        if not row:
            raise PermissionError('Unknown member path')
        agent_id = UUID(row['agentId'])
        await authorized_package(conn, org, agent_id)
    raw, wheel = await asyncio.to_thread(
        read_package, package_root(), org, row['agentId'], row['manifestDigest']
    )
    for grant in row['grants']:
        current = await current_tool_binding(
            conn, org, agent_id, grant['toolId'], grant['fromStep'], group
        )
        if current != grant['binding']:
            raise PermissionError('Member tool binding changed')
    return raw, wheel, row['grants']
