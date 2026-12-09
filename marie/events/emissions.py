"""Publish bounded event projections in a named executable DAG node's commit."""

from __future__ import annotations

from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from marie.events.access import EventGrant, resolve_event_actor
from marie.events.pattern import transform_input, validate_mapping
from marie.events.publish import publish_organization
from marie.storage.database.postgres_pool import AsyncPostgresConnection


def validate_workflow(config: dict) -> None:
    """Validate a workflow registration before exposing it to execution."""
    allowed = {
        'type',
        'queue',
        'node',
        'planner',
        'publisher_principal_id',
        'target_binding',
        'input',
        'input_path',
        'input_paths',
        'input_template',
    }
    if set(config) - allowed or not all(
        isinstance(config.get(k), str) and config[k].strip()
        for k in ('type', 'queue', 'node', 'planner')
    ):
        raise ValueError('Invalid workflow source registration')
    if not config.get('publisher_principal_id') and not config.get('target_binding'):
        raise ValueError(
            'Workflow emission requires an admitted publisher principal or target binding'
        )
    if 'publisher_principal_id' in config:
        principal = UUID(str(config['publisher_principal_id']))
        if not principal.int:
            raise ValueError('Workflow requires a non-nil publisher principal')
        config['publisher_principal_id'] = str(principal)
    if 'target_binding' in config and (
        not isinstance(config['target_binding'], str) or not config['target_binding']
    ):
        raise ValueError('Expected target admission alias')
    if not any(k in config for k in ('input', 'input_path', 'input_paths')):
        raise ValueError('Workflow emission requires an explicit data projection')
    validate_mapping(config)


async def admit_workflow_event_source(
    conn: AsyncPostgresConnection, registration_id: UUID, grant: EventGrant
) -> dict[str, Any]:
    """Resolve the only executable and owner authorized by a live emit credential."""
    if not grant or 'events:emit' not in grant.scopes:
        raise PermissionError('An active native emitter is required')
    row = await conn.fetchrow(
        """SELECT r.spec,r.source,r.legacy_use_scope
             FROM marie_runtime.event_source_registration r
            WHERE r.id=$1 AND r.organization_id=$2 AND r.kind='workflow'
              AND (r.legacy_use_scope IS NULL OR (r.legacy_use_scope->>'tenant_id')::uuid=$3)
              AND r.enabled AND EXISTS (SELECT FROM marie_runtime.tenant
                WHERE id=$3 AND organization_id=$2 AND status='active' FOR SHARE) FOR SHARE OF r""",
        registration_id,
        grant.organization_id,
        grant.tenant_id,
    )
    if not row:
        raise LookupError('Workflow source is unavailable')
    config, source, restriction = row
    workspace = (
        UUID(restriction['workspace_id'])
        if restriction and restriction.get('workspace_id')
        else None
    )
    if not restriction:
        workspace = grant.workspace_id
    if (
        config.get('publisher_principal_id') != str(grant.principal_id)
        or not grant.allows(source)
        or grant.workspace_id is not None
        and workspace != grant.workspace_id
    ):
        raise PermissionError('Credential is outside the registered workflow scope')
    return dict(
        queue=config['queue'],
        planner=config['planner'],
        organization_id=str(grant.organization_id),
        tenant_id=str(grant.tenant_id),
        workspace_id=str(workspace) if workspace else None,
        credential_id=str(grant.credential_id),
        registration_id=str(registration_id),
    )


async def emit_workflow_completion(
    conn: AsyncPostgresConnection,
    queue: str,
    job_id: str,
    dag_id: UUID,
    data: dict,
    output: dict | None,
) -> None:
    """Append active events from the job row returned by the fenced transition."""
    meta = data.get('metadata') or {}
    try:
        org = UUID(meta['organization_id'])
        tenant = UUID(meta['tenant_id']) if meta.get('tenant_id') else None
        workspace = UUID(meta['workspace_id']) if meta.get('workspace_id') else None
    except (KeyError, TypeError, ValueError, AttributeError):
        return
    registrations = await conn.fetch(
        """SELECT r.id,r.alias,r.source,r.spec FROM marie_runtime.event_source_registration r
            WHERE r.enabled AND r.kind='workflow' AND r.organization_id=$1
              AND (r.legacy_use_scope IS NULL OR (r.legacy_use_scope->>'tenant_id')::uuid=$2)
              AND (r.legacy_use_scope->>'workspace_id' IS NULL OR (r.legacy_use_scope->>'workspace_id')::uuid=$3)
              AND r.spec->>'queue'=$4 AND r.spec->>'planner'=$5 AND r.spec->>'node'=$6
              AND ($2::uuid IS NULL OR EXISTS (SELECT FROM marie_runtime.tenant
                  WHERE id=$2 AND organization_id=$1 AND status='active' FOR SHARE))
            ORDER BY r.id FOR SHARE OF r""",
        org,
        tenant,
        workspace,
        queue,
        meta.get('planner'),
        meta.get('name'),
    )
    for registration_id, name, source, registration in registrations:
        origin = {}
        if data.get('event_binding'):
            if registration.get('target_binding') != data['event_binding']:
                continue
            reserved = uuid5(
                NAMESPACE_URL,
                f"marie:sensor:{data.get('sensor_id')}:{data.get('run_key')}",
            )
            if str(reserved) != str(dag_id):
                continue
            origin = data['event_origin']
        else:
            if data.get('event_source_registration_id') != str(registration_id):
                continue
            grant = await resolve_event_actor(
                conn, data['event_credential_id'], 'events:emit'
            )
            if (
                not grant
                or grant.organization_id != org
                or grant.tenant_id != tenant
                or grant.workspace_id is not None
                and grant.workspace_id != workspace
                or registration.get('publisher_principal_id') != str(grant.principal_id)
                or not grant.allows(source)
            ):
                continue
        depth = origin.get('depth', 0) + 1
        if depth > 16:
            raise ValueError('Workflow event chain exceeds maximum depth')
        projection = transform_input(
            registration,
            {
                'output': output or {},
                'input': data.get('run_config') or {},
                'job_id': str(job_id),
                'dag_id': str(dag_id),
            },
        )
        if not isinstance(projection, dict):
            raise ValueError('Workflow event projection must produce an object')
        identity = str(uuid5(UUID(str(dag_id)), f'{job_id}/{name}'))
        extensions = {
            'mariedepth': depth,
            'producerjobid': str(job_id),
            'producerdagid': str(dag_id),
        }
        if origin:
            extensions.update(
                causationid=origin['id'], causationsource=origin['source']
            )
        await publish_organization(
            conn,
            organization_id=org,
            tenant_id=tenant,
            workspace_id=workspace,
            source=source,
            type=registration['type'],
            id=identity,
            data=projection,
            correlationid=origin.get('correlationid') or str(dag_id),
            extensions=extensions,
        )
