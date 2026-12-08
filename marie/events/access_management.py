"""Manage tenant application grants through authenticated Studio administration."""

from __future__ import annotations

from uuid import UUID

import psycopg
from fastapi import APIRouter, HTTPException, Request

from marie.events.access import grant_parameters

# Restrict the editable inventory to tenant-level grants. A workspace grant
# remains controlled by its original provisioning path.
_GRANTS = """
    SELECT jsonb_build_object(
        'id',g.id,'scopes',g.scopes,'enabled',g.enabled,'operator_disabled',g.operator_disabled,
        'sources',COALESCE((SELECT jsonb_agg(s.source ORDER BY s.source)
            FROM marie_runtime.event_access_source s WHERE s.grant_id=g.id AND NOT s.subtree),'[]'::jsonb),
        'source_subtrees',COALESCE((SELECT jsonb_agg(s.source ORDER BY s.source)
            FROM marie_runtime.event_access_source s WHERE s.grant_id=g.id AND s.subtree),'[]'::jsonb),
        'key_ids',COALESCE((SELECT jsonb_agg(k.id ORDER BY k.id)
            FROM marie_runtime.event_credential_binding b JOIN marie_studio.api_key k ON k.id=b.api_key_id
            WHERE b.grant_id=g.id AND k.organization_id=t.organization_id AND k.user_id=g.user_id),'[]'::jsonb)
    ) AS descriptor
    FROM marie_runtime.event_access_grant g JOIN marie_runtime.tenant t ON t.id=g.tenant_id
    WHERE t.organization_id=$1 AND t.id=$2 AND t.status='active' AND g.workspace_id IS NULL
"""

_KEYS = """
    SELECT jsonb_build_object('id',k.id,'name',COALESCE(k.name,'Unnamed key'),'enabled',k.enabled) AS descriptor
    FROM marie_studio.api_key k JOIN marie_runtime.tenant t ON t.organization_id=k.organization_id
    JOIN marie_studio."user" u ON u.id=k.user_id AND u.is_active
    JOIN marie_studio.organization_membership m ON m.user_id=k.user_id
      AND m.organization_id=k.organization_id AND m.status='active'
    LEFT JOIN marie_runtime.event_credential_binding b ON b.api_key_id=k.id
    LEFT JOIN marie_runtime.event_access_grant g ON g.id=b.grant_id
    WHERE t.organization_id=$1 AND t.id=$2 AND t.status='active' AND k.key_type IN ('mau','mas')
      AND (b.api_key_id IS NULL OR (g.tenant_id=t.id AND g.user_id=k.user_id AND g.workspace_id IS NULL))
"""


def _studio_owner(access) -> tuple[UUID, UUID]:
    if access.grant is not None or not access.operator.startswith('studio:'):
        raise HTTPException(403, 'Studio administration is required')
    return access.owner


def register_access_routes(routes: APIRouter, studio_access) -> None:
    """Register key inventory, policy replacement and revocation for Studio owners."""
    from marie.events.gateway import _object

    @routes.get('/access')
    async def list_access(access=studio_access) -> dict:
        owner = _studio_owner(access)
        return await access.router.pool.fetchval(
            f"""SELECT jsonb_build_object(
                'keys',(SELECT coalesce(jsonb_agg(descriptor ORDER BY descriptor->>'name',descriptor->>'id'),'[]'::jsonb) FROM ({_KEYS}) k),
                'grants',(SELECT coalesce(jsonb_agg(descriptor ORDER BY descriptor->>'id'),'[]'::jsonb) FROM ({_GRANTS}) g))""",
            *owner,
        )

    @routes.put('/access/keys/{key_id}')
    async def put_key(key_id: UUID, request: Request, access=studio_access) -> dict:
        org, tenant = _studio_owner(access)
        body = await _object(request)
        if (
            set(body) - {'scopes', 'sources', 'source_subtrees'}
            or 'scopes' not in body
            or any(
                not isinstance(value, list)
                or not all(isinstance(item, str) for item in value)
                for value in body.values()
            )
        ):
            raise HTTPException(
                400,
                'Expected scopes and optional sources and source_subtrees as string lists',
            )
        parameters = grant_parameters(
            org,
            tenant,
            key_id,
            None,
            None,
            body['scopes'],
            body.get('sources', []),
            body.get('source_subtrees', []),
        )
        try:
            async with access.router.pool.acquire() as conn, conn.transaction():
                principal = await conn.fetchval(
                    'SELECT marie_runtime.put_event_access_grant($1,$2,$3,$4,$5,$6,$7)',
                    *parameters,
                )
                return await conn.fetchval(
                    _GRANTS + ' AND g.id=$3', org, tenant, principal
                )
        except psycopg.Error as exc:
            if exc.sqlstate == 'P0423':
                raise HTTPException(
                    403, 'This grant was disabled by a platform operator'
                ) from exc
            if exc.sqlstate == 'P0422':
                raise HTTPException(
                    409, 'Restore the saved policy before editing this grant'
                ) from exc
            if exc.sqlstate == 'P0403':
                raise HTTPException(
                    403, 'Source namespace requires platform authorization'
                ) from exc
            if exc.sqlstate == 'P0404':
                raise HTTPException(
                    404, 'Studio key unavailable for this tenant'
                ) from exc
            if exc.sqlstate in {'P0409', '42501'}:
                raise HTTPException(
                    409, 'Key or event source conflicts with an existing registration'
                ) from exc
            raise

    @routes.post('/access/{principal_id}/revoke')
    async def revoke(principal_id: UUID, access=studio_access) -> dict:
        org, tenant = _studio_owner(access)
        disabled = await access.router.pool.fetchval(
            """UPDATE marie_runtime.event_access_grant g SET enabled=false,updated_at=now()
            FROM marie_runtime.tenant t WHERE t.organization_id=$1 AND t.id=$2 AND t.status='active'
              AND g.tenant_id=t.id AND g.workspace_id IS NULL AND g.id=$3 RETURNING g.id""",
            org,
            tenant,
            principal_id,
        )
        if disabled is None:
            raise HTTPException(404, 'Grant unavailable for this tenant')
        return {'id': str(disabled), 'enabled': False}
