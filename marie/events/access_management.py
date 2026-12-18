"""Manage organization application grants for authenticated organization administrators."""

from __future__ import annotations

from hashlib import sha256
from secrets import token_urlsafe
from uuid import UUID

import psycopg
from fastapi import APIRouter, HTTPException, Request, Response

from marie.events.access import grant_parameters

_GRANTS = """
    SELECT jsonb_build_object(
        'id',g.id,'scopes',g.scopes,'enabled',g.enabled,'operator_disabled',g.operator_disabled,
        'sources',g.sources,
        'key_ids',COALESCE((SELECT jsonb_agg(k.id ORDER BY k.id)
            FROM marie_runtime.event_credential_binding b JOIN marie_runtime.event_credential k ON k.id=b.api_key_id
            WHERE b.grant_id=g.id AND k.organization_id=g.organization_id AND k.user_id=g.user_id),'[]'::jsonb)
    ) AS descriptor
    FROM marie_runtime.event_access_grant g
    WHERE g.organization_id=$1
"""

_KEYS = """
    SELECT jsonb_build_object('id',k.id,'name',COALESCE(k.name,'Unnamed key'),'enabled',k.enabled) AS descriptor
    FROM marie_runtime.event_credential k
    JOIN marie_runtime."user" u ON u.id=k.user_id AND u.is_active
    JOIN marie_runtime.organization_membership m ON m.user_id=k.user_id
      AND m.organization_id=k.organization_id AND m.status='active'
    LEFT JOIN marie_runtime.event_credential_binding b ON b.api_key_id=k.id
    LEFT JOIN marie_runtime.event_access_grant g ON g.id=b.grant_id
    WHERE k.organization_id=$1
      AND (b.api_key_id IS NULL OR (g.organization_id=k.organization_id AND g.user_id=k.user_id))
"""


def register_access_routes(routes: APIRouter, delegated_management) -> None:
    """Register key inventory, policy replacement and revocation for organization administrators."""
    from marie.events.gateway import _object

    @routes.post('/access/credentials')
    async def issue_credential(
        request: Request, response: Response, access=delegated_management
    ) -> dict:
        body = await _object(request)
        name = body.get('name')
        if (
            set(body) != {'name'}
            or not isinstance(name, str)
            or not 1 <= len(name.strip()) <= 255
        ):
            raise HTTPException(400, 'Expected an event credential name')
        actor = UUID(access.operator.removeprefix('user:'))
        token = 'mev_' + token_urlsafe(41)[:54]
        identifier = await access.router.pool.fetchval(
            '''INSERT INTO marie_runtime.event_credential(organization_id,user_id,name,key_hash)
               SELECT m.organization_id,m.user_id,$3,$4 FROM marie_runtime.organization_membership m
               JOIN marie_runtime."user" u ON u.id=m.user_id AND u.is_active
               WHERE m.organization_id=$1 AND m.user_id=$2 AND m.status='active' AND m.role IN ('owner','admin')
               RETURNING id''',
            access.organization_id,
            actor,
            name.strip(),
            sha256(token.encode('ascii')).hexdigest(),
        )
        if not identifier:
            raise HTTPException(403, 'Active organization administrator required')
        response.headers['Cache-Control'] = 'no-store'
        return {'id': str(identifier), 'key': token}

    @routes.get('/access')
    async def list_access(access=delegated_management) -> dict:
        org = access.organization_id
        return await access.router.pool.fetchval(
            f"""SELECT jsonb_build_object(
                'keys',(SELECT coalesce(jsonb_agg(descriptor ORDER BY descriptor->>'name',descriptor->>'id'),'[]'::jsonb) FROM ({_KEYS}) k),
                'grants',(SELECT coalesce(jsonb_agg(descriptor ORDER BY descriptor->>'id'),'[]'::jsonb) FROM ({_GRANTS}) g))""",
            org,
        )

    @routes.put('/access/keys/{key_id}')
    async def put_key(
        key_id: UUID, request: Request, access=delegated_management
    ) -> dict:
        org = access.organization_id
        body = await _object(request)
        if (
            set(body) - {'scopes', 'sources'}
            or 'scopes' not in body
            or any(
                not isinstance(value, list)
                or not all(isinstance(item, str) for item in value)
                for value in body.values()
            )
        ):
            raise HTTPException(
                400,
                'Expected scopes and optional sources as string lists',
            )
        parameters = grant_parameters(
            org,
            key_id,
            None,
            body['scopes'],
            body.get('sources', []),
        )
        try:
            async with access.router.pool.acquire() as conn, conn.transaction():
                principal = await conn.fetchval(
                    'SELECT marie_runtime.put_event_access_grant($1,$2,$3,$4,$5)',
                    *parameters,
                )
                return await conn.fetchval(_GRANTS + ' AND g.id=$2', org, principal)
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
                    404, 'API key unavailable for this organization'
                ) from exc
            if exc.sqlstate in {'P0409', '42501'}:
                raise HTTPException(
                    409, 'Key or event source conflicts with an existing registration'
                ) from exc
            raise

    @routes.post('/access/{principal_id}/revoke')
    async def revoke(principal_id: UUID, access=delegated_management) -> dict:
        org = access.organization_id
        disabled = await access.router.pool.fetchval(
            """UPDATE marie_runtime.event_access_grant g SET enabled=false,updated_at=now()
            WHERE g.organization_id=$1 AND g.id=$2 RETURNING g.id""",
            org,
            principal_id,
        )
        if disabled is None:
            raise HTTPException(404, 'Grant unavailable for this organization')
        return {'id': str(disabled), 'enabled': False}
