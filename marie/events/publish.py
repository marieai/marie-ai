"""Publish to the scheduler event log inside the producer's transaction."""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict, Unpack
from uuid import UUID

from marie.events.envelope import Entry, InvalidEvent, decode_entries
from marie.events.json_codec import dumps
from marie.storage.database.postgres_pool import AsyncPostgresConnection


class EventConflict(ValueError):
    """An occurrence identity already has different content."""


async def publish_entries(
    conn: AsyncPostgresConnection,
    organization_id: UUID,
    tenant_id: UUID | None,
    entries: list[Entry],
    *,
    workspace_id: UUID | None = None,
) -> list[dict[str, Any]]:
    """Append validated members atomically; the caller owns the transaction."""
    valid = [entry.wire for entry in entries if entry.error is None]
    if valid:
        await conn.execute(
            'SELECT marie_scheduler.event_bus_lock_entries($1, $2, $3::jsonb)',
            organization_id,
            tenant_id,
            '[' + ','.join(valid) + ']',
        )
    results = []
    for index, entry in enumerate(entries):
        if entry.error:
            results.append({'index': index, 'status': 'invalid', 'error': entry.error})
            continue
        row = await conn.fetchval(
            'SELECT to_jsonb(receipt) FROM marie_scheduler.event_bus_publish($1, $2, $3::jsonb, $4) receipt',
            organization_id,
            tenant_id,
            entry.wire,
            workspace_id,
        )
        results.append(
            dict(
                row,
                index=index,
                source=entry.envelope['source'],
                id=entry.envelope['id'],
            )
        )
    return results


class _Occurrence(TypedDict):
    source: str
    type: str
    id: str
    data: NotRequired[dict[str, Any] | None]
    subject: NotRequired[str | None]
    correlationid: NotRequired[str | None]
    extensions: NotRequired[dict[str, Any] | None]


async def publish_platform(
    conn: AsyncPostgresConnection, **event: Unpack[_Occurrence]
) -> dict[str, Any]:
    """Append a deployment-owned occurrence without tenant ownership."""
    return await emit(conn, scope='PLATFORM', **event)


async def publish_organization(
    conn: AsyncPostgresConnection,
    *,
    organization_id: UUID,
    tenant_id: UUID | None = None,
    workspace_id: UUID | None = None,
    **event: Unpack[_Occurrence],
) -> dict[str, Any]:
    """Append an organization occurrence with any authenticated business context."""
    return await emit(
        conn,
        scope='ORGANIZATION',
        organization_id=organization_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        **event,
    )


async def publish_tenant(
    conn: AsyncPostgresConnection,
    *,
    organization_id: UUID,
    tenant_id: UUID,
    workspace_id: UUID | None = None,
    **event: Unpack[_Occurrence],
) -> dict[str, Any]:
    """Append an occurrence owned by an active organization and tenant."""
    return await emit(
        conn,
        scope='TENANT',
        organization_id=organization_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        **event,
    )


async def emit(
    conn: AsyncPostgresConnection,
    *,
    scope: Literal['PLATFORM', 'TENANT', 'ORGANIZATION'] = 'TENANT',
    organization_id: UUID | None = None,
    tenant_id: UUID | None = None,
    source: str,
    type: str,
    id: str,
    data: dict[str, Any] | None = None,
    subject: str | None = None,
    correlationid: str | None = None,
    workspace_id: UUID | None = None,
    extensions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one stable domain occurrence, joining any existing transaction."""
    if scope == 'PLATFORM':
        if any(
            owner is not None for owner in (organization_id, tenant_id, workspace_id)
        ):
            raise InvalidEvent(
                'Platform events cannot have organization, tenant or workspace ownership'
            )
    elif scope == 'ORGANIZATION':
        if organization_id is None:
            raise InvalidEvent('Organization events require an organization')
    elif scope != 'TENANT' or organization_id is None or tenant_id is None:
        raise InvalidEvent('Tenant events require an organization and tenant')
    event = {'specversion': '1.0', 'source': source, 'type': type, 'id': id}
    if data is not None:
        event.update(data=data, datacontenttype='application/json')
    if subject is not None:
        event['subject'] = subject
    if correlationid is not None:
        event['correlationid'] = correlationid
    if extensions:
        if set(extensions) & {
            'specversion',
            'id',
            'source',
            'type',
            'subject',
            'time',
            'dataschema',
            'datacontenttype',
            'data',
            'data_base64',
            'correlationid',
        }:
            raise InvalidEvent('Extension collides with a reserved event field')
        event.update(extensions)
    entries = decode_entries(dumps(event, allow_nan=False).encode(), batch=False)
    if entries[0].error:
        raise InvalidEvent(entries[0].error)
    async with conn.transaction():
        if scope == 'PLATFORM':
            row = await conn.fetchval(
                'SELECT to_jsonb(r) FROM marie_scheduler.event_bus_publish_platform($1::jsonb) r',
                entries[0].wire,
            )
            receipt = dict(row, index=0, source=source, id=id)
        else:
            [receipt] = await publish_entries(
                conn, organization_id, tenant_id, entries, workspace_id=workspace_id
            )
        if receipt['status'] == 'conflict':
            raise EventConflict('Event identity has conflicting content')
    return receipt
