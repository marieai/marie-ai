"""Publish to the scheduler event log inside the producer's transaction."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from marie.events.envelope import Entry, InvalidEvent, decode_entries
from marie.events.json_codec import dumps
from marie.storage.database.postgres_pool import AsyncPostgresConnection


class EventConflict(ValueError):
    """An occurrence identity already has different content."""


async def publish_entries(
    conn: AsyncPostgresConnection,
    organization_id: UUID,
    tenant_id: UUID,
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


async def emit(
    conn: AsyncPostgresConnection,
    *,
    organization_id: UUID,
    tenant_id: UUID,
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
        [receipt] = await publish_entries(
            conn, organization_id, tenant_id, entries, workspace_id=workspace_id
        )
        if receipt['status'] == 'conflict':
            raise EventConflict('Event identity has conflicting content')
    return receipt
