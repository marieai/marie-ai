"""Publish to the scheduler event log inside the producer's transaction."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal, NotRequired, TypedDict, Unpack
from uuid import UUID

from psycopg.errors import InsufficientPrivilege

from marie.events.envelope import Entry, InvalidEvent, decode_entries
from marie.events.json_codec import dumps
from marie.storage.database.postgres_pool import AsyncPostgresConnection


class EventConflict(ValueError):
    """An occurrence identity already has different content."""


def _results(entries: list[Entry], receipts: Iterator[dict]) -> list[dict[str, Any]]:
    results = []
    for index, entry in enumerate(entries):
        if entry.error is not None:
            results.append({'index': index, 'status': 'invalid', 'error': entry.error})
        else:
            results.append(
                dict(
                    next(receipts),
                    index=index,
                    source=entry.envelope['source'],
                    id=entry.envelope['id'],
                )
            )
    return results


async def publish_external_entries(
    conn: AsyncPostgresConnection,
    organization_id: UUID,
    entries: list[Entry],
) -> list[dict[str, Any]]:
    """Admit the external sources and publish valid members in request order."""
    valid = [entry.wire for entry in entries if entry.error is None]
    rows = []
    if valid:
        try:
            rows = await conn.fetch(
                'SELECT to_jsonb(r) FROM marie_scheduler.event_bus_publish_external_batch($1,$2::jsonb) r',
                organization_id,
                '[' + ','.join(valid) + ']',
            )
        except InsufficientPrivilege as error:
            raise PermissionError(
                'Source is reserved or outside the publish grant'
            ) from error
    return _results(entries, (row[0] for row in rows))


async def publish_entries(
    conn: AsyncPostgresConnection,
    organization_id: UUID,
    entries: list[Entry],
) -> list[dict[str, Any]]:
    """Append native organization events inside the producer's transaction."""
    receipts = [
        await conn.fetchval(
            'SELECT to_jsonb(r) FROM marie_scheduler.event_bus_publish($1,$2::jsonb) r',
            organization_id,
            entry.wire,
        )
        for entry in entries
        if entry.error is None
    ]
    return _results(entries, iter(receipts))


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
    """Append a deployment-owned occurrence to the platform event bus."""
    return await emit(conn, scope='PLATFORM', **event)


async def publish_organization(
    conn: AsyncPostgresConnection,
    *,
    organization_id: UUID,
    **event: Unpack[_Occurrence],
) -> dict[str, Any]:
    """Append an organization occurrence to its event bus."""
    return await emit(
        conn,
        scope='ORGANIZATION',
        organization_id=organization_id,
        **event,
    )


async def emit(
    conn: AsyncPostgresConnection,
    *,
    scope: Literal['PLATFORM', 'ORGANIZATION'] = 'ORGANIZATION',
    organization_id: UUID | None = None,
    source: str,
    type: str,
    id: str,
    data: dict[str, Any] | None = None,
    subject: str | None = None,
    correlationid: str | None = None,
    extensions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one stable domain occurrence, joining any existing transaction."""
    if scope == 'PLATFORM':
        if organization_id is not None:
            raise InvalidEvent('Platform events cannot have organization ownership')
    elif scope != 'ORGANIZATION' or organization_id is None:
        raise InvalidEvent('Expected an organization event with an organization ID')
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
            [receipt] = await publish_entries(conn, organization_id, entries)
        if receipt['status'] == 'conflict':
            raise EventConflict('Event identity has conflicting content')
    return receipt
