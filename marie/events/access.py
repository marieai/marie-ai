"""Trusted organization and source bindings for event-bus credentials."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Protocol
from uuid import UUID

from marie.events.envelope import is_runtime_event_source, valid_source_uri

EVENT_SCOPES = frozenset(
    {
        'events:publish',
        'events:emit',
        'events:read',
        'events:rules:write',
        'events:deliveries:write',
        'events:targets:write',
        'events:sources:write',
    }
)
_PUBLISH_SCOPES = {'events:publish', 'events:emit'}
_TOKEN = re.compile(r'(?:mas|mau)_[a-zA-Z0-9_-]{54}', re.ASCII)


class EventAccessDatabase(Protocol):
    async def fetchval(self, query: str, *args: Any) -> Any: ...


@dataclass(frozen=True)
class EventGrant:
    principal_id: UUID
    credential_id: UUID
    user_id: UUID
    organization_id: UUID
    scopes: frozenset[str]
    sources: frozenset[str]

    def allows(self, source: str) -> bool:
        return source in self.sources and not is_runtime_event_source(source)


def validate_event_policy(scopes: set[str], sources: set[str]) -> None:
    if not scopes or not scopes <= EVENT_SCOPES:
        raise ValueError('Unknown or empty event grant scopes')
    if not all(valid_source_uri(v) for v in sources):
        raise ValueError('Invalid event source URI')
    if any(is_runtime_event_source(v) for v in sources):
        raise ValueError(
            'Event sources reserved for trusted runtime producers cannot be granted to publishers'
        )
    if scopes & _PUBLISH_SCOPES and not sources:
        raise ValueError('Publish credentials require a registered source')


def grant_parameters(
    org: UUID,
    key: UUID,
    principal: UUID | None,
    scopes: Iterable[str],
    sources: Iterable[str],
) -> tuple:
    """Validate a replacement policy and build the parameters for its atomic SQL write."""
    scopes, sources = set(scopes), set(sources)
    validate_event_policy(scopes, sources)
    return org, key, principal, sorted(scopes), sorted(sources)


def _grant(row: dict[str, Any] | None) -> EventGrant | None:
    if not row:
        return None
    return EventGrant(
        principal_id=UUID(row['principal_id']),
        credential_id=UUID(row['credential_id']),
        user_id=UUID(row['user_id']),
        organization_id=UUID(row['organization_id']),
        scopes=frozenset(row['scopes']),
        sources=frozenset(row['sources']),
    )


async def resolve_event_grant(
    db: EventAccessDatabase, token: str | None, scope: str | None = None
) -> EventGrant | None:
    """Authenticate an API bearer and read its current organization event grant."""
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        return None
    return _grant(
        await db.fetchval(
            'SELECT marie_runtime.event_access_for_token($1,$2)',
            sha256(token.encode('ascii')).hexdigest(),
            scope,
        )
    )


async def resolve_event_actor(
    db: EventAccessDatabase, credential_id: UUID, scope: str
) -> EventGrant | None:
    """Recheck a credential ID pinned by trusted admission before a workflow emits."""
    return _grant(
        await db.fetchval(
            'SELECT marie_runtime.event_access_for_key($1::uuid,$2)',
            credential_id,
            scope,
        )
    )
