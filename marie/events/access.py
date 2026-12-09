"""Trusted tenant and source bindings for event-bus credentials."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Protocol
from urllib.parse import urlsplit
from uuid import UUID

from psycopg.types.json import Jsonb

from marie.events.envelope import is_job_event_source, valid_uri


def _subtree(uri: str) -> tuple[str, str, tuple[str, ...]] | None:
    try:
        parts = urlsplit(uri)
    except ValueError:
        return None
    path = parts.path.removesuffix('/')
    segments = tuple(path.split('/')[1:])
    if (
        parts.scheme not in {'https', 'http'}
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or '%' in path
        or any(s in ('', '.', '..') for s in segments)
    ):
        return None
    return parts.scheme, parts.netloc.lower(), segments


def _contains(parent: str, uri: str) -> bool:
    first, second = _subtree(parent), _subtree(uri)
    return bool(
        first
        and second
        and first[:2] == second[:2]
        and second[2][: len(first[2])] == first[2]
    )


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
    tenant_id: UUID
    workspace_id: UUID | None
    scopes: frozenset[str]
    sources: frozenset[str]
    source_subtrees: frozenset[str]

    def allows(self, source: str) -> bool:
        if is_job_event_source(source):
            return False
        return source in self.sources or any(
            _contains(root, source) for root in self.source_subtrees
        )


def validate_event_policy(
    scopes: set[str], sources: set[str], subtrees: set[str], workspace: UUID | None
) -> None:
    if not scopes or not scopes <= EVENT_SCOPES:
        raise ValueError('Unknown or empty event grant scopes')
    if workspace is not None and (not workspace.int or not scopes <= _PUBLISH_SCOPES):
        raise ValueError('Workspace event credentials support publishing only')
    if not all(isinstance(v, str) and valid_uri(v) for v in sources | subtrees):
        raise ValueError('Invalid event source URI')
    if any(
        v.lower().startswith('urn:marie:review:') or is_job_event_source(v)
        for v in sources
    ):
        raise ValueError('Review and job event sources belong to the trusted runtime')
    if any(_subtree(v) is None for v in subtrees):
        raise ValueError('Event source subtree must be an absolute HTTP(S) path')
    if scopes & _PUBLISH_SCOPES and not (sources or subtrees):
        raise ValueError('Publish credentials require a registered source')


def grant_parameters(
    org: UUID | None,
    tenant: UUID,
    key: UUID,
    principal: UUID | None,
    workspace: UUID | None,
    scopes: Iterable[str],
    sources: Iterable[str],
    source_subtrees: Iterable[str],
) -> tuple:
    """Validate a replacement policy and build the parameters for its atomic SQL write."""
    scopes, sources, subtrees = set(scopes), set(sources), set(source_subtrees)
    validate_event_policy(scopes, sources, subtrees, workspace)
    records = []
    for subtree, values in ((False, sources), (True, subtrees)):
        for source in sorted(values):
            origin = _subtree(source)
            digest = (
                sha256((origin[0] + '://' + origin[1]).encode()).hexdigest()
                if origin
                else None
            )
            records.append(dict(source=source, subtree=subtree, origin=digest))
    return org, tenant, key, principal, workspace, sorted(scopes), Jsonb(records)


def _grant(row: dict[str, Any] | None) -> EventGrant | None:
    if not row:
        return None
    return EventGrant(
        principal_id=UUID(row['principal_id']),
        credential_id=UUID(row['credential_id']),
        user_id=UUID(row['user_id']),
        organization_id=UUID(row['organization_id']),
        tenant_id=UUID(row['tenant_id']),
        workspace_id=UUID(row['workspace_id']) if row['workspace_id'] else None,
        scopes=frozenset(row['scopes']),
        sources=frozenset(row['sources']),
        source_subtrees=frozenset(row['source_subtrees']),
    )


async def resolve_event_grant(
    db: EventAccessDatabase, token: str | None, scope: str | None = None
) -> EventGrant | None:
    """Authenticate an existing Studio bearer and read its current event delegation."""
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
