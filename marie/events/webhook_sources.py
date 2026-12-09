"""Normalize signed provider JSON into the registered source's CloudEvent."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from psycopg.errors import InsufficientPrivilege
from psycopg.types.json import Jsonb

from marie.events.envelope import (
    Entry,
    InvalidEvent,
    decode_entries,
    is_runtime_event_source,
    valid_uri,
)
from marie.events.json_codec import dumps, loads
from marie.events.pattern import transform_input, validate_mapping
from marie.events.signing_keys import seal, unseal
from marie.storage.database.postgres_pool import AsyncPostgresConnection


@dataclass(frozen=True)
class WebhookSource:
    organization_id: UUID
    tenant_id: UUID | None
    workspace_id: UUID | None
    source: str
    event_type: str
    id_path: str
    data_path: str
    signature_header: str
    signing_secret: str = field(repr=False)

    @classmethod
    def from_config(cls, conf: dict, *, signing_secret: str) -> WebhookSource:
        org = UUID(str(conf['organization_id']))
        tenant = (
            UUID(str(conf['tenant_id'])) if conf.get('tenant_id') is not None else None
        )
        workspace = (
            UUID(str(conf['workspace_id'])) if conf.get('workspace_id') else None
        )
        source = cls(
            org,
            tenant,
            workspace,
            conf['source'],
            conf['type'],
            conf['id_path'],
            conf['data_path'],
            conf.get('signature_header', 'X-Marie-Signature'),
            signing_secret,
        )
        if (
            not org.int
            or (tenant and not tenant.int)
            or (workspace and not workspace.int)
        ):
            raise ValueError('A webhook source requires a non-nil owner')
        if not valid_uri(source.source, absolute=True) or is_runtime_event_source(
            source.source
        ):
            raise ValueError('Expected a registered webhook source URI')
        if not isinstance(source.signature_header, str) or not re.fullmatch(
            r'[a-zA-Z0-9-]{1,128}', source.signature_header
        ):
            raise ValueError('Invalid webhook signature header')
        for path in (source.id_path, source.data_path):
            validate_mapping({'input_path': path})
        return source

    def authenticated(self, body: bytes, supplied: str) -> bool:
        if not re.fullmatch(r'sha256=[a-f0-9]{64}', supplied):
            return False
        expected = (
            'sha256='
            + hmac.new(self.signing_secret.encode(), body, hashlib.sha256).hexdigest()
        )
        return hmac.compare_digest(supplied, expected)

    def normalize(self, raw: bytes) -> Entry:
        def unique(pairs: list[tuple]) -> dict:
            value = dict(pairs)
            if len(value) != len(pairs):
                raise InvalidEvent('Duplicate JSON member')
            return value

        try:
            payload = loads(raw.decode('utf-8'), object_pairs_hook=unique)
        except (ValueError, RecursionError) as exc:
            raise InvalidEvent('Invalid webhook JSON') from exc
        identifier = transform_input({'input_path': self.id_path}, payload)
        data = transform_input({'input_path': self.data_path}, payload)
        if (
            not isinstance(identifier, str)
            or not identifier
            or not isinstance(data, dict)
        ):
            raise InvalidEvent('Expected a stable provider ID and object data')
        event = dict(
            specversion='1.0',
            source=self.source,
            type=self.event_type,
            id=identifier,
            datacontenttype='application/json',
            data=data,
        )
        [entry] = decode_entries(dumps(event).encode(), batch=False)
        if entry.error:
            raise InvalidEvent(entry.error)
        return entry


async def authorize_external_sources(
    conn: AsyncPostgresConnection,
    organization_id: UUID,
    tenant_id: UUID,
    sources: list[str],
) -> None:
    """Reserve authorized external URIs under the same locks as the subsequent append."""
    if not sources:
        return
    if any(is_runtime_event_source(source) for source in sources):
        raise PermissionError('Event source namespace is reserved')
    try:
        await conn.execute(
            'SELECT marie_scheduler.event_bus_lock_sources($1,$2,$3::text[],true)',
            organization_id,
            tenant_id,
            list(set(sources)),
        )
    except InsufficientPrivilege as error:
        raise PermissionError(
            'Source is reserved or outside the publish grant'
        ) from error


async def provision_source(
    conn: AsyncPostgresConnection,
    alias: str,
    kind: str,
    spec: dict[str, Any],
    *,
    organization_id: UUID,
    tenant_id: UUID | None = None,
    workspace_id: UUID | None = None,
    signing_secret: str | None = None,
    self_service: bool = False,
) -> UUID:
    """Create or update one scoped registration, preserving its identity and enablement."""
    if not isinstance(alias, str) or not re.fullmatch(
        r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', alias
    ):
        raise ValueError('Invalid event source alias')
    if not isinstance(spec, dict) or kind not in {'external', 'workflow', 'webhook'}:
        raise ValueError('Unknown event source specification')
    owner = {
        'organization_id': UUID(str(organization_id)),
        'tenant_id': UUID(str(tenant_id)) if tenant_id is not None else None,
    }
    workspace_id = UUID(str(workspace_id)) if workspace_id is not None else None
    if (
        any(not v.int for v in owner.values() if v is not None)
        or workspace_id is not None
        and not workspace_id.int
    ):
        raise ValueError('Expected a non-nil registration owner')
    if workspace_id is not None and tenant_id is None:
        raise ValueError('A private workspace restriction requires its tenant')
    restriction = (
        {
            'tenant_id': str(tenant_id),
            **({'workspace_id': str(workspace_id)} if workspace_id else {}),
        }
        if tenant_id is not None
        else None
    )
    config = dict(spec)
    if self_service:
        if kind != 'webhook' or 'source' in config or workspace_id is not None:
            raise PermissionError(
                'Self-service webhooks require a tenant-level scope and assigned source URI'
            )
        source = f'urn:marie:webhook:{tenant_id or organization_id}:{alias}'
    else:
        source = config.pop('source', None)
        if not isinstance(source, str) or not valid_uri(source):
            raise ValueError('Expected a source URI-reference')
        if source.lower().startswith('urn:marie:webhook:') or is_runtime_event_source(
            source
        ):
            raise PermissionError('Event source namespace is reserved')
    if kind == 'external':
        if config or signing_secret is not None or tenant_id is not None:
            raise ValueError(
                'External registration requires an organization and source URI only'
            )
    else:
        if not isinstance(config.get('type'), str) or not config['type']:
            raise ValueError('Event source requires a CloudEvent type')
        frame = decode_entries(
            dumps(
                dict(
                    specversion='1.0',
                    id='validation',
                    type=config['type'],
                    source=source,
                )
            ).encode(),
            batch=False,
        )
        if frame[0].error:
            raise ValueError(frame[0].error)
        if kind == 'workflow':
            from marie.events.emissions import validate_workflow

            validate_workflow(config)
            if signing_secret is not None:
                raise ValueError('Only webhook registrations accept signing keys')
        else:
            if (
                set(config) - {'type', 'id_path', 'data_path', 'signature_header'}
                or not {'id_path', 'data_path'} <= config.keys()
            ):
                raise ValueError('Invalid webhook source fields')
            WebhookSource.from_config(
                dict(config, source=source, workspace_id=workspace_id, **owner),
                signing_secret='',
            )
    async with conn.transaction():
        # Serialize concurrent creates/rotations of the same provider endpoint.
        await conn.execute(
            'SELECT pg_advisory_xact_lock(hashtextextended($1,0))',
            f'event-source:{organization_id}:{alias}',
        )
        if tenant_id is not None and not await conn.fetchval(
            """SELECT EXISTS (SELECT FROM marie_runtime.tenant WHERE id=$1 AND organization_id=$2
                 AND status='active' FOR SHARE)""",
            tenant_id,
            organization_id,
        ):
            raise LookupError('Active tenant not found')
        if await conn.fetchval(
            """SELECT EXISTS (SELECT FROM marie_runtime.event_source_registration
               WHERE organization_id=$1 AND alias=$2
                 AND ((legacy_use_scope IS NULL) <> $3::boolean OR ($3 AND kind<>$4)))""",
            organization_id,
            alias,
            tenant_id is None,
            kind,
        ):
            raise PermissionError(
                'Source alias has a different identity or use restriction'
            )
        existing = await conn.fetchrow(
            """SELECT id, source, (legacy_use_scope->>'workspace_id')::uuid, self_service, signing_ciphertext
                 FROM marie_runtime.event_source_registration
                WHERE organization_id=%s AND (legacy_use_scope->>'tenant_id')::uuid IS NOT DISTINCT FROM %s::uuid AND kind=%s AND alias=%s FOR UPDATE""",
            organization_id,
            tenant_id,
            kind,
            alias,
        )
        if existing:
            if (existing[1], existing[2], existing[3]) != (
                source,
                workspace_id,
                self_service,
            ):
                raise PermissionError('Existing source has a different identity')
            registration_id, ciphertext = existing[0], existing[4]
        else:
            if workspace_id is not None:
                raise ValueError('Only an existing workspace restriction can be edited')
            registration_id, ciphertext = uuid4(), None
        if kind == 'webhook':
            if signing_secret is not None:
                ciphertext = seal(
                    signing_secret,
                    **owner,
                    registration_id=registration_id,
                    purpose='source',
                )
            elif ciphertext is None:
                raise ValueError('Webhook registration requires a signing key')
        await conn.execute(
            """INSERT INTO marie_runtime.event_source_registration
                       (id,organization_id,legacy_use_scope,alias,kind,source,spec,signing_ciphertext,self_service)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (id) DO UPDATE SET spec=EXCLUDED.spec, signing_ciphertext=EXCLUDED.signing_ciphertext""",
            registration_id,
            organization_id,
            Jsonb(restriction) if restriction else None,
            alias,
            kind,
            source,
            Jsonb(config, dumps=dumps),
            ciphertext,
            self_service,
        )
    return registration_id


async def set_source_enabled(
    conn: AsyncPostgresConnection,
    registration_id: UUID,
    enabled: bool,
    *,
    organization_id: UUID,
    tenant_id: UUID | None = None,
    self_service: bool = False,
) -> bool:
    """Toggle one source by scoped ID; tenant-managed callers may only toggle their own webhooks."""
    return bool(
        await conn.fetchval(
            """UPDATE marie_runtime.event_source_registration SET enabled=$1
            WHERE id=$2 AND organization_id=$3 AND (legacy_use_scope->>'tenant_id')::uuid IS NOT DISTINCT FROM $4::uuid
              AND (NOT $5 OR self_service) RETURNING true""",
            enabled,
            registration_id,
            organization_id,
            tenant_id,
            self_service,
        )
    )


async def list_sources(
    conn: AsyncPostgresConnection,
    *,
    organization_id: UUID,
    tenant_id: UUID | None = None,
    kind: str | None = None,
    self_service: bool = False,
) -> list[dict]:
    """List scoped source descriptors without signing credentials."""
    rows = await conn.fetch(
        """SELECT jsonb_build_object('id',id,'alias',alias,'kind',kind,'source',source,'workspace_id',legacy_use_scope->>'workspace_id',
                                     'enabled',enabled,'self_service',self_service,'spec',spec)
             FROM marie_runtime.event_source_registration
            WHERE organization_id=$1 AND (legacy_use_scope IS NULL OR (legacy_use_scope->>'tenant_id')::uuid=$2) AND ($3::text IS NULL OR kind=$3)
              AND (NOT $4 OR self_service) ORDER BY kind,alias""",
        organization_id,
        tenant_id,
        kind,
        self_service,
    )
    return [row[0] for row in rows]


async def load_webhook(
    conn: AsyncPostgresConnection, registration_id: UUID
) -> WebhookSource | None:
    """Read an active provider and pin its registration through the containing publish transaction."""
    row = await conn.fetchrow(
        """SELECT r.organization_id,(r.legacy_use_scope->>'tenant_id')::uuid,
                  (r.legacy_use_scope->>'workspace_id')::uuid,r.source,r.spec,r.signing_ciphertext
             FROM marie_runtime.event_source_registration r
            WHERE r.id=%s AND r.enabled AND r.kind='webhook' AND (r.legacy_use_scope IS NULL OR EXISTS (
                SELECT FROM marie_runtime.tenant t WHERE t.organization_id=r.organization_id
                  AND t.id=(r.legacy_use_scope->>'tenant_id')::uuid AND t.status='active' FOR SHARE))
            FOR SHARE OF r""",
        registration_id,
    )
    if not row:
        return None
    org, tenant, workspace, source, config, ciphertext = row
    secret = unseal(
        ciphertext,
        organization_id=org,
        tenant_id=tenant,
        registration_id=registration_id,
        purpose='source',
    )
    return WebhookSource.from_config(
        dict(
            config,
            organization_id=org,
            tenant_id=tenant,
            workspace_id=workspace,
            source=source,
        ),
        signing_secret=secret,
    )
