"""Normalize signed provider JSON into the registered source's CloudEvent."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from marie.events.envelope import (
    Entry,
    InvalidEvent,
    decode_entries,
    is_runtime_event_source,
    valid_source_uri,
)
from marie.events.json_codec import dumps, loads
from marie.events.pattern import transform_input, validate_mapping
from marie.events.signing_keys import (
    WEBHOOK_SIGNATURE_HEADER,
    save_registration_secret,
    unseal,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnection


@dataclass(frozen=True)
class WebhookSource:
    organization_id: UUID
    source: str
    event_type: str
    id_path: str
    data_path: str
    signature_header: str
    signing_secret: str = field(repr=False)
    previous_secret: str | None = field(default=None, repr=False)

    @classmethod
    def from_config(
        cls, conf: dict, *, signing_secret: str, previous_secret: str | None = None
    ) -> WebhookSource:
        org = UUID(str(conf['organization_id']))
        source = cls(
            org,
            conf['source'],
            conf['type'],
            conf['id_path'],
            conf['data_path'],
            conf.get('signature_header', WEBHOOK_SIGNATURE_HEADER),
            signing_secret,
            previous_secret,
        )
        if not org.int:
            raise ValueError('A webhook source requires a non-nil owner')
        if not valid_source_uri(
            source.source, absolute=True
        ) or is_runtime_event_source(source.source):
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
        matched = False
        for secret in (self.signing_secret, self.previous_secret):
            if secret:
                expected = (
                    'sha256='
                    + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
                )
                matched |= hmac.compare_digest(supplied, expected)
        return matched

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


async def provision_source(
    conn: AsyncPostgresConnection,
    alias: str,
    kind: str,
    spec: dict[str, Any],
    *,
    organization_id: UUID,
    signing_secret: str | None = None,
    actor_id: UUID | None = None,
    self_service: bool = False,
) -> UUID:
    """Create or update one scoped registration, preserving its identity and enablement."""
    if not isinstance(alias, str) or not re.fullmatch(
        r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', alias
    ):
        raise ValueError('Invalid event source alias')
    if not isinstance(spec, dict) or kind not in {'external', 'workflow', 'webhook'}:
        raise ValueError('Unknown event source specification')
    organization_id = UUID(str(organization_id))
    if not organization_id.int:
        raise ValueError('Expected a non-nil organization ID')
    config = dict(spec)
    if self_service:
        if kind != 'webhook' or 'source' in config:
            raise PermissionError(
                'Self-service webhooks require an assigned source URI'
            )
        source = f'urn:marie:webhook:{organization_id}:{alias}'
    else:
        source = config.pop('source', None)
        if not valid_source_uri(source):
            raise ValueError('Expected a source URI-reference')
        if source.lower().startswith('urn:marie:webhook:') or is_runtime_event_source(
            source
        ):
            raise PermissionError('Event source namespace is reserved')
    if kind == 'external':
        if config or signing_secret is not None:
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
                dict(config, source=source, organization_id=organization_id),
                signing_secret='',
            )
    async with conn.transaction():
        # Serialize concurrent creates/rotations of the same provider endpoint.
        await conn.execute(
            'SELECT pg_advisory_xact_lock(hashtextextended($1,0))',
            f'event-source:{organization_id}:{alias}',
        )
        existing = await conn.fetchrow(
            """SELECT id,kind,source,self_service
                 FROM marie_runtime.event_source_registration
                WHERE organization_id=$1 AND alias=$2 FOR UPDATE""",
            organization_id,
            alias,
        )
        if existing:
            if (existing[1], existing[2], existing[3]) != (kind, source, self_service):
                raise PermissionError('Existing source has a different identity')
            registration_id = existing[0]
        else:
            registration_id = uuid4()
        if kind == 'webhook':
            await save_registration_secret(
                conn,
                organization_id,
                registration_id,
                'source',
                alias,
                signing_secret,
                bool(existing),
                actor_id,
            )
        await conn.execute(
            """INSERT INTO marie_runtime.event_source_registration
                       (id,organization_id,alias,kind,source,spec,self_service)
                VALUES (%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (id) DO UPDATE SET spec=EXCLUDED.spec""",
            registration_id,
            organization_id,
            alias,
            kind,
            source,
            Jsonb(config, dumps=dumps),
            self_service,
        )
    return registration_id


async def set_source_enabled(
    conn: AsyncPostgresConnection,
    registration_id: UUID,
    enabled: bool,
    *,
    organization_id: UUID,
    self_service: bool = False,
) -> bool:
    """Toggle one organization source, enforcing webhook management permissions."""
    return bool(
        await conn.fetchval(
            """UPDATE marie_runtime.event_source_registration SET enabled=$1
            WHERE id=$2 AND organization_id=$3
              AND (NOT $4 OR self_service) RETURNING true""",
            enabled,
            registration_id,
            organization_id,
            self_service,
        )
    )


async def list_sources(
    conn: AsyncPostgresConnection,
    *,
    organization_id: UUID,
    kind: str | None = None,
    self_service: bool = False,
) -> list[dict]:
    """List scoped source descriptors without signing credentials."""
    rows = await conn.fetch(
        """SELECT jsonb_build_object('id',id,'alias',alias,'kind',kind,'source',source,
                                     'enabled',enabled,'self_service',self_service,'spec',spec)
             FROM marie_runtime.event_source_registration
            WHERE organization_id=$1 AND ($2::text IS NULL OR kind=$2)
              AND (NOT $3 OR self_service) ORDER BY kind,alias""",
        organization_id,
        kind,
        self_service,
    )
    return [row[0] for row in rows]


async def load_webhook(
    conn: AsyncPostgresConnection, registration_id: UUID
) -> WebhookSource | None:
    """Read an active provider and pin its registration through the containing publish transaction."""
    row = await conn.fetchrow(
        """SELECT r.organization_id,r.source,r.spec,k.signing_ciphertext,
                    CASE WHEN k.previous_until > statement_timestamp() THEN k.previous_ciphertext END
             FROM marie_runtime.event_source_registration r
             JOIN marie_runtime.event_webhook_secret k
               ON k.organization_id=r.organization_id AND k.direction=r.signing_direction AND k.id=r.id
            WHERE r.id=$1 AND r.enabled AND r.kind='webhook'
              AND (k.signing_expires_at IS NULL OR k.signing_expires_at > statement_timestamp())
            FOR SHARE OF r,k""",
        registration_id,
    )
    if not row:
        return None
    org, source, config, ciphertext, previous = row
    secret = unseal(
        ciphertext,
        organization_id=org,
        registration_id=registration_id,
        purpose='source',
    )
    return WebhookSource.from_config(
        dict(
            config,
            organization_id=org,
            source=source,
        ),
        signing_secret=secret,
        previous_secret=unseal(
            previous,
            organization_id=org,
            registration_id=registration_id,
            purpose='source',
        )
        if previous
        else None,
    )
