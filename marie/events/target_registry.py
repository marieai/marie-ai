"""Organization target registrations stored in the Marie runtime database."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid5

from jsonschema import Draft202012Validator
from psycopg.types.json import Jsonb

from marie.events.json_codec import dumps, loads
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

_TABLE = 'marie_runtime.event_target_registration'
_SCOPE = 'organization_id=$1 AND alias=$2'
_DESCRIPTOR = """jsonb_strip_nulls(jsonb_build_object('id',id,'alias',alias,'type',spec->>'type',
    'organization_id',organization_id,'enabled',enabled,'revision',revision,'binding_digest',binding_digest,'managed_by',managed_by,
    'url',CASE WHEN managed_by<>'operator' THEN spec->>'url' END,
    'timeout_seconds',CASE WHEN managed_by<>'operator' THEN spec->'timeout_seconds' END))"""
_RETIRED_AGENT_TARGET = (
    'The agent event target was retired. Register a published DAG instead.'
)
MESSAGING_TRANSPORTS = frozenset({'native', 'rabbitmq', 'otel', 'grpc_stream'})
_REQUIRED = {
    'messaging': {'transport'},
    'job': {'queue', 'planner', 'fabric_group_id'},
    'dag': {'queue', 'planner', 'fabric_group_id', 'revision', 'plan_sha256'},
    'blackboard': {'release_id', 'fabric_group_id'},
    'human_review': {'assigned_user_id', 'title'},
    'resume': {'queue', 'fabric_group_id'},
    'http': {'url'},
    'grpc': {'address', 'proto_module', 'service', 'method', 'receipt_field'},
    'log': set(),
}
_OPTIONAL = {
    'messaging': {'fabric_group_id'},
    'job': {'priority'},
    'dag': {'priority', 'approval_binding'},
    'resume': {'approval_binding'},
    'http': {'timeout_seconds'},
    'grpc': {'timeout_seconds'},
}


class TargetRejected(ValueError):
    retryable = False


def platform_messaging_target(target: dict, fabric: str | None) -> dict:
    from marie.events.pattern import validate_mapping

    if (
        not isinstance(target, dict)
        or target.get('type') != 'messaging'
        or not isinstance(target.get('binding'), str)
        or not isinstance(target.get('id'), str)
        or not 1 <= len(target['id']) <= 128
        or set(target)
        - {
            'type',
            'binding',
            'delivery_fabric',
            'id',
            'input',
            'input_path',
            'input_paths',
            'input_template',
        }
    ):
        raise TargetRejected('Platform rules require a deployment messaging binding')
    if target['binding'] not in MESSAGING_TRANSPORTS:
        raise TargetRejected('Unknown platform messaging transport')
    if not fabric or target.get('delivery_fabric', fabric) != fabric:
        raise TargetRejected('Platform target requires its deployment fabric')
    validate_mapping(target)
    return {**target, 'delivery_fabric': fabric}


def _digest(value: Any) -> str:
    return hashlib.sha256(
        dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()


def _uuid(value: UUID | str) -> str:
    try:
        identifier = UUID(str(value))
    except (TypeError, ValueError) as error:
        raise ValueError('Expected a non-nil scope UUID') from error
    if not identifier.int:
        raise ValueError('Expected a non-nil scope UUID')
    return str(identifier)


def _alias(value: str) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 128
        or value != value.strip()
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError('Invalid target alias')
    return value


def _binding(spec: dict, org: UUID | str) -> dict:
    return {**spec, 'organization_id': _uuid(org)}


def validate_registration(spec: dict, *, self_service: bool = False) -> dict:
    """Normalize executable fields on the trusted path and limit public destinations."""
    if not isinstance(spec, dict) or not isinstance(spec.get('type'), str):
        raise ValueError('Expected a typed target registration')
    kind = spec['type']
    if self_service and kind not in ('log', 'http'):
        raise PermissionError('This target type requires provisioning authority')
    if kind == 'agent':
        raise ValueError(_RETIRED_AGENT_TARGET)
    if kind not in _REQUIRED:
        raise ValueError('Unknown target type')
    allowed = _REQUIRED[kind] | _OPTIONAL.get(kind, set()) | {'type'}
    if not self_service:
        allowed.add('input_schema')
    if set(spec) - allowed or _REQUIRED[kind] - set(spec):
        raise ValueError('Invalid fields for target registration')
    saved = dict(spec)
    for field in _REQUIRED[kind] - {'revision'}:
        if not isinstance(saved[field], str) or not saved[field].strip():
            raise ValueError(f'Invalid target {field}')
    if 'revision' in saved and (
        type(saved['revision']) not in (str, int) or not str(saved['revision']).strip()
    ):
        raise ValueError('Expected a target definition revision')
    if kind == 'dag' and not re.fullmatch(r'[a-f0-9]{64}', saved['plan_sha256']):
        raise ValueError('Expected a published plan SHA-256 digest')
    if kind == 'messaging':
        if saved['transport'] not in MESSAGING_TRANSPORTS:
            raise ValueError('Unknown messaging transport')
        if 'fabric_group_id' in saved:
            _alias(saved['fabric_group_id'])
    if 'approval_binding' in saved:
        _alias(saved['approval_binding'])
    if kind == 'blackboard':
        saved['release_id'] = _uuid(saved['release_id'])
        if not isinstance(saved.get('input_schema'), dict):
            raise ValueError('Board starts require an input schema')
    if kind == 'human_review':
        saved['assigned_user_id'] = _uuid(saved['assigned_user_id'])
    if 'priority' in saved and type(saved['priority']) is not int:
        raise ValueError('Target priority must be an integer')
    if kind in ('http', 'grpc'):
        from marie.events.transports import validate_endpoint

        if 'timeout_seconds' in saved and type(saved['timeout_seconds']) not in (
            int,
            float,
            Decimal,
        ):
            raise ValueError('Target timeout must be numeric')
        validate_endpoint(saved)
        if self_service and urlsplit(saved['url']).query:
            raise ValueError('Public target URLs may not contain query credentials')
    if 'input_schema' in saved:
        Draft202012Validator.check_schema(saved['input_schema'])
    return saved


class TargetRegistry:
    """Scoped persistent target lookups and provisioning operations."""

    def __init__(self, pool: AsyncPostgresConnectionPool) -> None:
        self.pool = pool

    async def provision(
        self,
        alias: str,
        spec: dict,
        *,
        organization_id: UUID | str,
        signing_secret: str | None = None,
        actor_id: UUID | None = None,
        self_service: bool = False,
    ) -> dict:
        alias = _alias(alias)
        org = _uuid(organization_id)
        validated = validate_registration(spec, self_service=self_service)
        stable_id = uuid5(
            NAMESPACE_URL,
            'marie:event-target:' + dumps([org, alias], separators=(',', ':')),
        )
        manager = 'organization' if self_service else 'operator'
        if signing_secret is not None and (
            validated['type'] != 'http'
            or not isinstance(signing_secret, str)
            or not signing_secret
        ):
            raise ValueError(
                'A signing secret can only be supplied for an HTTPS target'
            )
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended($1,110))",
                f'{org}/{alias}',
            )
            stored_spec = await conn.fetchval(
                'SELECT $2::jsonb::text FROM marie_runtime.organization WHERE id=$1 FOR SHARE',
                org,
                Jsonb(validated, dumps=dumps),
            )
            if stored_spec is None:
                raise LookupError('Organization not found')
            # JSONB expands exponent notation when reading a stored number.
            digest = _digest(_binding(loads(stored_spec), org))
            old = await conn.fetchrow(
                f"SELECT id,managed_by,signing_direction FROM {_TABLE} WHERE {_SCOPE} FOR UPDATE",
                org,
                alias,
            )
            if old is not None and isinstance(old, Mapping):
                old = (old['id'], old['managed_by'], old['signing_direction'])
            if old and self_service and old[1] != manager:
                raise PermissionError('Operator-managed target')
            if old and old[2] and validated['type'] != 'http':
                raise PermissionError(
                    'Cannot replace a webhook with a different target type'
                )
            reg_id = old[0] if old else stable_id
            rotated = False
            if validated['type'] == 'http':
                from marie.events.signing_keys import save_registration_secret

                rotated = await save_registration_secret(
                    conn,
                    org,
                    reg_id,
                    'target',
                    alias,
                    signing_secret,
                    bool(old and old[2]),
                    actor_id,
                )
            result = await conn.fetchval(
                f'''INSERT INTO {_TABLE} AS b
                (id,organization_id,alias,spec,binding_digest,managed_by)
                VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT(id) DO UPDATE
                SET spec=EXCLUDED.spec,binding_digest=EXCLUDED.binding_digest,managed_by=EXCLUDED.managed_by,
                    revision=b.revision + ($7::boolean OR (b.binding_digest,b.managed_by)
                       IS DISTINCT FROM (EXCLUDED.binding_digest,EXCLUDED.managed_by))::integer,
                    updated_at=CASE WHEN $7::boolean OR (b.binding_digest,b.managed_by)
                       IS DISTINCT FROM (EXCLUDED.binding_digest,EXCLUDED.managed_by)
                       THEN now() ELSE b.updated_at END RETURNING {_DESCRIPTOR}::text''',
                reg_id,
                org,
                alias,
                Jsonb(validated, dumps=dumps),
                digest,
                manager,
                rotated,
            )
            return loads(result)

    async def set_enabled(
        self,
        alias: str,
        enabled: bool,
        *,
        organization_id: UUID | str,
        self_service: bool = False,
    ) -> dict:
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        result = await self.pool.fetchval(
            f'''UPDATE {_TABLE} AS b SET enabled=$3,revision=revision+(enabled<>$3)::integer,
            updated_at=CASE WHEN enabled<>$3 THEN now() ELSE updated_at END WHERE {_SCOPE}
            AND (NOT $4::boolean OR managed_by<>'operator') RETURNING {_DESCRIPTOR}::text''',
            _uuid(organization_id),
            _alias(alias),
            enabled,
            self_service,
        )
        if result is None:
            raise LookupError('Manageable target not found')
        return loads(result)

    async def list_targets(
        self,
        *,
        organization_id: UUID | str,
        include_disabled: bool = False,
    ) -> list[dict]:
        if type(include_disabled) is not bool:
            raise ValueError('include_disabled must be boolean')
        rows = await self.pool.fetch(
            f'''SELECT {_DESCRIPTOR}::text AS item FROM {_TABLE}
                WHERE organization_id=$1 AND ($2 OR enabled) ORDER BY alias''',
            _uuid(organization_id),
            include_disabled,
        )
        return [
            loads(row['item'] if isinstance(row, Mapping) else row[0]) for row in rows
        ]


async def resolve_registration(
    db: AsyncPostgresConnection | AsyncPostgresConnectionPool,
    target: dict,
    org: UUID | str,
    *,
    lock: bool = False,
    pinned: bool = False,
    messaging_fabric: str | None = None,
) -> tuple[dict, dict]:
    """Resolve the effective alias or an already-pinned, authorized registration."""
    fields = {
        'id',
        'type',
        'binding',
        'binding_digest',
        'binding_id',
        'delivery_fabric',
        'input',
        'input_path',
        'input_paths',
        'input_template',
    }
    if (
        not isinstance(target, dict)
        or set(target) - fields
        or not isinstance(target.get('binding'), str)
    ):
        raise TargetRejected('Expected a registered target binding and input mapping')
    from marie.events.pattern import validate_mapping

    validate_mapping(target)
    if pinned and not (target.get('binding_id') and target.get('binding_digest')):
        raise TargetRejected('Event delivery has no pinned registration')
    binding_id = target.get('binding_id') if pinned else None
    row = await db.fetchval(
        f'''SELECT jsonb_build_object('id',b.id,'enabled',enabled,
        'spec',spec,'digest',binding_digest,'cipher',CASE WHEN $4::boolean THEN encode(signing_ciphertext,'hex') END,
        'expired',signing_expires_at <= statement_timestamp(),
        'previous',CASE WHEN $4::boolean AND previous_until > statement_timestamp()
                        THEN encode(previous_ciphertext,'hex') END)::text
        FROM {_TABLE} b LEFT JOIN marie_runtime.event_webhook_secret k
          ON k.organization_id=b.organization_id AND k.id=b.id AND k.direction=b.signing_direction
        WHERE b.organization_id=$1 AND b.alias=$2 AND ($3::uuid IS NULL OR b.id=$3) {"FOR SHARE OF b" if lock else ""}''',
        _uuid(org),
        _alias(target['binding']),
        _uuid(binding_id) if binding_id else None,
        pinned,
    )
    record = loads(row) if row else None
    if (
        not record
        or not record['enabled']
        or record['spec']['type'] != target.get('type')
    ):
        raise TargetRejected('Event target is unavailable in this scope')
    if record['spec']['type'] == 'agent':
        raise TargetRejected(_RETIRED_AGENT_TARGET)
    binding = _binding(record['spec'], org)
    digest = _digest(binding)
    if (
        record['digest'] != digest
        or target.get('binding_id', record['id']) != record['id']
        or target.get('binding_digest', digest) != digest
    ):
        raise TargetRejected('Event target registration changed')
    fabric = binding.get('fabric_group_id')
    if binding['type'] == 'messaging':
        fabric = fabric or messaging_fabric
        if (
            not fabric
            or fabric != messaging_fabric
            or pinned
            and target.get('delivery_fabric') != fabric
        ):
            raise TargetRejected(
                'Messaging target requires its registered delivery fabric'
            )
    if 'delivery_fabric' in target and target['delivery_fabric'] != fabric:
        raise TargetRejected('Target fabric differs from its registration')
    if 'timeout_seconds' in binding:
        binding['timeout_seconds'] = float(binding['timeout_seconds'])
    if pinned and record.get('expired'):
        raise RuntimeError('Webhook signing credential expired')
    if record.get('previous'):
        binding['_previous_ciphertext'] = bytes.fromhex(record['previous'])
    if record.get('cipher') is not None:
        binding['_signing_ciphertext'] = bytes.fromhex(record['cipher'])
    return (
        {
            **target,
            'binding_id': record['id'],
            'binding_digest': digest,
            **({'delivery_fabric': fabric} if fabric else {}),
        },
        binding,
    )
