"""Organization target registrations stored in the Marie runtime database."""

from __future__ import annotations

import hashlib
import hmac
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
_TENANT = "(legacy_use_scope->>'tenant_id')::uuid"
_WORKSPACE = "(legacy_use_scope->>'workspace_id')::uuid"
_SCOPE = f'organization_id=$1 AND {_TENANT} IS NOT DISTINCT FROM $2::uuid AND {_WORKSPACE} IS NOT DISTINCT FROM $3::uuid AND alias=$4'
_ACTIVE = """($2::uuid IS NULL OR EXISTS (SELECT FROM marie_runtime.tenant t WHERE t.id=$2
    AND t.organization_id=b.organization_id AND t.status='active'))"""
_DESCRIPTOR = f"""(jsonb_strip_nulls(jsonb_build_object('id',id,'alias',alias,'type',spec->>'type',
    'organization_id',organization_id,'tenant_id',{_TENANT},
    'enabled',enabled,'revision',revision,'binding_digest',binding_digest,'managed_by',managed_by,
    'url',CASE WHEN managed_by<>'operator' THEN spec->>'url' END,
    'timeout_seconds',CASE WHEN managed_by<>'operator' THEN spec->'timeout_seconds' END)) || jsonb_build_object('workspace_id',{_WORKSPACE}))"""
MESSAGING_TRANSPORTS = frozenset({'native', 'rabbitmq', 'otel', 'grpc_stream'})
_REQUIRED = {
    'messaging': {'transport'},
    'job': {'queue', 'planner', 'fabric_group_id'},
    'dag': {'queue', 'planner', 'fabric_group_id', 'revision', 'plan_sha256'},
    'agent': {'queue', 'fabric_group_id', 'agent_ref', 'revision'},
    'human_review': {'assigned_user_id', 'title'},
    'resume': {'queue', 'fabric_group_id'},
    'http': {'url'},
    'grpc': {'address', 'proto_module', 'service', 'method', 'receipt_field'},
    'log': set(),
}
_OPTIONAL = {
    'messaging': {'fabric_group_id'},
    'job': {'priority'},
    'dag': {'priority'},
    'agent': {'priority', 'approval_binding'},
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


def _binding(
    spec: dict, org: UUID | str, tenant: UUID | str | None, workspace: UUID | str | None
) -> dict:
    return {
        **spec,
        'organization_id': _uuid(org),
        'tenant_id': _uuid(tenant) if tenant is not None else None,
        **({'workspace_id': _uuid(workspace)} if workspace is not None else {}),
    }


def validate_registration(spec: dict, *, self_service: bool = False) -> dict:
    """Normalize executable fields on the trusted path and limit public destinations."""
    if not isinstance(spec, dict) or not isinstance(spec.get('type'), str):
        raise ValueError('Expected a typed target registration')
    kind = spec['type']
    if self_service and kind not in ('log', 'http'):
        raise PermissionError('This target type requires provisioning authority')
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
    if kind == 'agent':
        if '@' not in saved['agent_ref'] or saved['agent_ref'].rsplit('@', 1)[1] != str(
            saved['revision']
        ):
            raise ValueError('Agent reference must pin the registered revision')
    if kind in ('agent', 'resume') and 'approval_binding' in saved:
        _alias(saved['approval_binding'])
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
        tenant_id: UUID | str | None = None,
        workspace_id: UUID | str | None = None,
        signing_secret: str | None = None,
        self_service: bool = False,
    ) -> dict:
        if self_service and workspace_id is not None:
            raise PermissionError(
                'Workspace registrations require provisioning authority'
            )
        alias = _alias(alias)
        org = _uuid(organization_id)
        tenant = _uuid(tenant_id) if tenant_id is not None else None
        workspace = _uuid(workspace_id) if workspace_id is not None else None
        if workspace is not None and tenant is None:
            raise ValueError('A private workspace restriction requires its tenant')
        use_scope = (
            {'tenant_id': tenant, **({'workspace_id': workspace} if workspace else {})}
            if tenant
            else None
        )
        validated = validate_registration(spec, self_service=self_service)
        stable_id = uuid5(
            NAMESPACE_URL,
            'marie:event-target:'
            + dumps(
                [org, tenant, workspace, alias] if tenant else [org, alias],
                separators=(',', ':'),
            ),
        )
        manager = (
            ('tenant' if tenant else 'organization') if self_service else 'operator'
        )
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
                """SELECT $3::jsonb::text FROM marie_runtime.organization o WHERE id=$2
                    AND ($1::uuid IS NULL OR EXISTS (SELECT FROM marie_runtime.tenant
                        WHERE id=$1 AND organization_id=o.id AND status='active' FOR SHARE))
                    FOR SHARE OF o""",
                tenant,
                org,
                Jsonb(validated, dumps=dumps),
            )
            if stored_spec is None:
                raise LookupError('Organization or active tenant not found')
            if await conn.fetchval(
                f"""SELECT EXISTS (SELECT FROM {_TABLE} WHERE organization_id=$1 AND alias=$2
                    AND (legacy_use_scope IS NULL) <> $3::boolean)""",
                org,
                alias,
                tenant is None,
            ):
                raise PermissionError(
                    'Destination alias has a different use restriction'
                )
            # JSONB expands exponent notation when reading a stored number.
            digest = _digest(_binding(loads(stored_spec), org, tenant, workspace))
            old = await conn.fetchrow(
                f"SELECT id,managed_by,signing_ciphertext FROM {_TABLE} WHERE {_SCOPE} FOR UPDATE",
                org,
                tenant,
                workspace,
                alias,
            )
            if workspace is not None and old is None:
                raise ValueError('Only an existing workspace restriction can be edited')
            if old is not None and isinstance(old, Mapping):
                old = (old['id'], old['managed_by'], old['signing_ciphertext'])
            if old and self_service and old[1] != manager:
                raise PermissionError('Operator-managed target')
            reg_id = old[0] if old else stable_id
            cipher = None
            if validated['type'] == 'http':
                if signing_secret is not None:
                    from marie.events.signing_keys import seal, unseal

                    owner = dict(
                        organization_id=org,
                        tenant_id=tenant,
                        registration_id=reg_id,
                        purpose='target',
                    )
                    if old and old[2]:
                        try:
                            previous = unseal(old[2], **owner)
                        except RuntimeError:
                            previous = None
                        if previous is not None and hmac.compare_digest(
                            previous.encode(), signing_secret.encode()
                        ):
                            cipher = old[2]
                    if cipher is None:
                        cipher = seal(signing_secret, **owner)
                elif old:
                    cipher = old[2]
                if not cipher:
                    raise ValueError('A new HTTPS target requires a signing secret')
            result = await conn.fetchval(
                f'''INSERT INTO {_TABLE} AS b
                (id,organization_id,legacy_use_scope,alias,spec,binding_digest,managed_by,signing_ciphertext)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT(id) DO UPDATE
                SET spec=EXCLUDED.spec,binding_digest=EXCLUDED.binding_digest,managed_by=EXCLUDED.managed_by,
                    signing_ciphertext=EXCLUDED.signing_ciphertext,
                    revision=b.revision + ((b.binding_digest,b.managed_by,b.signing_ciphertext)
                       IS DISTINCT FROM (EXCLUDED.binding_digest,EXCLUDED.managed_by,EXCLUDED.signing_ciphertext))::integer,
                    updated_at=CASE WHEN (b.binding_digest,b.managed_by,b.signing_ciphertext)
                       IS DISTINCT FROM (EXCLUDED.binding_digest,EXCLUDED.managed_by,EXCLUDED.signing_ciphertext)
                       THEN now() ELSE b.updated_at END RETURNING {_DESCRIPTOR}::text''',
                reg_id,
                org,
                Jsonb(use_scope) if use_scope else None,
                alias,
                Jsonb(validated, dumps=dumps),
                digest,
                manager,
                cipher,
            )
            return loads(result)

    async def set_enabled(
        self,
        alias: str,
        enabled: bool,
        *,
        organization_id: UUID | str,
        tenant_id: UUID | str | None = None,
        workspace_id: UUID | str | None = None,
        self_service: bool = False,
    ) -> dict:
        if self_service and workspace_id is not None:
            raise PermissionError(
                'Workspace registrations require provisioning authority'
            )
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        result = await self.pool.fetchval(
            f'''UPDATE {_TABLE} AS b SET enabled=$5,revision=revision+(enabled<>$5)::integer,
            updated_at=CASE WHEN enabled<>$5 THEN now() ELSE updated_at END WHERE {_SCOPE}
            AND {_ACTIVE} AND (NOT $6::boolean OR managed_by<>'operator') RETURNING {_DESCRIPTOR}::text''',
            _uuid(organization_id),
            _uuid(tenant_id) if tenant_id is not None else None,
            _uuid(workspace_id) if workspace_id is not None else None,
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
        tenant_id: UUID | str | None = None,
        workspace_id: UUID | str | None = None,
        include_disabled: bool = False,
    ) -> list[dict]:
        if type(include_disabled) is not bool:
            raise ValueError('include_disabled must be boolean')
        # A disabled workspace override masks a tenant default with the same alias.
        rows = await self.pool.fetch(
            f'''SELECT {_DESCRIPTOR}::text AS item FROM
            (SELECT DISTINCT ON(alias) * FROM {_TABLE} b WHERE organization_id=$1 AND (legacy_use_scope IS NULL OR {_TENANT}=$2::uuid)
                AND ({_WORKSPACE} IS NULL OR {_WORKSPACE}=$3::uuid) AND {_ACTIVE}
             ORDER BY alias,{_WORKSPACE} NULLS LAST) effective WHERE $4 OR enabled ORDER BY alias''',
            _uuid(organization_id),
            _uuid(tenant_id) if tenant_id is not None else None,
            _uuid(workspace_id) if workspace_id is not None else None,
            include_disabled,
        )
        return [
            loads(row['item'] if isinstance(row, Mapping) else row[0]) for row in rows
        ]

    async def workspace_registered(
        self,
        org: UUID | str,
        tenant: UUID | str,
        workspace: UUID | str,
        *,
        conn: AsyncPostgresConnection | None = None,
    ) -> bool:
        return await (conn or self.pool).fetchval(
            f'''SELECT EXISTS (SELECT FROM {_TABLE}
            WHERE organization_id=$1 AND {_TENANT}=$2 AND {_WORKSPACE}=$3 AND enabled)''',
            _uuid(org),
            _uuid(tenant),
            _uuid(workspace),
        )


async def resolve_registration(
    db: AsyncPostgresConnection | AsyncPostgresConnectionPool,
    target: dict,
    org: UUID | str,
    tenant: UUID | str | None,
    workspace: UUID | str | None,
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
    binding_id = target.get('binding_id') if pinned else None
    row = await db.fetchval(
        f'''SELECT jsonb_build_object('id',id,'enabled',enabled,'tenant_id',{_TENANT},'workspace_id',{_WORKSPACE},
        'spec',spec,'digest',binding_digest,'cipher',CASE WHEN $6::boolean THEN encode(signing_ciphertext,'hex') END)::text
        FROM {_TABLE} b WHERE organization_id=$1 AND (legacy_use_scope IS NULL OR {_TENANT}=$2::uuid) AND alias=$3
        AND ({_WORKSPACE} IS NULL OR {_WORKSPACE}=$4::uuid) AND ($5::uuid IS NULL OR id=$5)
        AND ({_ACTIVE} OR (legacy_use_scope IS NULL AND $5::uuid IS NOT NULL
            AND NOT EXISTS (SELECT FROM marie_runtime.tenant t WHERE t.id=$2 AND t.organization_id<>b.organization_id)))
        ORDER BY {_WORKSPACE} NULLS LAST LIMIT 1 {"FOR SHARE OF b" if lock else ""}''',
        _uuid(org),
        _uuid(tenant) if tenant is not None else None,
        _alias(target['binding']),
        _uuid(workspace) if workspace is not None else None,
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
    binding = _binding(record['spec'], org, record['tenant_id'], record['workspace_id'])
    digest = _digest(binding)
    if (
        record['digest'] != digest
        or target.get('binding_id', record['id']) != record['id']
    ):
        raise TargetRejected('Event target registration changed')
    pinned_digest = target.get('binding_digest', digest)
    if pinned_digest != digest and (
        target.get('binding_id')
        or pinned_digest != _digest({**binding, 'enabled': True})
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
    if record.get('cipher') is not None:
        binding['_signing_ciphertext'] = bytes.fromhex(record['cipher'])
    return (
        {
            **target,
            'binding_id': record['id'],
            'binding_digest': pinned_digest if pinned else digest,
            **({'delivery_fabric': fabric} if fabric else {}),
        },
        binding,
    )
