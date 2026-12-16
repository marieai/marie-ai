"""Resolve organization-owned plugin archives and scheduled tool installations."""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path
from typing import Any
from uuid import UUID

from marie.kb.item_state import scheduler_execution
from marie.plugin_daemon import PluginInvocationSpec
from marie.plugins.embedded import inspect_archive
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

from marie.constants import DEFAULT_TENANT_UUID
from marie.organization_paths import (
    SHARED_RELATIVE_PATH,
    organization_relative_path,
    organization_root,
)


def inspect_installed_archive(
    organization_id: UUID, digest: str, package_root: Path | None, mount: Path
) -> tuple[str, str]:
    """Prefer the organization archive, then the explicitly shared package store."""
    if not re.fullmatch(r'[a-f0-9]{64}', digest):
        raise ValueError('Invalid package archive digest')
    org = str(UUID(str(organization_id)))
    filename = f'{digest}.zip'
    if package_root is not None:
        candidates = [
            package_root / organization_relative_path(org) / filename,
            package_root / org / filename,
            package_root / SHARED_RELATIVE_PATH / filename,
        ]
    else:
        candidates = [
            organization_root(org, mount) / 'plugins' / 'packages' / filename,
            mount / 'organizations' / org / 'plugins' / 'packages' / filename,
            mount / 'plugin-packages' / org / filename,
            mount
            / 'organizations'
            / SHARED_RELATIVE_PATH
            / 'plugins'
            / 'packages'
            / filename,
        ]
    archive = next((path for path in candidates if path.exists()), candidates[0])
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError('Package archive digest mismatch')
    return inspect_archive(str(archive))


async def resolve_organization_tool(
    pool: AsyncPostgresConnectionPool,
    parameters: dict[str, Any],
    params: dict[str, Any],
    package_root: Path | None,
    mount: Path,
) -> tuple[str, str, PluginInvocationSpec, dict[str, Any]]:
    """Reauthorize the saved connector against the current lease and catalog."""
    execution = scheduler_execution(parameters)
    async with pool.acquire() as connection:
        job = await connection.fetchrow(
            """SELECT organization_id,data FROM marie_scheduler.job
               WHERE id=$1 AND state='active' AND run_attempt_id=$2 AND run_owner=$3
                 AND run_lease_expires_at > clock_timestamp()
                 AND data->'metadata'->>'on'='plugin_daemon_executor://execute'""",
            UUID(execution['job_id']),
            UUID(execution['run_attempt_id']),
            execution['run_owner'],
        )
        if not job or not job['organization_id']:
            raise ValueError('Missing current organization job')
        org = str(job['organization_id'])
        metadata = job['data']['metadata']
        saved = metadata.get('op_params') or {}
        if not isinstance(saved, dict):
            raise ValueError('Invalid connector parameters')
        plugin = saved.get('plugin')
        if not isinstance(plugin, dict) or params.get('plugin') != plugin:
            raise ValueError('Missing or changed connector identity')
        if org == DEFAULT_TENANT_UUID or any(
            context.get('organization_id') not in (None, org)
            for context in (metadata, parameters, saved, params, plugin)
        ):
            raise ValueError('Connector organization mismatch')
        if plugin.get('action_type', 'tool') != 'tool' or any(
            obj.get(key)
            for obj in (saved, params, plugin)
            for key in (
                'workspace_id',
                'credential_requirements',
                'credential_binding_ids',
                'credentials',
                'runtime_policy',
            )
        ):
            raise ValueError('Connector cannot override runtime policy or bindings')
        tool = await connection.fetchrow(
            """SELECT * FROM marie_runtime.organization_extension_tools
               WHERE organization_id=$1 AND install_id=$2 AND provider_id=$3
                 AND package_id=$4 AND package_ref=$5 AND tool_ref=$6""",
            job['organization_id'],
            UUID(str(plugin.get('install_id'))),
            UUID(str(plugin.get('provider_id'))),
            UUID(str(plugin.get('package_id'))),
            plugin.get('package_ref'),
            plugin.get('tool_ref'),
        )
        if not tool:
            raise ValueError('Organization tool unavailable')
        credentials = await connection.fetch(
            """SELECT r.name,r.required,b.id AS binding_id,b.secret_ref
               FROM marie_runtime.extension_credential_requirements r
               LEFT JOIN marie_runtime.extension_credential_bindings b
                 ON b.requirement_id=r.id AND b.organization_id=$2 AND b.install_id=$3
                AND b.status='active' AND b.owner_type='organization' AND b.workspace_id IS NULL
               WHERE r.provider_id=$1""",
            tool['provider_id'],
            job['organization_id'],
            tool['install_id'],
        )
    if len({row['name'] for row in credentials}) != len(credentials) or any(
        row['required'] and not row['secret_ref'] for row in credentials
    ):
        raise ValueError('Missing or ambiguous organization credential')
    ref, digest = await asyncio.to_thread(
        inspect_installed_archive,
        job['organization_id'],
        tool['source_digest'],
        package_root,
        mount,
    )
    if ref != tool['package_ref'] or digest != plugin.get('package_digest'):
        raise ValueError('Connector package changed')
    spec = PluginInvocationSpec(
        action_type='tool',
        action_id=tool['tool_ref'],
        install_id=str(tool['install_id']),
        provider_id=str(tool['provider_id']),
        provider_ref=tool['provider_ref'],
        package_id=str(tool['package_id']),
        package_ref=ref,
        package_digest=digest,
        package_trust_level=tool['trust_level'],
        credential_binding_ids=[
            str(row['binding_id']) for row in credentials if row['binding_id']
        ],
        credential_requirements=[
            dict(
                name=row['name'], required=row['required'], secret_ref=row['secret_ref']
            )
            for row in credentials
        ],
    )
    controls = {
        'plugin',
        'operation',
        'resource',
        'layout',
        'credential_requirements',
        'organization_id',
        'workspace_id',
        'user_id',
        'credential_binding_ids',
        'credentials',
        'runtime_policy',
        'invocation_envelope',
    }
    payload = {
        'type': 'tool',
        'action': 'invoke_tool',
        'provider': tool['provider_ref'].split('/')[-1],
        'tool': tool['tool_ref'].split('/')[-1],
        'tool_parameters': {
            key: value for key, value in params.items() if key not in controls
        },
    }
    return org, str(metadata.get('user_id') or ''), spec, payload
