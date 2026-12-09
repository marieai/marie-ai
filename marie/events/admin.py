"""Provision runtime event registrations with a trusted libpq connection."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from marie.events.json_codec import dumps, loads
from marie.events.target_registry import TargetRegistry
from marie.events.webhook_sources import (
    list_sources,
    provision_source,
    set_source_enabled,
)
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)


def _registration(options: argparse.Namespace) -> tuple[dict[str, Any], str | None]:
    if options.spec == '-' and options.signing_key_fd == 0:
        raise ValueError(
            'Use a file for the JSON specification when stdin carries the signing key'
        )
    spec = loads(
        sys.stdin.read()
        if options.spec == '-'
        else Path(options.spec).read_text(encoding='utf-8')
    )
    if not isinstance(spec, dict):
        raise ValueError('Expected a JSON object for the registration')
    if options.signing_key_fd is None:
        return spec, None
    if os.isatty(options.signing_key_fd):
        raise ValueError('Pass the signing key through a pipe or a file descriptor')
    with os.fdopen(os.dup(options.signing_key_fd), 'rb') as secret_input:
        data = secret_input.read(4099).removesuffix(b'\n').removesuffix(b'\r')
    if not 16 <= len(data) <= 4096:
        raise ValueError('Webhook signing key must contain 16 to 4096 bytes')
    try:
        return spec, data.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('Webhook signing key must be UTF-8 text') from exc


async def _run(options: argparse.Namespace) -> dict | list:
    owner = dict(organization_id=options.organization_id, tenant_id=options.tenant_id)
    if options.action == 'put':
        spec, secret = _registration(options)
    if options.resource == 'target':
        pool = AsyncPostgresConnectionPool()
        try:
            await pool.initialize_dsn('', min_size=1, max_size=1)
            registry = TargetRegistry(pool)
            scope = dict(**owner, workspace_id=options.workspace_id)
            if options.action == 'list':
                return await registry.list_targets(**scope, include_disabled=True)
            if options.action == 'put':
                return await registry.provision(
                    options.alias, spec, signing_secret=secret, **scope
                )
            return await registry.set_enabled(
                options.alias, options.action == 'enable', **scope
            )
        finally:
            await pool.close()
    async with await psycopg.AsyncConnection.connect('') as raw:
        conn = AsyncPostgresConnection(raw)
        if options.action == 'list':
            return await list_sources(conn, kind=options.kind, **owner)
        if options.action == 'put':
            registration_id = await provision_source(
                conn,
                options.alias,
                options.kind,
                spec,
                workspace_id=options.workspace_id,
                signing_secret=secret,
                **owner,
            )
            return {
                'id': str(registration_id),
                'alias': options.alias,
                'kind': options.kind,
            }
        enabled = options.action == 'enable'
        if not await set_source_enabled(conn, options.id, enabled, **owner):
            raise LookupError('Source registration not found')
        return {'id': str(options.id), 'enabled': enabled}


def main() -> None:
    """Manage registrations using PostgreSQL's standard connection settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--organization-id', required=True, type=UUID)
    parser.add_argument(
        '--tenant-id',
        type=UUID,
        help='Restrict use to this tenant for compatibility with private registrations',
    )
    resources = parser.add_subparsers(dest='resource', required=True)
    for resource in ('target', 'source'):
        actions = resources.add_parser(resource).add_subparsers(
            dest='action', required=True
        )
        for action in ('put', 'list', 'enable', 'disable'):
            command = actions.add_parser(action)
            if resource == 'target' or action == 'put':
                command.add_argument(
                    '--workspace-id',
                    type=UUID,
                    help='Select a historical workspace-restricted registration',
                )
            if action == 'put':
                command.add_argument('alias')
                command.add_argument('spec', help='JSON file path, or - for stdin')
                command.add_argument(
                    '--signing-key-fd',
                    type=int,
                    help='Read UTF-8 signing key from this descriptor (0 for stdin)',
                )
            elif action != 'list':
                if resource == 'target':
                    command.add_argument('alias')
                else:
                    command.add_argument('id', type=UUID)
            if resource == 'source' and action in {'list', 'put'}:
                command.add_argument(
                    '--kind',
                    choices=('external', 'workflow', 'webhook'),
                    required=action == 'put',
                )
    try:
        result = asyncio.run(_run(parser.parse_args()))
        print(dumps(result, indent=2))
    except psycopg.Error as exc:
        parser.exit(
            1, (exc.diag.message_primary or 'PostgreSQL operation failed') + '\n'
        )
    except (LookupError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
