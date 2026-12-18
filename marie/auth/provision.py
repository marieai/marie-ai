"""Enroll deployment credentials in the gateway database from an operator environment."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import re
import secrets
import stat
import tempfile
from pathlib import Path
from uuid import UUID

import psycopg
from dotenv import dotenv_values

from marie.auth.api_key_manager import KeyGenerator
from marie.auth.boot_check import validate_auth_at_startup
from marie.constants import __config_dir__
from marie.excepts import BadConfigSource, RuntimeFailToStart

DEFAULT_ENV_FILE = Path(__config_dir__) / '.env'
DATABASE_SETTINGS = {
    'PGHOST': ('POSTGRES_HOSTNAME', 'POSTGRES_HOST'),
    'PGPORT': ('POSTGRES_PORT',),
    'PGDATABASE': ('POSTGRES_DB',),
    'PGUSER': ('POSTGRES_USER',),
    'PGPASSWORD': ('POSTGRES_PASSWORD',),
}
SCOPES = (
    'gateway:service',
    'runtime-observability',
    'runtime-routing-admin',
    'event-management',
    'job:cancel',
)


def _database_environment(env_file: Path | None) -> dict[str, str]:
    path = env_file or DEFAULT_ENV_FILE
    try:
        with path.open(encoding='utf-8') as stream:
            settings = dotenv_values(stream=stream)
    except FileNotFoundError:
        if env_file is not None:
            raise ValueError(f'Gateway environment file not found: {path}') from None
        settings = {}

    # Resolve aliases within each source so a shell override always wins.
    values = {}
    for target, aliases in DATABASE_SETTINGS.items():
        for source in (os.environ, settings):
            value = next((source[k] for k in (target, *aliases) if source.get(k)), None)
            if value is not None:
                values[target] = value
                break
    if env_file is not None and not values:
        raise ValueError(f'No PostgreSQL settings found in {path} or the environment')
    if any(
        source.get(k)
        for source in (os.environ, settings)
        for k in ('POSTGRES_HOSTNAME', 'POSTGRES_HOST', 'POSTGRES_USER')
    ):
        # The gateway profile uses postgres even when its login has a different name.
        values.setdefault('PGDATABASE', 'postgres')
    return values


def enroll(
    connection: psycopg.Connection,
    name: str,
    token: str,
    scopes: list[str],
    fabrics: list[str],
) -> UUID:
    """Enroll once. A repeated command cannot change grants or restore a revoked key."""
    validate_auth_at_startup({'keys': [{'name': name, 'api_key': token}]})
    if not token.startswith('mas_'):
        raise ValueError('Deployment credentials require a service token')
    if any(role.startswith('runtime-') for role in scopes) and not fabrics:
        raise ValueError('Runtime permissions require at least one --fabric')
    digest = hashlib.sha256(token.encode('ascii')).hexdigest()
    row = connection.execute(
        """INSERT INTO marie_runtime.api_key
               (name,key_hash,key_prefix,key_type,roles,allowed_fabrics)
           VALUES (%s,%s,%s,'deployment',%s,%s)
           ON CONFLICT (key_hash) DO NOTHING RETURNING id""",
        (name, digest, token[:10], sorted(set(scopes)), sorted(set(fabrics))),
    ).fetchone()
    if not row:
        raise ValueError('Credential already registered. Use a new token to rotate.')
    return row[0]


async def _install_schema(dsn: str) -> None:
    from marie.scheduler.repository import JobRepository
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    pool = AsyncPostgresConnectionPool()
    try:
        await pool.initialize_dsn(dsn, max_size=1)
        await JobRepository(config={}, pool=pool).create_tables()
    finally:
        await pool.close()


def _m3forge_security_dir() -> Path:
    directory = os.environ.get('M3FORGE_SECURITY_DIR')
    if directory:
        return Path(directory)
    return (
        Path(os.environ.get('DATA_DIR') or '/mnt/data/marie-ai')
        / 'security'
        / 'm3forge'
    )


def _workspace_secret_path() -> Path | None:
    if configured := os.environ.get('WORKSPACE_KEY_SECRET'):
        if (
            len(configured.strip().encode()) < 32
            or configured == 'your-access-secret-change-in-production'
        ):
            raise ValueError('Use a private WORKSPACE_KEY_SECRET of at least 32 bytes')
        return None
    if configured := os.environ.get('WORKSPACE_KEY_SECRET_FILE'):
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError('Use an absolute path for WORKSPACE_KEY_SECRET_FILE')
        return path
    directory = _m3forge_security_dir()
    if not directory.is_absolute():
        raise ValueError('Use an absolute path for M3FORGE_SECURITY_DIR or DATA_DIR')
    return directory / 'workspace-key-secret'


def _ensure_workspace_secret(path: Path) -> None:
    # Match M3Forge's file format and publish with an exclusive link so that
    # concurrent M3Forge activation can only see a complete secret.
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.exists():
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix='.workspace-key-'
        ) as temp:
            temp.write(secrets.token_hex(32).encode('ascii'))
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, path)
            except FileExistsError:
                pass
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_mode & 0o077
            or info.st_uid != os.getuid()
        ):
            raise ValueError(
                'M3Forge signing secret must be a private file owned by the M3Forge user'
            )
        if not re.fullmatch(rb'[0-9a-f]{64}', stream.read(65)):
            raise ValueError(
                'Restore the original M3Forge signing secret before bootstrap'
            )


def bootstrap(connection: psycopg.Connection, output: Path, fabric: str) -> UUID:
    """Prepare the M3Forge signing secret and enroll the first infrastructure key."""
    if not fabric or fabric != fabric.strip():
        raise ValueError('Supply a fabric ID')
    if output.is_symlink() or output.exists():
        raise ValueError('Refusing to overwrite the gateway token file')
    if output.parent == _m3forge_security_dir():
        if not output.is_absolute():
            raise ValueError(
                'Use an absolute path for M3FORGE_SECURITY_DIR or DATA_DIR'
            )
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    elif not output.parent.is_dir():
        raise ValueError('Choose an existing directory for the gateway token')
    signing_file = _workspace_secret_path()
    if signing_file and output.resolve() == signing_file.resolve():
        raise ValueError(
            'Choose separate files for the gateway token and M3Forge signing secret'
        )
    with connection.transaction():
        connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('marie.gateway.bootstrap', 0))"
        )
        installed = connection.execute(
            """SELECT EXISTS (
                SELECT FROM pg_class
                WHERE relnamespace IN (to_regnamespace('marie_scheduler'),
                                       to_regnamespace('marie_runtime'))
            )"""
        ).fetchone()[0]
        if not installed:
            asyncio.run(_install_schema(connection.info.dsn))
        if not connection.execute(
            "SELECT to_regprocedure('marie_runtime.resolve_gateway_key(text)') IS NOT NULL"
        ).fetchone()[0]:
            raise ValueError(
                'Existing database is missing the gateway key resolver. Check the SQL bundle.'
            )
        if connection.execute(
            "SELECT EXISTS (SELECT FROM marie_runtime.api_key WHERE key_type='deployment')"
        ).fetchone()[0]:
            raise ValueError(
                'An infrastructure key already exists. Use --token-env for additional keys or rotation.'
            )

        token = KeyGenerator.generate_key('mas_')
        key_id = enroll(
            connection,
            'm3forge-infrastructure',
            token,
            ['gateway:service', 'runtime-observability'],
            [fabric],
        )
        if signing_file:
            _ensure_workspace_secret(signing_file)
        # A failed exclusive write rolls back enrollment. Never replace an existing file.
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'w', encoding='ascii') as stream:
            stream.write(token)
            stream.flush()
            os.fsync(stream.fileno())
        return key_id


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options shared by marie gateway-key and the standalone module."""
    parser.add_argument(
        '--env-file',
        type=Path,
        metavar='FILE',
        help='Read database settings from this file (default: gateway config/.env). Shell variables take precedence.',
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        '--bootstrap',
        nargs='?',
        const=True,
        type=Path,
        metavar='FILE',
        help='Initialize the gateway database and prepare both credentials under DATA_DIR/security/m3forge. FILE overrides the gateway token path.',
    )
    source.add_argument(
        '--token-env',
        metavar='VARIABLE',
        help='Enroll a token from this environment variable (default MARIE_GATEWAY_API_KEY).',
    )
    parser.add_argument('--name', help='Credential name for existing token enrollment')
    parser.add_argument(
        '--scope',
        choices=SCOPES,
        action='append',
        help='Permission for existing token enrollment',
    )
    parser.add_argument(
        '--fabric',
        action='append',
        default=[],
        help='Fabric ID (bootstrap default is default)',
    )


def run(args: argparse.Namespace) -> None:
    """Provision a key using the gateway database's libpq connection settings."""
    if args.bootstrap is True:
        args.bootstrap = _m3forge_security_dir() / 'gateway-token'
    if args.bootstrap:
        if args.name or args.scope or len(args.fabric) > 1:
            raise SystemExit(
                'Use --bootstrap with at most one --fabric ID and no --name or --scope.'
            )
    else:
        if not args.name or not args.scope:
            raise SystemExit(
                'Supply --bootstrap or use --name and --scope to enroll an existing token.'
            )
        token = os.environ.get(args.token_env or 'MARIE_GATEWAY_API_KEY')
        if not token:
            raise SystemExit('Missing token environment variable')
    try:
        # Both the enrollment connection and schema installer use libpq. The
        # connection DSN excludes the password, so supply it to both via PG*.
        os.environ.update(_database_environment(args.env_file))
        with psycopg.connect(autocommit=True) as connection:
            if args.bootstrap:
                key_id = bootstrap(
                    connection, args.bootstrap, (args.fabric or ['default'])[0]
                )
            else:
                key_id = enroll(connection, args.name, token, args.scope, args.fabric)
    except (BadConfigSource, ValueError, OSError) as error:
        raise SystemExit(str(error)) from None
    except RuntimeFailToStart as error:
        raise SystemExit(f'Gateway schema installation failed: {error}') from None
    except psycopg.Error as error:
        raise SystemExit(
            f'Gateway enrollment failed ({error.sqlstate or "connection error"})'
        ) from None
    print(f'Enrolled deployment credential {key_id}')
    if args.bootstrap:
        print(f'Saved the gateway token to {args.bootstrap}.')
        print(
            'Load the gateway token into MARIE_GATEWAY_API_KEY on the M3Forge API service.'
        )
        print('Enter MARIE_GATEWAY_API_KEY in the Gateway credential field.')
        if signing_file := _workspace_secret_path():
            print(f'M3Forge workspace signing secret ready at {signing_file}.')
            print(
                'For production, mount it on M3Forge API and seed hosts and set WORKSPACE_KEY_SECRET_FILE.'
            )
        else:
            print(
                'Keep the existing WORKSPACE_KEY_SECRET on the M3Forge API and seed processes.'
            )


def main() -> None:
    """Run standalone gateway key provisioning."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
