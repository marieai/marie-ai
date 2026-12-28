from __future__ import annotations

import asyncio
import hashlib
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from marie.auth import provision
from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.constants import __default_psql_dir__
from tests.integration.scheduler._queue_consumer_harness import owned_database


async def run_bootstrap(
    database: dict,
    destination: Path,
    *,
    env_file: Path | None = None,
    use_default: bool = False,
) -> tuple[int, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PG', 'POSTGRES_'))}
    env.pop('WORKSPACE_KEY_SECRET', None)
    env.pop('WORKSPACE_KEY_SECRET_FILE', None)
    env.pop('M3FORGE_SECURITY_DIR', None)
    env.pop('MARIE_EVENT_WEBHOOK_MASTER_KEY', None)
    env.pop('MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE', None)
    env['DATA_DIR'] = str(destination.parent)
    env['MARIE_DEFAULT_MOUNT'] = str(destination.parent)
    env['MARIE_PSQL_DIR'] = __default_psql_dir__
    if env_file is None:
        env.update(
            PGHOST=database['hostname'],
            PGPORT=str(database['port']),
            PGUSER=database['username'],
            PGDATABASE=database['database'],
        )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        '-m',
        'marie',
        'gateway-key',
        '--bootstrap',
        *([] if use_default else [str(destination)]),
        '--fabric',
        'default',
        *(['--env-file', str(env_file)] if env_file else []),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    output, _ = await process.communicate()
    return process.returncode, output.decode()


@pytest.mark.asyncio
async def test_gateway_first_install_without_studio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / 'gateway-token'
    async with owned_database(install_schema=False) as (repo, conn, database):
        code, output = await run_bootstrap(database, destination)
        assert code == 0, output
        assert stat.S_IMODE(destination.stat().st_mode) == 0o600
        token = destination.read_text()
        assert token.startswith('mas_') and KeyGenerator.validate_key(token)
        signing_file = tmp_path / 'security/m3forge/workspace-key-secret'
        signing_secret = signing_file.read_text()
        assert len(signing_secret) == 64 and len(bytes.fromhex(signing_secret)) == 32
        assert stat.S_IMODE(signing_file.stat().st_mode) == 0o600
        assert signing_secret not in output and token not in output
        assert str(signing_file) in output
        assert await repo.is_installed()
        assert not await conn.fetchval("SELECT to_regnamespace('marie_studio')")
        assert not await conn.fetchval(
            'SELECT count(*) FROM marie_runtime.workspace_identity'
        )
        assert (
            await conn.fetchval("SELECT key_hash FROM marie_runtime.api_key")
            == hashlib.sha256(token.encode()).hexdigest()
        )
        monkeypatch.setattr(APIKeyManager, '_keys', {})
        monkeypatch.setattr(APIKeyManager, '_database', repo)
        assert await APIKeyManager.authenticate(token)
        assert APIKeyManager.is_service(token)
        assert APIKeyManager.can_observe_runtime(token, 'default')
        assert not APIKeyManager.can_observe_runtime(token, 'other')
        assert not APIKeyManager.can_admin_runtime_routing(token, 'default')
        assert not APIKeyManager.uses_default_job_organization(token)
        assert not APIKeyManager.can_delegate_job_cancellation(token)

        code, output = await run_bootstrap(database, destination)
        assert code != 0 and token not in output
        assert destination.read_text() == token
        assert signing_file.read_text() == signing_secret
        await conn.execute('UPDATE marie_runtime.api_key SET enabled=false')
        other = tmp_path / 'other-token'
        code, output = await run_bootstrap(database, other)
        assert code != 0 and not other.exists()
        assert await conn.fetchval('SELECT count(*) FROM marie_runtime.api_key') == 1
        assert await APIKeyManager.authenticate(token) is None


@pytest.mark.asyncio
async def test_gateway_started_before_enrollment(tmp_path: Path) -> None:
    signing_file = tmp_path / 'security/m3forge/workspace-key-secret'
    signing_file.parent.mkdir(parents=True)
    original = os.urandom(32).hex()
    signing_file.write_text(original)
    signing_file.chmod(0o600)
    async with owned_database() as (_, conn, database):
        code, output = await run_bootstrap(database, tmp_path / 'gateway-token')
        assert signing_file.read_text() == original and original not in output
        assert code == 0, output
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_runtime.api_key WHERE key_type='deployment'"
            )
            == 1
        )


@pytest.mark.asyncio
async def test_concurrent_bootstrap_issues_one_credential(tmp_path: Path) -> None:
    async with owned_database(install_schema=False) as (_, conn, database):
        files = [tmp_path / name for name in ('first', 'second')]
        results = await asyncio.gather(
            *(run_bootstrap(database, path) for path in files)
        )
        assert sum(code == 0 for code, _ in results) == 1
        assert sum('already exists' in output for _, output in results) == 1
        assert sum(path.exists() for path in files) == 1
        assert await conn.fetchval('SELECT count(*) FROM marie_runtime.api_key') == 1


@pytest.mark.asyncio
async def test_existing_database_without_resolver_is_untouched(tmp_path: Path) -> None:
    async with owned_database(install_schema=False) as (_, conn, database):
        await conn.execute('CREATE SCHEMA marie_runtime')
        await conn.execute('CREATE TABLE marie_runtime.api_key (id uuid)')
        destination = tmp_path / 'gateway-token'
        code, output = await run_bootstrap(database, destination)
        assert code != 0 and 'missing the gateway key resolver' in output
        assert not destination.exists()
        assert not await conn.fetchval("SELECT to_regnamespace('marie_scheduler')")
        assert await conn.fetchval('SELECT count(*) FROM marie_runtime.api_key') == 0


def test_default_gateway_env_and_shell_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in list(os.environ):
        if key.startswith(('PG', 'POSTGRES_')):
            monkeypatch.delenv(key)
    fixture = tmp_path / 'gateway.conf'
    fixture.write_text(
        'POSTGRES_HOSTNAME=db.internal\nPOSTGRES_USER=operator\n'
        'POSTGRES_PASSWORD="fake # password"\nPGPORT=4444\nUNRELATED_VALUE=ignored\n'
    )
    monkeypatch.setattr(provision, 'DEFAULT_ENV_FILE', fixture)
    monkeypatch.setenv('PGUSER', 'shell-user')
    monkeypatch.setenv('POSTGRES_PORT', '5555')
    assert provision._database_environment(None) == {
        'PGHOST': 'db.internal',
        'PGPASSWORD': 'fake # password',
        'PGUSER': 'shell-user',
        'PGPORT': '5555',
        'PGDATABASE': 'postgres',
    }


@pytest.mark.asyncio
async def test_bootstrap_from_gateway_settings_only(tmp_path: Path) -> None:
    async with owned_database(install_schema=False) as (_, conn, database):
        destination = tmp_path / 'token'
        fixture = tmp_path / 'gateway.conf'
        fixture.write_text(
            f"POSTGRES_HOSTNAME={database['hostname']}\nPOSTGRES_PORT={database['port']}\n"
            f"POSTGRES_USER={database['username']}\nPOSTGRES_DB={database['database']}\n"
            "POSTGRES_PASSWORD='synthetic password'\n"
        )
        code, output = await run_bootstrap(database, destination, env_file=fixture)
        assert code == 0, output
        assert 'synthetic password' not in output
        assert destination.read_text() not in output
        assert await conn.fetchval('SELECT count(*) FROM marie_runtime.api_key') == 1


@pytest.mark.asyncio
async def test_explicit_missing_env_file_stops_bootstrap(tmp_path: Path) -> None:
    destination = tmp_path / 'token'
    code, output = await run_bootstrap(
        {}, destination, env_file=tmp_path / 'missing.conf'
    )
    assert code != 0 and 'Gateway environment file not found' in output
    assert not destination.exists()


@pytest.mark.asyncio
async def test_unsafe_signing_file_prevents_enrollment(tmp_path: Path) -> None:
    signing_file = tmp_path / 'security/m3forge/workspace-key-secret'
    signing_file.parent.mkdir(parents=True)
    secret = os.urandom(32).hex()
    signing_file.write_text(secret)
    signing_file.chmod(0o644)
    destination = tmp_path / 'token'
    async with owned_database() as (_, conn, database):
        code, output = await run_bootstrap(database, destination)
        assert code != 0 and secret not in output
        assert not destination.exists() and signing_file.read_text() == secret
        assert await conn.fetchval('SELECT count(*) FROM marie_runtime.api_key') == 0


def test_signing_secret_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('WORKSPACE_KEY_SECRET', 'short')
    with pytest.raises(ValueError, match='at least 32 bytes'):
        provision._workspace_secret_path()
    monkeypatch.setenv('WORKSPACE_KEY_SECRET', os.urandom(32).hex())
    assert provision._workspace_secret_path() is None
    monkeypatch.delenv('WORKSPACE_KEY_SECRET')
    destination = tmp_path / 'm3forge' / 'signing'
    monkeypatch.setenv('WORKSPACE_KEY_SECRET_FILE', str(destination))
    assert provision._workspace_secret_path() == destination

    def ensure_secret(_: int) -> str:
        provision._ensure_workspace_secret(destination)
        return destination.read_text()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(ensure_secret, range(8)))) == 1
    assert list(destination.parent.iterdir()) == [destination]


@pytest.mark.asyncio
async def test_default_bootstrap_directory(tmp_path: Path) -> None:
    directory = tmp_path / 'security/m3forge'
    async with owned_database() as (_, conn, database):
        code, output = await run_bootstrap(
            database, tmp_path / 'unused', use_default=True
        )
        assert code == 0, output
        assert (
            await conn.fetchval('SELECT name FROM marie_runtime.api_key')
            == 'm3forge-infrastructure'
        )
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        assert {p.name for p in directory.iterdir()} == {
            'gateway-token',
            'workspace-key-secret',
            'event-webhook-master-key',
        }
        for path in directory.iterdir():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert str(path) in output and path.read_text() not in output
        assert await conn.fetchval('SELECT count(*) FROM marie_runtime.api_key') == 1


def test_m3forge_directory_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('WORKSPACE_KEY_SECRET_FILE', raising=False)
    monkeypatch.delenv('WORKSPACE_KEY_SECRET', raising=False)
    monkeypatch.setenv('DATA_DIR', str(tmp_path))
    folder = tmp_path / 'isolated-m3forge'
    monkeypatch.setenv('M3FORGE_SECURITY_DIR', str(folder))
    assert provision._workspace_secret_path() == folder / 'workspace-key-secret'
