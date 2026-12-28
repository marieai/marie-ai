from __future__ import annotations

import base64
import hmac
import os
import stat
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest

from marie.events.signing_keys import (
    _cipher,
    bootstrap_key,
    key_path,
    seal,
    unseal,
)
from marie.events.webhook_sources import load_webhook, provision_source
from marie.storage.database.postgres_pool import AsyncPostgresConnection


@pytest.fixture
def shared_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (
        'MARIE_EVENT_WEBHOOK_MASTER_KEY',
        'MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE',
        'M3FORGE_SECURITY_DIR',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DATA_DIR', str(tmp_path))
    path = tmp_path / 'security/m3forge/event-webhook-master-key'
    assert key_path() == path
    return path


@pytest.mark.asyncio
async def test_bootstrap_registration_and_missing_key_recovery(
    event_database: tuple[str, UUID], shared_key: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dsn, org = event_database
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as raw:
        conn = AsyncPostgresConnection(raw)
        secret = os.urandom(32).hex()
        spec = dict(type='invoice.received', id_path='$.id', data_path='$.data')

        async def register(alias: str) -> UUID:
            return await provision_source(
                conn,
                alias,
                'webhook',
                spec,
                self_service=True,
                organization_id=org,
                signing_secret=secret,
            )

        with pytest.raises(ValueError, match='bootstrap'):
            await register('before-bootstrap')
        assert not shared_key.exists()
        with monkeypatch.context() as env:
            env.setenv(
                'MARIE_EVENT_WEBHOOK_MASTER_KEY',
                base64.b64encode(os.urandom(32)).decode(),
            )
            with pytest.raises(ValueError, match='bootstrap'):
                await register('unverified-key')
            assert not await conn.fetchval(
                'SELECT EXISTS (SELECT FROM marie_runtime.event_webhook_key_identity)'
            )
        with psycopg.connect(dsn) as setup:
            bootstrap_key(setup)
        first = await register('first')
        assert stat.S_IMODE(shared_key.stat().st_mode) == 0o600
        assert stat.S_IMODE(shared_key.parent.stat().st_mode) == 0o700
        original = shared_key.read_bytes()
        assert len(base64.b64decode(original, validate=True)) == 32
        second = await register('second')
        assert shared_key.read_bytes() == original
        assert (await load_webhook(conn, first)).signing_secret == secret
        replacement = os.urandom(32).hex()
        body = b'{"id":"abc"}'

        def accepts(binding, value: str) -> bool:
            signature = 'sha256=' + hmac.digest(value.encode(), body, 'sha256').hex()
            return binding.authenticated(body, signature)

        async with conn.transaction():
            await conn.execute(
                "SELECT set_config('marie.webhook_grace_seconds','3600',true)"
            )
            await conn.execute(
                """UPDATE marie_runtime.event_webhook_secret
                   SET signing_ciphertext=$1 WHERE id=$2""",
                seal(
                    replacement,
                    cipher=_cipher(),
                    organization_id=org,
                    registration_id=first,
                    purpose='source',
                ),
                first,
            )
        current = await load_webhook(conn, first)
        assert accepts(current, replacement) and accepts(current, secret)
        assert not accepts(current, os.urandom(32).hex())
        assert replacement not in repr(current) and secret not in repr(current)
        assert await conn.fetchval(
            """SELECT array_agg(action ORDER BY version) FROM marie_runtime.event_webhook_secret_history
               WHERE registration_id=$1""",
            first,
        ) == ['created', 'rotated']
        # Immediate replacement invalidates both earlier secrets.
        newer = os.urandom(32).hex()
        await provision_source(
            conn,
            'first',
            'webhook',
            spec,
            self_service=True,
            organization_id=org,
            signing_secret=newer,
        )
        current = await load_webhook(conn, first)
        assert (
            accepts(current, newer)
            and not accepts(current, secret)
            and not accepts(current, replacement)
        )
        await conn.execute(
            """UPDATE marie_runtime.event_webhook_secret
               SET signing_expires_at=clock_timestamp()+interval '100 milliseconds' WHERE id=$1""",
            first,
        )
        await conn.execute("SELECT pg_sleep(0.12)")
        assert await load_webhook(conn, first) is None
        await register('first')
        restored = await load_webhook(conn, first)
        assert accepts(restored, secret) and not accepts(restored, newer)
        assert await load_webhook(conn, second) is not None
        shared_key.write_bytes(base64.b64encode(os.urandom(32)))
        with pytest.raises(ValueError, match='Restore'):
            await register('different-key')
        shared_key.unlink()
        with pytest.raises(RuntimeError, match='encryption key unavailable'):
            await load_webhook(conn, second)
        with pytest.raises(ValueError, match='Restore'):
            await register('third')
        with psycopg.connect(dsn) as setup, pytest.raises(ValueError, match='Restore'):
            bootstrap_key(setup)
        assert not shared_key.exists()


def test_private_file_and_override_precedence(
    shared_key: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = shared_key.parents[2] / 'custom'
    monkeypatch.setenv('M3FORGE_SECURITY_DIR', str(directory))
    path = directory / shared_key.name
    assert key_path() == path
    directory.mkdir(mode=0o700)
    material = base64.urlsafe_b64encode(os.urandom(32))
    path.write_bytes(material + b'\n')
    path.chmod(0o400)
    org, reg = uuid4(), uuid4()
    secret = os.urandom(32).hex()
    data = seal(
        secret,
        cipher=_cipher(),
        organization_id=org,
        registration_id=reg,
        purpose='target',
    )

    def read() -> str:
        return unseal(data, organization_id=org, registration_id=reg, purpose='target')

    assert read() == secret
    monkeypatch.setenv(
        'MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE', str(directory / 'missing')
    )
    assert key_path() == directory / 'missing'
    with pytest.raises(RuntimeError):
        read()
    monkeypatch.setenv('MARIE_EVENT_WEBHOOK_MASTER_KEY', material.decode())
    assert key_path() is None
    assert read() == secret
    monkeypatch.setenv('MARIE_EVENT_WEBHOOK_MASTER_KEY', 'malformed')
    with pytest.raises(RuntimeError):
        read()
    monkeypatch.delenv('MARIE_EVENT_WEBHOOK_MASTER_KEY')
    monkeypatch.setenv('MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE', str(path))
    assert read() == secret
    path.chmod(0o644)
    with pytest.raises(RuntimeError):
        read()
    path.chmod(0o600)
    link = directory / 'link'
    link.symlink_to(path)
    monkeypatch.setenv('MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE', str(link))
    with pytest.raises(RuntimeError):
        read()
    assert not shared_key.exists()


@pytest.mark.parametrize('direction', ['inbound', 'outbound'])
def test_registration_requires_matching_organization_and_direction(
    event_database: tuple[str, UUID], direction: str
) -> None:
    dsn, org = event_database
    other, credential = uuid4(), uuid4()
    source = """INSERT INTO marie_runtime.event_source_registration
        (organization_id,id,alias,kind,source,spec)
        VALUES (%s,%s,'probe','webhook','urn:test:probe','{}')"""
    target = """INSERT INTO marie_runtime.event_target_registration
        (organization_id,id,alias,spec,binding_digest,managed_by)
        VALUES (%s,%s,'probe','{"type":"http"}',repeat('a',64),'operator')"""
    matching, opposite = (
        (source, target) if direction == 'inbound' else (target, source)
    )
    with psycopg.connect(dsn) as db:
        db.execute(
            """INSERT INTO marie_runtime.organization(id,name,slug,owner_id)
               VALUES (%s,'Other','other',%s)""",
            (other, uuid4()),
        )
        db.execute(
            """INSERT INTO marie_runtime.event_webhook_secret
               (organization_id,direction,id,name,signing_ciphertext,assigned_at)
               VALUES (%s,%s,%s,'probe',%s,now())""",
            (org, direction, credential, os.urandom(32)),
        )
        for query, owner in [(matching, other), (opposite, org)]:
            with (
                pytest.raises(psycopg.errors.ForeignKeyViolation) as error,
                db.transaction(),
            ):
                db.execute(query, (owner, credential))
            assert error.value.diag.constraint_name.endswith('_signing_secret')
        db.execute(matching, (org, credential))
        db.rollback()
