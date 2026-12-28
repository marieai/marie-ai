"""Protect per-registration webhook keys with the gateway's deployment key."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from marie.secret_store.m3forge import (
    publish_private_file,
    read_private_file,
    security_dir,
)
from marie.secret_store.resolver import CredentialResolver

if TYPE_CHECKING:
    import psycopg

    from marie.storage.database.postgres_pool import AsyncPostgresConnection

Purpose = Literal['source', 'target']

WEBHOOK_SIGNATURE_HEADER = 'Webhook-Signature'
WEBHOOK_NEXT_SIGNATURE_HEADER = f'{WEBHOOK_SIGNATURE_HEADER}-Next'


_KEY = 'MARIE_EVENT_WEBHOOK_MASTER_KEY'
_FILE = 'MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE'


def key_path() -> Path | None:
    """Resolve the shared file unless an environment credential takes precedence."""
    if os.environ.get(_KEY):
        return None
    explicit = os.environ.get(_FILE)
    path = Path(explicit) if explicit else security_dir() / 'event-webhook-master-key'
    if not path.is_absolute():
        raise ValueError('Use an absolute webhook key file path')
    return path


def _decode(value: bytes) -> bytes:
    raw = base64.b64decode(value, altchars=b'-_', validate=True)
    if len(value) != 44 or len(raw) != 32:
        raise ValueError('Expected a base64-encoded 32-byte webhook key')
    return raw


def _key_bytes() -> bytes:
    path = key_path()
    if path is None:
        configured = CredentialResolver().resolve_ref(f'env:{_KEY}')
        return _decode((configured or '').encode('ascii'))
    value = read_private_file(path, 47)
    return _decode(value[:-2] if value.endswith(b'\r\n') else value.removesuffix(b'\n'))


def _fingerprint(key: bytes) -> str:
    return hashlib.sha256(b'marie.event.webhook-key.v1/' + key).hexdigest()


_RESTORE = 'Restore the original webhook encryption key before saving signing secrets'


def bootstrap_key(connection: psycopg.Connection) -> None:
    """Initialize the deployment identity inside the bootstrap transaction."""
    # Platform bootstrap serializes initialization with its transaction lock.
    pinned, has_secrets = connection.execute(
        """SELECT (SELECT fingerprint FROM marie_runtime.event_webhook_key_identity),
                  EXISTS (SELECT FROM marie_runtime.event_webhook_secret)"""
    ).fetchone()
    if pinned is None and has_secrets:
        raise ValueError(_RESTORE)
    path = key_path()
    if path and not os.environ.get(_FILE) and not os.path.lexists(path):
        if pinned is not None:
            raise ValueError(_RESTORE)
        publish_private_file(path, base64.b64encode(os.urandom(32)))
    fingerprint = _fingerprint(_key_bytes())
    if pinned is None:
        connection.execute(
            'INSERT INTO marie_runtime.event_webhook_key_identity(fingerprint) VALUES (%s)',
            (fingerprint,),
        )
    elif pinned != fingerprint:
        raise ValueError(_RESTORE)


async def prepare_registration_key(
    conn: AsyncPostgresConnection, organization_id: UUID, actor_id: UUID | None
) -> AESGCM:
    """Verify the deployment identity and seal with the exact key checked."""
    if actor_id:
        if not await conn.fetchval(
            """SELECT 1 FROM marie_runtime.organization_membership m
               JOIN marie_runtime."user" u ON u.id=m.user_id
               WHERE m.organization_id=$1 AND m.user_id=$2 AND m.status='active'
                 AND m.role IN ('owner','admin') AND u.is_active FOR SHARE OF m,u""",
            organization_id,
            actor_id,
        ):
            raise PermissionError('Active organization administrator required')
        await conn.execute(
            "SELECT set_config('marie.webhook_actor',$1,true)", str(actor_id)
        )
    try:
        key = await asyncio.to_thread(_key_bytes)
    except (OSError, ValueError) as error:
        raise ValueError(
            'Webhook encryption key unavailable. Run platform bootstrap for a new '
            'installation. Restore the original key on an existing installation.'
        ) from error
    matches = await conn.fetchval(
        'SELECT fingerprint=$1 FROM marie_runtime.event_webhook_key_identity',
        _fingerprint(key),
    )
    if matches is None:
        raise ValueError('Run platform bootstrap before saving webhook secrets')
    if not matches:
        raise ValueError(_RESTORE)
    return AESGCM(key)


def _cipher() -> AESGCM:
    try:
        return AESGCM(_key_bytes())
    except (OSError, ValueError) as error:
        raise RuntimeError('Shared webhook encryption key unavailable') from error


def _context(
    purpose: Purpose,
    organization_id: UUID,
    registration_id: UUID,
) -> bytes:
    if purpose not in {'source', 'target'}:
        raise ValueError('Invalid webhook credential purpose')
    return (
        b'marie.webhook.org.v1/'
        + purpose.encode()
        + UUID(str(organization_id)).bytes
        + UUID(str(registration_id)).bytes
    )


def seal(
    secret: str,
    *,
    organization_id: UUID,
    registration_id: UUID,
    purpose: Purpose,
    cipher: AESGCM,
) -> bytes:
    """Encrypt a signing credential for one source or target registration."""
    if not isinstance(secret, str) or not 16 <= len(secret.encode()) <= 4096:
        raise ValueError('Webhook signing key must contain 16 to 4096 bytes')
    nonce = os.urandom(12)
    return nonce + cipher.encrypt(
        nonce,
        secret.encode(),
        _context(purpose, organization_id, registration_id),
    )


def unseal(
    ciphertext: bytes,
    *,
    organization_id: UUID,
    registration_id: UUID,
    purpose: Purpose,
    cipher: AESGCM | None = None,
) -> str:
    """Recover an authenticated signing credential for the specified registration."""
    data = bytes(ciphertext)
    try:
        return (
            (cipher or _cipher())
            .decrypt(
                data[:12],
                data[12:],
                _context(purpose, organization_id, registration_id),
            )
            .decode()
        )
    except (ValueError, InvalidTag) as error:
        raise RuntimeError('Webhook signing credential unavailable') from error


async def save_registration_secret(
    conn: AsyncPostgresConnection,
    organization_id: UUID,
    registration_id: UUID,
    purpose: Purpose,
    alias: str,
    secret: str | None,
    existing: bool,
    actor_id: UUID | None,
) -> bool:
    """Create a bound key or rotate one through the trusted operator CLI."""
    if secret is None:
        if existing:
            return False
        raise ValueError('A new webhook requires a signing secret')
    if not isinstance(secret, str):
        raise ValueError('Expected a webhook signing secret')
    if actor_id and existing:
        raise PermissionError('Rotate existing webhook secrets in Signing Keys')
    direction = 'inbound' if purpose == 'source' else 'outbound'
    master = await prepare_registration_key(conn, organization_id, actor_id)
    owner = dict(
        organization_id=organization_id,
        registration_id=registration_id,
        purpose=purpose,
        cipher=master,
    )
    if existing:
        old = await conn.fetchval(
            """SELECT signing_ciphertext FROM marie_runtime.event_webhook_secret
               WHERE organization_id=$1 AND direction=$2 AND id=$3 FOR UPDATE""",
            organization_id,
            direction,
            registration_id,
        )
        if not old:
            raise ValueError('Missing webhook secret')
        if hmac.compare_digest(unseal(old, **owner).encode(), secret.encode()):
            return False
        # The operator CLI has no expiry input. Keep a future expiry on rotation.
        await conn.execute(
            """UPDATE marie_runtime.event_webhook_secret
               SET signing_ciphertext=$4,
                   signing_expires_at=CASE WHEN signing_expires_at > clock_timestamp() THEN signing_expires_at END
               WHERE organization_id=$1 AND direction=$2 AND id=$3""",
            organization_id,
            direction,
            registration_id,
            seal(secret, **owner),
        )
    else:
        inserted = await conn.fetchval(
            """INSERT INTO marie_runtime.event_webhook_secret
               (organization_id,direction,id,name,signing_ciphertext,assigned_at)
               VALUES ($1,$2,$3,$4,$5,clock_timestamp())
               ON CONFLICT (organization_id,direction,name) DO NOTHING RETURNING id""",
            organization_id,
            direction,
            registration_id,
            alias,
            seal(secret, **owner),
        )
        if not inserted:
            raise ValueError(
                'A webhook secret with this name already exists for this direction'
            )
    return True
