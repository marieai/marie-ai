"""Protect per-registration webhook keys with the gateway's deployment key."""

from __future__ import annotations

import base64
import os
from typing import Literal
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from marie.secret_store.resolver import CredentialResolver

Purpose = Literal['source', 'target']


def _cipher() -> AESGCM:
    value = CredentialResolver().resolve_ref('env:MARIE_EVENT_WEBHOOK_MASTER_KEY')
    try:
        raw = base64.b64decode(value or '', altchars=b'-_', validate=True)
        if len(raw) != 32:
            raise ValueError
    except ValueError as error:
        raise RuntimeError('A 32-byte webhook encryption key is required') from error
    return AESGCM(raw)


def _context(
    purpose: Purpose,
    organization_id: UUID,
    tenant_id: UUID | None,
    registration_id: UUID,
) -> bytes:
    if purpose not in {'source', 'target'}:
        raise ValueError('Invalid webhook credential purpose')
    if tenant_id is None:
        return (
            b'marie.webhook.org.v1/'
            + purpose.encode()
            + UUID(str(organization_id)).bytes
            + UUID(str(registration_id)).bytes
        )
    return (
        b'marie.webhook.v1/'
        + purpose.encode()
        + b''.join(
            UUID(str(value)).bytes
            for value in (organization_id, tenant_id, registration_id)
        )
    )


def seal(
    secret: str,
    *,
    organization_id: UUID,
    tenant_id: UUID | None,
    registration_id: UUID,
    purpose: Purpose,
) -> bytes:
    """Encrypt a signing credential for one source or target registration."""
    if not isinstance(secret, str) or not 16 <= len(secret.encode()) <= 4096:
        raise ValueError('Webhook signing key must contain 16 to 4096 bytes')
    nonce = os.urandom(12)
    return nonce + _cipher().encrypt(
        nonce,
        secret.encode(),
        _context(purpose, organization_id, tenant_id, registration_id),
    )


def unseal(
    ciphertext: bytes,
    *,
    organization_id: UUID,
    tenant_id: UUID | None,
    registration_id: UUID,
    purpose: Purpose,
) -> str:
    """Recover an authenticated signing credential for the specified registration."""
    data = bytes(ciphertext)
    try:
        return (
            _cipher()
            .decrypt(
                data[:12],
                data[12:],
                _context(purpose, organization_id, tenant_id, registration_id),
            )
            .decode()
        )
    except (ValueError, InvalidTag) as error:
        raise RuntimeError('Webhook signing credential unavailable') from error
