"""Verify the deployment-signed image manifest before running an isolated agent worker."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def load_profile(
    directory: Path,
    expected_digest: str,
    public_key: str,
    *,
    verify_assets: bool = True,
) -> dict:
    """Return the pinned profile after verifying its signature and asset digests."""
    raw = (directory / 'profile.json').read_bytes()
    if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError('Agent profile digest mismatch')
    key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(public_key, validate=True)
    )
    sig = base64.b64decode(
        (directory / 'profile.sig').read_bytes().strip(), validate=True
    )
    key.verify(sig, raw)
    profile = json.loads(raw)
    assets = ('firecracker', 'jailer', 'kernel', 'rootfs')
    if set(profile) - {'capability'} != {
        'model',
        'model_url',
        'sdk_version',
        *(name + '_sha256' for name in assets),
    }:
        raise ValueError('Invalid agent profile fields')
    capability = profile.get('capability', 'text')
    if capability not in ('text', 'invoice'):
        raise ValueError('Invalid agent profile capability')
    profile['capability'] = capability
    url = urlsplit(profile['model_url'])
    if (
        not profile['model']
        or profile['sdk_version'] != '1.69.0'
        or url.username
        or url.password
        or not url.hostname
        or url.query
        or url.fragment
        or not url.path.endswith('/chat/completions')
        or not (
            url.scheme == 'https'
            or (
                url.scheme == 'http'
                and url.hostname in ('127.0.0.1', '::1', 'localhost')
            )
        )
    ):
        raise ValueError('Invalid agent model profile')
    for name in assets:
        digest = profile[name + '_sha256']
        if not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid {name} digest')
        if verify_assets:
            with (directory / name).open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Invalid {name} asset')
    return profile
