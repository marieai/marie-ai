"""Verify the deployment-signed image manifest before running an isolated agent worker."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

LOCAL_PROFILE = 'local-repository-agent'
ASSETS = ('firecracker', 'jailer', 'kernel', 'rootfs')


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
    if profile.get('capability') != 'sandbox':
        raise ValueError('Expected the signed sandbox capability')
    if set(profile) != {
        'capability',
        'profile',
        *(name + '_sha256' for name in ASSETS),
    } or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}', profile['profile']):
        raise ValueError('Invalid sandbox profile')
    for name in ASSETS:
        digest = profile[name + '_sha256']
        if not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError(f'Invalid {name} digest')
        if verify_assets:
            with (directory / name).open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Invalid {name} asset')
    return profile


def main() -> None:
    """Generate the manifest to sign from the four measured build artifacts."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--sandbox', metavar='NAME', required=True)
    args = parser.parse_args()
    manifest = dict(capability='sandbox', profile=args.sandbox)
    entries = (args.directory / 'SHA256SUMS').read_text().splitlines()
    sums = {name: digest for digest, name in (entry.split() for entry in entries)}
    if len(entries) != len(ASSETS) or set(sums) != set(ASSETS):
        raise ValueError('Expected the complete Firecracker build output')
    manifest.update({name + '_sha256': sums[name] for name in ASSETS})
    with (args.directory / 'profile.json').open('x') as output:
        json.dump(manifest, output, sort_keys=True)


if __name__ == '__main__':
    main()
