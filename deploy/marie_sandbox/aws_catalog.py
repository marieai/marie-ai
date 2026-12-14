"""Build-time installation of a signed daemon and package catalog."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def install(public_key: str) -> None:
    """Check the exact catalog bytes and each file before it enters the release."""
    root = Path('/catalog')
    key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(public_key, validate=True)
    )
    manifest = (root / 'manifest.json').read_bytes()
    key.verify((root / 'manifest.sig').read_bytes(), manifest)
    entries = json.loads(manifest)
    if 'marie-plugin-daemon' not in entries or not any(
        name.endswith('.zip') for name in entries
    ):
        raise ValueError('Missing daemon or packages')
    for name, digest in entries.items():
        daemon = name == 'marie-plugin-daemon'
        if not daemon and not re.fullmatch(r'[0-9a-f]{64}\.(zip|toml)', name):
            raise ValueError('Unexpected catalog entry')
        source = root / name
        if (
            source.is_symlink()
            or hashlib.sha256(source.read_bytes()).hexdigest() != digest
        ):
            raise ValueError('Catalog mismatch')
        dest = Path('/usr/local/bin' if daemon else '/opt/marie/plugins') / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        dest.chmod(0o555 if daemon else 0o444)


if __name__ == '__main__':
    install(sys.argv[1])
