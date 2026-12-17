"""Check the installed Firecracker manifest and guest assets against their SHA-256 pins."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

APPLICATION_PROFILE = 'signed-application-guest'
LOCAL_PROFILE = 'local-repository-agent'
ASSETS = ('firecracker', 'jailer', 'kernel', 'rootfs')


def load_profile(directory: Path, expected_digest: str) -> dict:
    """Return the pinned profile after checking all four asset digests."""
    raw = (directory / 'profile.json').read_bytes()
    if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError('Agent profile digest mismatch')
    profile = json.loads(raw)
    if not isinstance(profile, dict) or profile.get('capability') != 'sandbox':
        raise ValueError('Expected the sandbox capability')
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
        with (directory / name).open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError(f'Invalid {name} asset')
    return profile


def main() -> None:
    """Generate the manifest from the four measured build artifacts."""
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
