"""Validate a claim-bound, single-agent wheel before exposing Python files to Box."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import zipfile
from email.parser import BytesParser
from pathlib import Path
from uuid import UUID

from .model_contract import model_selection
from .tool_contract import assigned_tools

WORKLOAD = 'repository-agent'
MANIFEST_LIMIT = 64 * 1024
WHEEL_LIMIT = 4 * 1024 * 1024
EXPANDED_LIMIT = 4 * 1024 * 1024
PYTHON_FILES = ('__init__.py', '__main__.py', 'agent.py')
SOURCE_FILES = (*PYTHON_FILES, 'pyproject.toml')


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_file(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('Expected a regular package file')
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError('Package file exceeds its size limit')
    return data


def _object(pairs: list) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate package manifest field')
    return value


def validate_manifest(raw: bytes, org: str, agent: str, digest: str) -> dict:
    """Accept only the recipient and runtime contract covered by the admitted digest."""
    if not 0 < len(raw) <= MANIFEST_LIMIT or sha256(raw) != digest:
        raise ValueError('Package manifest digest mismatch')
    identity = json.dumps([str(UUID(org)), str(UUID(agent))], separators=(',', ':'))
    module = 'studio_agent_' + sha256(identity.encode())
    try:
        manifest = json.loads(raw, object_pairs_hook=_object)
    except RecursionError as error:
        raise ValueError('Excessive package manifest nesting') from error
    if not isinstance(manifest, dict):
        raise ValueError('Invalid package manifest')
    expected = {
        'schemaVersion': 1,
        'organizationId': str(UUID(org)),
        'agentId': str(UUID(agent)),
        'moduleName': module,
        'entryPoint': module,
        'factory': module + '.agent:build_agent',
        'requiresPython': '>=3.12,<3.13',
        'requirements': ['marie-agent[openai]==0.1.0'],
        'skills': [],
    }
    if (
        type(manifest.get('schemaVersion')) is not int
        or manifest.keys()
        - {'modelSettings', 'output', 'allowStepTools', 'reviewAllTools'}
        != expected.keys()
        | {'modelId', 'wheel', 'sourceFiles', 'sourceDigest', 'tools'}
        or any(manifest[k] != v for k, v in expected.items())
    ):
        raise ValueError('Unsupported agent package or wrong recipient')
    from .protocol import model_name

    model_name(manifest['modelId'])
    model_selection(manifest)
    assigned_tools(manifest)
    sources = manifest['sourceFiles']
    if (
        not isinstance(sources, dict)
        or set(sources) != set(SOURCE_FILES)
        or any(
            not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v)
            for v in sources.values()
        )
        or manifest['sourceDigest']
        != sha256(json.dumps(sources, sort_keys=True, separators=(',', ':')).encode())
    ):
        raise ValueError('Invalid package source digests')
    wheel = manifest['wheel']
    if (
        not isinstance(wheel, dict)
        or set(wheel) != {'filename', 'sha256', 'size'}
        or wheel['filename'] != f'{module}-0-py312-none-any.whl'
        or not isinstance(wheel['sha256'], str)
        or not re.fullmatch('[0-9a-f]{64}', wheel['sha256'])
        or type(wheel['size']) is not int
        or not 0 < wheel['size'] <= WHEEL_LIMIT
    ):
        raise ValueError('Invalid package wheel descriptor')
    return manifest


def package_root() -> Path:
    """Resolve the Studio organization store shared with the scheduler and workers."""
    return Path(
        os.getenv('MARIE_AGENT_PACKAGE_ROOT')
        or os.getenv('MARIE_DEFAULT_MOUNT')
        or '/mnt/data/marie-ai'
    )


def read_manifest(
    root: Path, org: str, agent: str, digest: str
) -> tuple[Path, bytes, dict]:
    """Read and validate the manifest pinned to the scheduled package identity."""
    if not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Invalid manifest digest')
    folder = (
        root
        / 'organizations'
        / str(UUID(org))
        / '.agent-packages'
        / str(UUID(agent))
        / digest
    )
    raw = _read_file(folder / 'manifest.json', MANIFEST_LIMIT)
    manifest = validate_manifest(raw, org, agent, digest)
    return folder, raw, manifest


def read_package(root: Path, org: str, agent: str, digest: str) -> tuple[bytes, bytes]:
    """Read a pinned artifact from an operator-mounted, read-only organization store."""
    folder, raw, manifest = read_manifest(root, org, agent, digest)
    descriptor = manifest['wheel']
    wheel = _read_file(folder / descriptor['filename'], descriptor['size'])
    if len(wheel) != descriptor['size'] or sha256(wheel) != descriptor['sha256']:
        raise ValueError('Package wheel digest mismatch')
    return raw, wheel


def _archive_file(archive: zipfile.ZipFile, name: str) -> bytes:
    # Pass a bounded read size to the decompressor even if a wheel misstates
    # the expanded size in its central directory.
    size = archive.getinfo(name).file_size
    with archive.open(name) as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError('Truncated package file')
    return data


def package_sources(raw: bytes, wheel: bytes, binding: dict) -> dict[str, bytes]:
    """Extract only approved module sources after verifying the manifest and wheel."""
    target = binding['target']
    manifest = validate_manifest(
        raw, binding['organization_id'], target['agent_id'], target['manifest_digest']
    )
    descriptor = manifest['wheel']
    if len(wheel) != descriptor['size'] or sha256(wheel) != descriptor['sha256']:
        raise ValueError('Package wheel digest mismatch')
    module = manifest['moduleName']
    dist = module + '-0.dist-info'
    allowed = {f'{module}/{p}' for p in PYTHON_FILES} | {
        f'{dist}/{p}' for p in ('METADATA', 'WHEEL', 'RECORD')
    }
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        entries = archive.infolist()
        if (
            len(entries) != len(allowed)
            or {e.filename for e in entries} != allowed
            or sum(e.file_size for e in entries) > EXPANDED_LIMIT
            or any(
                e.flag_bits & 1
                or e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or stat.S_IFMT(e.external_attr >> 16) not in (0, stat.S_IFREG)
                for e in entries
            )
        ):
            raise ValueError('Unexpected files or unsupported archive in agent wheel')
        metadata = BytesParser().parsebytes(_archive_file(archive, f'{dist}/METADATA'))
        wheel_info = BytesParser().parsebytes(_archive_file(archive, f'{dist}/WHEEL'))
        if (
            metadata.get_all('Requires-Dist') != manifest['requirements']
            or metadata.get_all('Requires-Python') != [manifest['requiresPython']]
            or metadata.get_all('Name') != [module.replace('_', '-')]
            or metadata.get_all('Version') != ['0']
            or wheel_info.get_all('Tag') != ['py312-none-any']
            or wheel_info.get_all('Root-Is-Purelib') != ['true']
            or wheel_info.get_all('Wheel-Version') != ['1.0']
        ):
            raise ValueError(
                'Package wheel metadata does not match the runtime contract'
            )
        files = {}
        for name in PYTHON_FILES:
            value = _archive_file(archive, f'{module}/{name}')
            if sha256(value) != manifest['sourceFiles'][name]:
                raise ValueError('Agent source bytes do not match manifest')
            files[f'{module}/{name}'] = value
    return files
