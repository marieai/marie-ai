"""Validate a claim-bound, single-agent wheel before exposing Python files to Box."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import unicodedata
import zipfile
from email.parser import BytesParser
from pathlib import Path
from uuid import UUID

from marie.organization_paths import default_mount, organization_root

from .model_contract import model_selection
from .tool_contract import assigned_tools, step_ids

WORKLOAD = 'repository-agent'
MANIFEST_LIMIT = 64 * 1024
WHEEL_LIMIT = 4 * 1024 * 1024
EXPANDED_LIMIT = 4 * 1024 * 1024
SOURCE_FILES = {'__init__.py', 'agent.py', 'pyproject.toml'}
HELPER_PATH = re.compile(r'(?:tools|models|prompts)/[a-z_][a-z0-9_]{0,63}\.py')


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


def _validate_members(members: object) -> None:
    if not isinstance(members, list) or not 1 <= len(members) <= 32:
        raise ValueError('Invalid agent member roster')
    ids = set()
    names = set()
    for member in members:
        if not isinstance(member, dict) or member.keys() - {'description'} != {
            'id',
            'agentId',
            'name',
            'toolIds',
        }:
            raise ValueError('Invalid member fields')
        for key in ('id', 'agentId'):
            if (
                not isinstance(member[key], str)
                or str(UUID(member[key])) != member[key]
            ):
                raise ValueError('Expected canonical member IDs')
        if 'description' in member:
            description = member['description']
            if (
                not isinstance(description, str)
                or not description.strip()
                or len(description) > 1024
                or '\0' in description
            ):
                raise ValueError('Invalid specialist description')
        name = member['name']
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 100
            or name.strip() != name
            or '/' in name
            or any(unicodedata.category(c).startswith('C') for c in name)
            or name.lower() in names
            or member['id'] in ids
        ):
            raise ValueError('Invalid or duplicate member name or ID')
        step_ids(member['toolIds'])
        ids.add(member['id'])
        names.add(name.lower())


def validate_manifest(raw: bytes, org: str, agent: str, digest: str) -> dict:
    """Accept only the recipient and runtime contract covered by the admitted digest."""
    if not 0 < len(raw) <= MANIFEST_LIMIT or sha256(raw) != digest:
        raise ValueError('Package manifest digest mismatch')
    if not UUID(org).int:
        raise ValueError('An organization ID is required')
    identity = json.dumps([str(UUID(org)), str(UUID(agent))], separators=(',', ':'))
    module = 'studio_agent_' + sha256(identity.encode())
    try:
        manifest = json.loads(raw, object_pairs_hook=_object)
    except RecursionError as error:
        raise ValueError('Excessive package manifest nesting') from error
    if not isinstance(manifest, dict):
        raise ValueError('Invalid package manifest')
    version = manifest.get('schemaVersion')
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported agent package or wrong recipient')
    factories = [module + '.agent:build_agent']
    if version == 2 and 'composition' not in manifest:
        factories.append(module + '.agent:definition')
    expected = {
        'schemaVersion': version,
        'organizationId': str(UUID(org)),
        'agentId': str(UUID(agent)),
        'moduleName': module,
        'entryPoint': module,
        'factory': manifest.get('factory'),
        'requiresPython': '>=3.12,<3.13',
        'requirements': ['marie-agent[openai]==0.1.0'],
    }
    if (
        manifest.get('factory') not in factories
        or manifest.keys()
        - {
            'modelSettings',
            'output',
            'allowStepTools',
            'reviewAllTools',
            'reportsUsage',
            'skillDescriptions',
            'members',
            'composition',
        }
        != expected.keys()
        | {'modelId', 'wheel', 'sourceFiles', 'sourceDigest', 'tools', 'skills'}
        or type(manifest.get('reportsUsage', False)) is not bool
        or any(manifest[k] != v for k, v in expected.items())
    ):
        raise ValueError('Unsupported agent package or wrong recipient')
    from .protocol import model_name

    model_name(manifest['modelId'])
    model_selection(manifest)
    assigned_tools(manifest)
    # Skills are instruction-only data inside the verified module. Never load
    # paths, URLs, scripts or additional tool grants from the manifest.
    skills = manifest['skills']
    if (
        not isinstance(skills, list)
        or len(skills) > 8
        or any(
            not isinstance(name, str)
            or len(name) > 64
            or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name)
            for name in skills
        )
        or len(set(skills)) != len(skills)
        or (skills and 'composition' in manifest)
    ):
        raise ValueError('Invalid packaged skill names')
    if 'composition' in manifest and (
        not isinstance(manifest['composition'], dict) or not manifest.get('members')
    ):
        raise ValueError('Invalid composition manifest')
    if 'members' in manifest:
        _validate_members(manifest['members'])
    if 'skillDescriptions' in manifest:
        descriptions = manifest['skillDescriptions']
        if (
            not skills
            or not isinstance(descriptions, dict)
            or set(descriptions) != set(skills)
            or any(
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 1024
                or '\0' in value
                for value in descriptions.values()
            )
        ):
            raise ValueError('Invalid packaged skill descriptions')
    required = SOURCE_FILES | {'__main__.py'} if version == 1 else SOURCE_FILES
    # Older wheels keep skills inline. Only declared v2 skills may carry a Markdown file.
    skill_files = (
        {f'skills/{name}/SKILL.md' for name in skills} if version == 2 else set()
    )
    sources = manifest['sourceFiles']
    if (
        not isinstance(sources, dict)
        or not required.issubset(sources)
        or len(sources) > len(required) + 32
        or any(
            not HELPER_PATH.fullmatch(name)
            for name in sources.keys() - required - skill_files
        )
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
    override = os.getenv('MARIE_AGENT_PACKAGE_ROOT', '').strip()
    return Path(override) if override else default_mount()


def read_manifest(
    root: Path, org: str, agent: str, digest: str
) -> tuple[Path, bytes, dict]:
    """Read and validate the manifest pinned to the scheduled package identity."""
    if not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Invalid manifest digest')
    mount = root.resolve()
    folder = (
        organization_root(org, mount) / '.agent-packages' / str(UUID(agent)) / digest
    )
    if folder.resolve() != folder:
        raise ValueError('Agent package directories cannot contain symlinks')
    raw = _read_file(folder / 'manifest.json', MANIFEST_LIMIT)
    manifest = validate_manifest(raw, org, agent, digest)
    return folder, raw, manifest


def read_package(root: Path, org: str, agent: str, digest: str) -> tuple[bytes, bytes]:
    """Read a pinned artifact from an operator-mounted, read-only organization store."""
    folder, raw, manifest = read_manifest(root, org, agent, digest)
    descriptor = manifest['wheel']
    dist = folder / 'dist'
    try:
        mode = dist.lstat().st_mode
    except FileNotFoundError:
        # Older immutable packages store the wheel alongside the manifest.
        dist = folder
    else:
        if not stat.S_ISDIR(mode):
            raise ValueError('Expected a regular agent package directory')
    wheel = _read_file(dist / descriptor['filename'], descriptor['size'])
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


def package_sources(
    raw: bytes, wheel: bytes, binding: dict, *, delegation: bool = False
) -> dict[str, bytes]:
    """Extract only approved module sources after verifying the manifest and wheel."""
    target = binding['target']
    manifest = validate_manifest(
        raw, binding['organization_id'], target['agent_id'], target['manifest_digest']
    )
    if manifest.get('members') and not delegation:
        raise ValueError('Single-agent launcher cannot run a member composition')
    descriptor = manifest['wheel']
    if len(wheel) != descriptor['size'] or sha256(wheel) != descriptor['sha256']:
        raise ValueError('Package wheel digest mismatch')
    module = manifest['moduleName']
    dist = module + '-0.dist-info'
    module_files = [
        name for name in manifest['sourceFiles'] if name.endswith(('.py', '/SKILL.md'))
    ]
    allowed = {f'{module}/{p}' for p in module_files} | {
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
        for name in module_files:
            value = _archive_file(archive, f'{module}/{name}')
            if sha256(value) != manifest['sourceFiles'][name]:
                raise ValueError('Agent source bytes do not match manifest')
            files[f'{module}/{name}'] = value
    if manifest['schemaVersion'] == 2:
        files['manifest.json'] = raw
    return files
