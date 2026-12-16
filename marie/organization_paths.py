"""ZERO/ZERO holds platform defaults. A real organization owns its ORG/ZERO files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import UUID

# Keep the path helper importable by the read-only sandbox without application startup.
DEFAULT_TENANT_UUID = str(UUID(int=0))


def organization_relative_path(organization_id: str | UUID) -> Path:
    """Use ZERO for organization scope regardless of the active Git workspace."""
    org = str(UUID(str(organization_id)))
    if org == DEFAULT_TENANT_UUID:
        raise ValueError('An organization ID is required')
    return Path(org) / DEFAULT_TENANT_UUID


SHARED_RELATIVE_PATH = Path(DEFAULT_TENANT_UUID) / DEFAULT_TENANT_UUID


def default_mount() -> Path:
    return Path(os.getenv('MARIE_DEFAULT_MOUNT', '').strip() or '/mnt/data/marie-ai')


def organization_root(organization_id: str | UUID, mount: Path | None = None) -> Path:
    mount = mount or default_mount()
    return mount / 'organizations' / organization_relative_path(organization_id)


def extract_root(parameters: dict[str, Any], standalone: str) -> str:
    """Use execution identity, never a node's layout, workspace or custom path."""
    org = parameters.get('organization_id')
    if org is None:
        if parameters.get('run_attempt_id') or parameters.get('run_owner'):
            raise ValueError('Scheduled extraction requires an organization')
        return standalone
    return str(organization_root(org) / 'config' / 'extract')


def layout_directory(layout: str) -> str:
    """Keep each layout within the selected extraction repository."""
    if not layout or any(c in str(layout) for c in ('/', '\\', '\x00')):
        raise ValueError('Expected a single layout identifier')
    return f'TID-{layout}'


def skill_roots(organization_id: str | UUID) -> tuple[Path, Path]:
    """Load shared skills first so organization definitions can override them."""
    mount = default_mount().resolve()
    roots = (
        mount / 'organizations' / SHARED_RELATIVE_PATH / 'config' / 'skills',
        organization_root(organization_id, mount) / 'config' / 'skills',
    )
    for root in roots:
        if root.resolve() != root:
            raise ValueError('Skill directories cannot contain symlinks')
    return roots
