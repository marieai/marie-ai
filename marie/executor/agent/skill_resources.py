"""Read a deliberately selected resource directory for one authorized Python turn."""

from __future__ import annotations

import asyncio
import re
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

from deploy.marie_sandbox.tool_contract import (
    ARTIFACT_LIMIT,
    RESOURCE_COUNT,
    RESOURCE_LIMIT,
    valid_resource_path,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from marie.executor.agent.agent_turn import AgentTurn
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

# A packaged skill can never supply a bucket, a tenant ID or a mount location.
_FOLDER_BY_SKILL = {'brand-guidelines': 'branding'}
_DOCUMENTS = frozenset(
    'md txt pdf docx pptx xlsx png jpg jpeg svg webp thmx potx dotx xltx ttf otf'.split()
)


def resource_loader(
    pool: AsyncPostgresConnectionPool,
    turn: AgentTurn | None,
    skill: str | None,
    task: str,
) -> Callable[[], Awaitable[dict[str, bytes]]] | None:
    """Grant resources only for an explicit invocation of a pinned skill."""
    folder = _FOLDER_BY_SKILL.get(skill or '')
    if not folder or not turn or skill not in turn.skills:
        return None
    words = task.lstrip().split(maxsplit=1)
    if not words or words[0] != f'/{skill}':
        return None
    # Optional first argument, e.g. branding/harbor/rfp-106/ or "branding/Acme Corp/".
    tail = words[1] if len(words) == 2 else ''
    match = re.match(r'(?:"([^"]+)"|(\S+))(?:\s|$)', tail)
    target = (match[1] or match[2]) if match else ''
    subfolder = ''
    if target.startswith(
        (
            '/' + folder + '/',
            '"' + folder + '/',
            "'" + folder + '/',
            folder + '//',
            folder + '\\',
        )
    ):
        raise ValueError('Invalid skill resource folder')
    if target.startswith(folder + '/'):
        subfolder = target[len(folder) + 1 :].removesuffix('/')
        if subfolder and not valid_resource_path(subfolder):
            raise ValueError('Invalid skill resource folder')
    return partial(_load, pool, turn, folder, subfolder)


async def _load(
    pool: AsyncPostgresConnectionPool, turn: AgentTurn, folder: str, subfolder: str
) -> dict[str, bytes]:
    claim = turn.claim.claim_input
    allowed = await pool.fetchval(
        """SELECT true FROM marie_runtime.agent_thread t
           JOIN marie_runtime.organization_membership m
             ON m.user_id=t.user_id AND m.organization_id=t.organization_id AND m.status='active'
           WHERE t.id=%s AND t.user_id=%s AND t.organization_id=%s AND NOT t.is_archived
             AND t.pending_turn_id=%s AND t.pending_job_id=%s""",
        turn.thread,
        turn.user,
        claim.organization_id,
        turn.message,
        claim.job_id,
    )
    if not allowed:
        raise PermissionError('Skill resources unavailable for this turn')
    prefix = f'{folder}/{UUID(str(claim.organization_id))}/'
    if subfolder:
        prefix += subfolder + '/'
    return await asyncio.to_thread(_read_folder, prefix, bool(subfolder))


def _read_folder(prefix: str, recursive: bool) -> dict[str, bytes]:
    from marie.storage import S3StorageHandler, StorageManager

    handler = StorageManager.registered_handler('s3://')
    if isinstance(handler, S3StorageHandler):
        bucket = (
            handler.config.get('S3_BUCKET') or handler.config['S3_STORAGE_BUCKET_NAME']
        )
        return _collect(handler.s3.meta.client, bucket, prefix, recursive)
    from marie.storage.runtime import system_storage_target

    storage = system_storage_target()
    with storage.create_client() as client:
        return _collect(client, storage.bucket, prefix, recursive)


def _collect(
    client: Any, bucket: str, prefix: str, recursive: bool
) -> dict[str, bytes]:
    from botocore.exceptions import ClientError

    # The root contains shared files only. Never walk sibling customer directories.
    result = {}
    remaining = RESOURCE_LIMIT
    pages = client.get_paginator('list_objects_v2').paginate(
        Bucket=bucket, Prefix=prefix, **({} if recursive else {'Delimiter': '/'})
    )
    for page in pages:
        for entry in page.get('Contents', []):
            key = entry['Key']
            if not key.startswith(prefix):
                raise PermissionError('Unexpected storage prefix')
            name = key[len(prefix) :]
            if not valid_resource_path(name) or (not recursive and '/' in name):
                continue
            if name.rsplit('.', 1)[-1].lower() not in _DOCUMENTS or not entry['Size']:
                continue
            size = entry['Size']
            if len(result) >= RESOURCE_COUNT or size > min(ARTIFACT_LIMIT, remaining):
                raise ValueError(
                    'Select a smaller skill folder or reduce the size of its files.'
                )
            try:
                item = client.get_object(Bucket=bucket, Key=key, IfMatch=entry['ETag'])
            except ClientError as error:
                if error.response.get('Error', {}).get('Code') in (
                    'PreconditionFailed',
                    'NoSuchKey',
                ):
                    raise ValueError('Skill reference changed while loading') from error
                raise
            body = item['Body']
            try:
                data = body.read(size + 1)
            finally:
                body.close()
            if len(data) != size:
                raise ValueError('Skill reference changed while loading')
            remaining -= size
            result[name] = data
    return result
