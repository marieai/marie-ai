"""Generic workspace capabilities for single-agent Firecracker sessions."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from deploy.marie_sandbox.tool_contract import (
    ARTIFACT_LIMIT,
    WorkspaceExchange,
    valid_artifact_name,
)

if TYPE_CHECKING:
    from marie.executor.agent.agent_turn import AgentTurn
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

DESCRIPTORS = {
    'execute_python': {
        'name': 'execute_python',
        'description': (
            'Run Python in the offline sandbox, in the same working directory as file_write. '
            'Limit runs to 30 seconds and print under 8 KiB. Files persist for this turn. Optional input_id copies a file '
            'published earlier in this session under its original name. Use publish_artifact to '
            'return a file. Installed skills, when available, are under /opt/skills/<name>.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'code': {'type': 'string', 'minLength': 1},
                'input_id': {'type': 'string', 'pattern': '^[a-f0-9-]{36}$'},
            },
            'required': ['code'],
            'additionalProperties': False,
        },
    },
    'publish_artifact': {
        'name': 'publish_artifact',
        'description': (
            'Attach a generated file to the current conversation. Use its filename in the '
            'workspace root, without a directory. Maximum 4 MiB per file, four files per turn.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'name': {
                    'type': 'string',
                    'pattern': '^[A-Za-z0-9][A-Za-z0-9._-]{0,126}$',
                }
            },
            'required': ['name'],
            'additionalProperties': False,
        },
    },
}


async def call_workspace(
    pool: AsyncPostgresConnectionPool,
    turn: AgentTurn,
    exchange: WorkspaceExchange,
    binding: str,
    call_id: str,
    arguments: dict,
) -> dict:
    """Release only a previous output of this thread, or stage one guest file."""
    source = None
    if binding == 'execute_python' and 'input_id' in arguments:
        try:
            identity = UUID(arguments['input_id'])
        except ValueError:
            return {'error': 'Invalid input_id.'}
        row = await pool.fetchrow(
            """SELECT a.name, a.content, a.digest FROM marie_runtime.agent_artifact a
               JOIN marie_runtime.agent_message m ON m.id=a.reply_id
               JOIN marie_runtime.agent_thread t ON t.id=m.thread_id
               WHERE a.id=%s AND m.role='assistant' AND t.id=%s AND t.user_id=%s
                 AND t.organization_id=%s AND NOT t.is_archived AND t.pending_turn_id=%s
                 AND t.pending_job_id=%s
                 AND EXISTS (SELECT FROM marie_runtime.organization_membership om
                     WHERE om.user_id=t.user_id AND om.organization_id=t.organization_id
                       AND om.status='active')""",
            identity,
            turn.thread,
            turn.user,
            turn.claim.claim_input.organization_id,
            turn.message,
            turn.claim.claim_input.job_id,
        )
        if not row or sha256(row['content']).hexdigest() != row['digest']:
            return {'error': 'File unavailable in this session.'}
        source = (row['name'], bytes(row['content']))
    if binding == 'publish_artifact':
        if len(turn.artifacts) >= 4 or not valid_artifact_name(arguments['name']):
            return {'error': 'Use a plain filename and at most four outputs per turn.'}
        if any(
            meta['name'] == arguments['name'] for meta, _ in turn.artifacts.values()
        ):
            return {
                'error': 'Already attached. Use a distinct filename for another output.'
            }
    raw = await exchange(binding, source)
    if raw[:1] == b'E':
        return {'error': raw[1:8193].decode('utf-8', 'replace').replace('\0', '')}
    if binding == 'execute_python' and raw[:1] == b'P':
        return {'stdout': raw[1:8193].decode('utf-8', 'replace').replace('\0', '')}
    if (
        binding != 'publish_artifact'
        or raw[:1] != b'F'
        or not 1 < len(raw) <= ARTIFACT_LIMIT + 1
    ):
        raise ValueError('Invalid workspace response')
    content = raw[1:]
    artifact = {
        'id': str(uuid4()),
        'name': arguments['name'],
        'size': len(content),
        'digest': sha256(content).hexdigest(),
    }
    turn.artifacts[call_id] = (artifact, content)
    return {
        **artifact,
        'status': 'Attached for this reply. If the requested files are complete, stop calling tools and report the latest result. Do not repeat older requests.',
    }
