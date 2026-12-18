"""Saved-agent tool dispatch must keep MCP connections on the host."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from deploy.marie_sandbox.tool_contract import InvalidToolArguments
from marie.executor.agent.repository_tools import (
    call_mcp_tool,
    tool_descriptors,
    validate_repository_tool_arguments,
)
from marie.mcp.client import MCPClient

REMOTE = {
    'serverId': str(uuid4()),
    'workspaceId': str(uuid4()),
    'name': 'lookup',
    'description': 'Find one record',
    'inputSchema': {
        'type': 'object',
        'properties': {'id': {'type': 'integer'}},
        'required': ['id'],
    },
}


def test_guest_receives_only_tool_metadata() -> None:
    tool = str(uuid4())
    grant = {
        'toolId': tool,
        'binding': 'lookup',
        'mcp': REMOTE,
        'requireApproval': True,
    }
    assert tool_descriptors([grant]) == [
        {
            'toolId': tool,
            'requireApproval': True,
            'name': 'lookup',
            'description': 'Find one record',
            'inputSchema': REMOTE['inputSchema'],
        }
    ]
    with pytest.raises(InvalidToolArguments):
        validate_repository_tool_arguments('lookup', {'id': 'wrong'}, REMOTE)


@pytest.mark.asyncio
async def test_worker_enforces_policy_and_filters_mcp_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = AsyncMock()
    monkeypatch.setattr(MCPClient, 'call_tool', call)
    connection = {'url': 'http://127.0.0.1:8000/mcp', 'headers': {'X-Test': 'local'}}
    with pytest.raises(ValueError, match='private or local'):
        await call_mcp_tool(REMOTE, connection, {'id': 1}, False)
    call.assert_not_awaited()

    call.return_value = SimpleNamespace(
        result={
            'content': [{'type': 'text', 'text': 'found'}],
            '_meta': {'internal': True},
        }
    )
    assert await call_mcp_tool(REMOTE, connection, {'id': 1}, True) == 'found'
    call.assert_awaited_once_with(
        server_id=REMOTE['serverId'],
        url=connection['url'],
        headers=connection['headers'],
        tool_name='lookup',
        arguments={'id': 1},
    )
    call.return_value = SimpleNamespace(result={'isError': True})
    assert 'error' in await call_mcp_tool(REMOTE, connection, {'id': 1}, True)
    call.side_effect = RuntimeError('private connection details')
    assert await call_mcp_tool(REMOTE, connection, {'id': 1}, True) == {
        'error': 'MCP server request failed.'
    }
