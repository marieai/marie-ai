"""Expose the installed package tools that the scheduler pinned for one attempt."""

from __future__ import annotations

import asyncio
import json
from functools import cache
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry

from deploy.marie_sandbox.protocol import MAX_TEXT_BYTES
from deploy.marie_sandbox.tool_contract import (
    BOX_TOOLS,
    SESSION_TOOLS,
    WEB_TOOLS,
    InvalidToolArguments,
    validate_descriptors,
)


@cache
def _planner_tools() -> dict:
    from marie.query_planner.agent_tools import get_node_defaults, get_node_types

    return {tool.tool_name: tool for tool in (get_node_defaults, get_node_types)}


@cache
def _system_tools() -> dict:
    from marie.agent.tools.filesystem.file_edit import FileEditTool
    from marie.agent.tools.filesystem.file_read import FileReadTool
    from marie.agent.tools.filesystem.file_write import FileWriteTool
    from marie.agent.tools.filesystem.shell import WorkspaceShellTool

    tools = (FileReadTool(), FileWriteTool(), FileEditTool(), WorkspaceShellTool())
    return {tool.name: tool for tool in tools}


def _spec(binding: str) -> tuple[Any, dict]:
    from marie.executor.agent.repository_board import DESCRIPTORS as BOARD_TOOLS

    if binding in BOARD_TOOLS:
        return None, BOARD_TOOLS[binding]
    if binding in SESSION_TOOLS:
        from marie.executor.agent.repository_files import DESCRIPTORS

        return None, DESCRIPTORS[binding]
    if binding in WEB_TOOLS:
        from marie.executor.agent.repository_web import DESCRIPTORS

        return None, DESCRIPTORS[binding]
    installed = (_system_tools() if binding in BOX_TOOLS else _planner_tools()).get(
        binding
    )
    if installed is None:
        raise ValueError('No installed handler for the granted tool')
    spec = installed.tool_spec
    return installed, {
        'name': spec['name'],
        'description': spec['description'],
        'inputSchema': {**spec['inputSchema']['json'], 'additionalProperties': False},
    }


def _descriptor(grant: dict) -> dict:
    if 'mcp' in grant:
        remote = grant['mcp']
        return {key: remote[key] for key in ('name', 'description', 'inputSchema')}
    return _spec(grant['binding'])[1]


def tool_descriptors(grants: list[dict]) -> list[dict]:
    descriptors = [
        {
            'toolId': grant['toolId'],
            **_descriptor(grant),
            **({'requireApproval': True} if grant.get('requireApproval') else {}),
        }
        for grant in grants
    ]
    validate_descriptors(descriptors)
    return descriptors


def call_repository_tool(binding: str, arguments: dict) -> dict:
    """Invoke a planner operation. Only the Box process may execute system tools."""
    if binding in BOX_TOOLS or binding in SESSION_TOOLS:
        raise PermissionError('System tools require the Box workspace')
    if binding in WEB_TOOLS:
        raise PermissionError('Web tools require managed dispatch')
    validate_repository_tool_arguments(binding, arguments)
    return json.loads(_planner_tools()[binding](**arguments))


def validate_repository_tool_arguments(
    binding: str, arguments: dict, remote: dict | None = None
) -> None:
    """Validate arguments before recording an actual call."""
    schema = (remote or _spec(binding)[1])['inputSchema']
    # Untrusted MCP schemas must never trigger network retrieval of external refs.
    if not Draft202012Validator(schema, registry=Registry()).is_valid(arguments):
        raise InvalidToolArguments(
            f'Invalid arguments for {binding}. Check the tool input schema and retry.'
        )


async def call_mcp_tool(
    remote: dict, connection: dict, arguments: dict, allow_private: bool
) -> str | dict:
    """Keep credentials and network access on the host side of the tool channel."""
    from marie.mcp.client import MCPClient
    from marie.mcp.service import validate_mcp_url

    await asyncio.to_thread(validate_mcp_url, connection['url'], allow_private)
    try:
        reply = await MCPClient().call_tool(
            server_id=remote['serverId'],
            url=connection['url'],
            headers=connection['headers'] or None,
            tool_name=remote['name'],
            arguments=arguments,
        )
    except Exception:
        # Transport errors can include URLs or sensitive headers.
        return {'error': 'MCP server request failed.'}
    result = reply.result
    if result.get('isError'):
        return {'error': 'MCP tool reported an error.'}
    text = '\n'.join(
        part['text'] for part in result.get('content', []) if part.get('type') == 'text'
    )
    if not text and result.get('structuredContent') is not None:
        text = json.dumps(result['structuredContent'], ensure_ascii=False)
    if (
        not text
        or len(json.dumps({'result': text}, ensure_ascii=False).encode())
        > MAX_TEXT_BYTES
    ):
        return {'error': 'MCP result is empty, unsupported or too large.'}
    return text
