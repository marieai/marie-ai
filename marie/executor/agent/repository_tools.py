"""Expose the installed package tools that the scheduler pinned for one attempt."""

from __future__ import annotations

import json
from functools import cache
from typing import Any

from jsonschema import Draft202012Validator

from deploy.marie_sandbox.tool_contract import (
    BOX_TOOLS,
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


def tool_descriptors(grants: list[dict]) -> list[dict]:
    descriptors = [
        {
            'toolId': grant['toolId'],
            **_spec(grant['binding'])[1],
            **({'requireApproval': True} if grant.get('requireApproval') else {}),
        }
        for grant in grants
    ]
    validate_descriptors(descriptors)
    return descriptors


def call_repository_tool(binding: str, arguments: dict) -> dict:
    """Invoke a planner operation. Only the Box process may execute system tools."""
    if binding in BOX_TOOLS:
        raise PermissionError('System tools require the Box workspace')
    validate_repository_tool_arguments(binding, arguments)
    return json.loads(_planner_tools()[binding](**arguments))


def validate_repository_tool_arguments(binding: str, arguments: dict) -> None:
    """Validate arguments before recording an actual call."""
    _, spec = _spec(binding)
    if not Draft202012Validator(spec['inputSchema']).is_valid(arguments):
        raise InvalidToolArguments(
            f'Invalid arguments for {binding}. Check the tool input schema and retry.'
        )
