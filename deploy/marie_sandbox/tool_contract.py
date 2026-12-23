"""Tool grants and guest descriptors carried by a single-agent package."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID

MAX_TOOLS = 32
MAX_TOOL_CALLS = 64
# One authorization and one guest receipt per call, plus usage and a checkpoint.
MAX_TOOL_FRAMES = 2 * MAX_TOOL_CALLS + 2
WEB_TOOLS = frozenset({'web_search', 'web_fetch'})
BOX_TOOLS = frozenset({'file_read', 'file_write', 'file_edit', 'shell'})


class InvalidToolArguments(ValueError):
    """A granted tool can report a correctable argument error to the model."""


def tool_id(value: object) -> str:
    try:
        if isinstance(value, str) and str(UUID(value)) == value:
            return value
    except ValueError:
        pass
    raise ValueError('Expected a canonical library tool ID')


def _tool_list(value: object) -> list:
    if not isinstance(value, list) or len(value) > MAX_TOOLS:
        raise ValueError('Expected at most 32 tools')
    return value


def step_ids(value: object) -> list[str]:
    ids = [tool_id(entry) for entry in _tool_list(value)]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate step tool ID')
    return ids


def assigned_tools(manifest: dict) -> dict[str, bool]:
    if type(manifest.get('reviewAllTools', False)) is not bool:
        raise ValueError('Invalid tool review policy')
    if type(manifest.get('allowStepTools', False)) is not bool:
        raise ValueError('Invalid step tool permission')
    assignments = {}
    for entry in _tool_list(manifest['tools']):
        if (
            not isinstance(entry, dict)
            or entry.keys() - {'requireApproval'} != {'toolId', 'enabled'}
            or type(entry.get('requireApproval', False)) is not bool
            or type(entry['enabled']) is not bool
        ):
            raise ValueError('Invalid agent tool assignment')
        identity = tool_id(entry['toolId'])
        if identity in assignments:
            raise ValueError('Duplicate agent tool assignment')
        assignments[identity] = entry['enabled']
    return assignments


def effective_tool_ids(manifest: dict, additions: object) -> dict[str, bool]:
    """Map the effective IDs to their origin (True for a step addition)."""
    assignments = assigned_tools(manifest)
    requested = step_ids(additions)
    if requested and not manifest.get('allowStepTools', False):
        raise ValueError('This agent does not allow step tools')
    if assignments.keys() & set(requested):
        raise ValueError('An assigned tool cannot also be a step tool')
    effective = {ident: False for ident, enabled in assignments.items() if enabled}
    effective.update(dict.fromkeys(requested, True))
    if len(effective) > MAX_TOOLS:
        raise ValueError('At most 32 tools can be granted to a step')
    return effective


def validate_descriptors(value: object) -> None:
    ids = set()
    names = set()
    for entry in _tool_list(value):
        if (
            not isinstance(entry, dict)
            or entry.keys() - {'requireApproval'}
            != {'toolId', 'name', 'description', 'inputSchema'}
            or type(entry.get('requireApproval', False)) is not bool
            or not isinstance(entry['name'], str)
            or not re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,63}', entry['name'])
            or not isinstance(entry['description'], str)
            or not 0 < len(entry['description']) <= 4096
            or not isinstance(entry['inputSchema'], dict)
            or entry['inputSchema'].get('type') != 'object'
        ):
            raise ValueError('Invalid tool descriptor')
        identity = tool_id(entry['toolId'])
        if identity in ids or entry['name'] in names:
            raise ValueError('Duplicate tool descriptor')
        ids.add(identity)
        names.add(entry['name'])


@dataclass(frozen=True)
class ToolChannel:
    dispatch: Callable[[str, str, dict], Awaitable[object]]
    observe: Callable[[dict], None]
    advance: (
        Callable[[dict], Awaitable[tuple[bytes, tuple[bytes, bytes]] | None]] | None
    ) = None
    initial_package: tuple[bytes, bytes] | None = None
    complete: Callable[[], bytes] | None = None
    sibling: Callable[[], tuple[bytes, tuple[bytes, bytes]] | None] | None = None
    remaining: Callable[[], float] | None = None


def valid_tool_frame(event: dict) -> bool:
    if event.keys() == {'receipt', 'status'}:
        return isinstance(event['receipt'], str) and event['status'] in (
            'success',
            'error',
        )
    if event.keys() in ({'usage'}, {'usage', 'checkpoint'}):
        usage = event['usage']
        return (
            isinstance(usage, dict)
            and not usage.keys() - {'inputTokens', 'outputTokens', 'totalTokens'}
            and all(type(v) is int and 0 <= v < 2**63 for v in usage.values())
            and isinstance(event.get('checkpoint', {}), dict)
        )
    return (
        event.keys() == {'callId', 'toolId', 'arguments'}
        and isinstance(event['callId'], str)
        and 0 < len(event['callId']) <= 256
        and event['callId'].isprintable()
        and isinstance(event['toolId'], str)
        and isinstance(event['arguments'], dict)
    )
