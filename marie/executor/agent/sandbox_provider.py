"""Provider boundary for a single scheduler-owned execution."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Protocol

from deploy.marie_sandbox.tool_contract import ToolChannel as ToolDispatch
from marie.executor.agent.sandbox_contracts import Binding, Claim


class Observation(str, Enum):
    ABSENT = 'absent'
    STARTING = 'starting'
    LIVE = 'live'
    DISPOSED = 'disposed'
    UNKNOWN = 'unknown'


@dataclass(frozen=True)
class Allocation:
    claim: Claim
    binding: Binding
    deadline: datetime
    provider_data: dict
    remember: Callable[[dict], Awaitable[None]]
    dag_id: str | None = None
    workspace_id: str | None = None
    submission_trace_context: dict[str, str] | None = None


class CleanupProvider(Protocol):
    """A recovery process cannot launch a workload."""

    async def dispose(self, allocation: Allocation) -> Observation: ...


class Provider(CleanupProvider, Protocol):
    """One launch and one invocation, with independently repeatable disposal."""

    async def available(self) -> bool: ...
    async def start(self, allocation: Allocation) -> None: ...
    async def invoke(
        self,
        allocation: Allocation,
        payload: bytes,
        *,
        tool_dispatch: ToolDispatch | None = None,
    ) -> bytes: ...
