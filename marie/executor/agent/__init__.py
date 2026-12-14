"""Agent executors."""

from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from marie.executor.agent.agent_executor import AgentExecutor
from marie.executor.agent.plugin_models import (
    AgentPluginModelProfile,
    AgentPluginRequest,
    AgentPluginResponse,
    AgentPluginRoute,
)

ApplicationRoute = Literal['agent_executor://agent/execute']
(AGENT_ENDPOINT,) = get_args(ApplicationRoute)

__all__ = [
    'AGENT_ENDPOINT',
    'ApplicationRoute',
    'AgentExecutor',
    'AgentPluginModelProfile',
    'AgentPluginRequest',
    'AgentPluginResponse',
    'AgentPluginRoute',
]


def __getattr__(name: str):
    if name == 'AgentExecutor':
        from marie.executor.agent.agent_executor import AgentExecutor

        return AgentExecutor
    raise AttributeError(name)
