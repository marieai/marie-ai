"""Agent executors."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marie.executor.agent.agent_executor import AgentExecutor
from marie.executor.agent.plugin_models import (
    AgentPluginModelProfile,
    AgentPluginRequest,
    AgentPluginResponse,
    AgentPluginRoute,
)

__all__ = [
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
