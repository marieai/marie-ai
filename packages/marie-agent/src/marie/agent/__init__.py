"""Strands Agents and Marie domain tools in the marie namespace."""

from marie.agent.runtime import openai_model
from marie.agent.tools import (
    AgentTool,
    ToolMetadata,
    ToolOutput,
)
from marie.agent_composition import build_composition, swarm_options
from strands import Agent, tool
from strands.types.content import Message

__all__ = [
    "Agent",
    "AgentTool",
    "Message",
    "ToolMetadata",
    "ToolOutput",
    "build_composition",
    "swarm_options",
    "openai_model",
    "tool",
]

__version__ = "0.1.0"
