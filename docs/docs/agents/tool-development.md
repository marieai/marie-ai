---
sidebar_position: 4
---

# Tool Development

## Function tools

Use `@tool` from Strands for a Python function that the model can call. Its name, docstring, and annotated parameters become the tool interface. Supply the decorated function to `Agent(tools=[...])`.

```python
from strands import tool


@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b
```

Use the function directly for a unit check, or inspect the native tool spec.

```python
from examples.agents.agent_simple import add

print(add.tool_spec["inputSchema"])
print(add(5, 3))
```

The example returns a JSON string containing the operands and their sum. The imported example is available from a Marie-AI source checkout.

## Marie domain tools

A Marie `AgentTool` instance can provide configuration, validation, and state. Register it directly on a Strands agent. Its SDK tool interface publishes its schema, validates arguments and traces execution, and reports a tool error with `status="error"`.

```python
import os
from pathlib import Path

from strands import Agent

from marie.agent.runtime import openai_model
from marie.agent.tools.filesystem import FileReadTool

read_file = FileReadTool(root_dir=Path.cwd())
agent = Agent(
    model=openai_model(os.environ["OPENAI_MODEL"]),
    tools=[read_file],
    callback_handler=None,
)
print(agent("Read README.md and summarize its first section."))
```

Reuse a stateful tool instance across turns to retain its state in that conversation. The simple example registers a separate counter instance each time its agent is constructed. [Simple agent](./examples.md#simple-agent)

## Tool-call guardrails

Register a `ToolGuardrails` hook on the agent to check the tool name before each model or direct SDK tool call. For example, a read-only agent can use Marie's `tool_scope` policy to permit reads. A blocked call returns a Strands tool result with error status.

```python
import os
from pathlib import Path

from strands import Agent

from marie.agent.guardrails import GuardrailChain, ToolGuardrails
from marie.agent.guardrails.builtin.tool_scope import ToolScopeConfig, ToolScopeGuardrail
from marie.agent.runtime import openai_model
from marie.agent.tools.filesystem import FileReadTool

policy = ToolScopeGuardrail(ToolScopeConfig(allowed=["file_read"]))
reader = Agent(
    model=openai_model(os.environ["OPENAI_MODEL"]),
    tools=[FileReadTool(root_dir=Path.cwd())],
    hooks=[ToolGuardrails(GuardrailChain([policy]))],
    callback_handler=None,
)
print(reader.tool.file_read(path="README.md")["status"])
```
