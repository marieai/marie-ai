---
sidebar_position: 5
---

# Tool Discovery

## Inspect an agent's tools

Strands registers the native tools supplied to each agent. Inspect their names, descriptions, and input schemas to see what the model can call. From the source checkout, the simple example exposes both decorated functions and a Marie counter.

```python
from examples.agents.agent_simple import create_agent

agent = create_agent()
for spec in agent.tool_registry.get_all_tool_specs():
    print(spec["name"], spec["description"])
```

## Select tools for a workflow

Give a document reader the tools it needs when you construct the agent. Each agent owns its tool registry, so a second agent can have a different set of tools.

```python
import os
from pathlib import Path

from strands import Agent

from marie.agent.runtime import openai_model
from marie.agent.tools.filesystem import FileReadTool

reader = Agent(
    model=openai_model(os.environ["OPENAI_MODEL"]),
    tools=[FileReadTool(root_dir=Path.cwd())],
    callback_handler=None,
)
print([spec["name"] for spec in reader.tool_registry.get_all_tool_specs()])
```

For a multi-agent workflow, give each specialist a fixed set of domain tools and expose each specialist to a routing agent. The router then selects among specialist names and descriptions. [Multi-agent router](./examples.md#multi-agent-router)
