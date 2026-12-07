---
sidebar_position: 8
---

# API Reference

## Strands agent API

| Import or method | Purpose |
|------------------|---------|
| `from strands import Agent` | Construct an agent with `model`, `tools`, `system_prompt`, and optional conversation `messages`. |
| `from strands import tool` | Define a callable tool from a typed Python function. |
| `from strands.types.content import Message, ContentBlock` | Type message history and multimodal input. |
| `agent(prompt)` | Run the agent synchronously and return an `AgentResult`. |
| `await agent.invoke_async(prompt)` | Run the agent inside an async application. |
| `agent.stream_async(prompt)` | Consume SDK events with `async for`. |
| `agent.messages` | Access the conversation, including tool requests and results. |
| `agent.tool_registry.get_all_tool_specs()` | Inspect the tools available on this instance. |

`AgentResult` is defined in `strands.agent.agent_result`. Its `message` holds the final native message and `structured_output` holds the validated object for an invocation with `structured_output_model`. For examples of the content shapes, see [core concepts](./core-concepts.md).

## OpenAI-compatible models

```python
import os

from marie.agent.runtime import openai_model

model = openai_model(os.environ["OPENAI_MODEL"], params={"temperature": 0})
```

`openai_model(model_id, *, api_key=None, base_url=None, timeout=None, max_retries=0, params=None, stream=True)` constructs the SDK's `OpenAIModel`. The explicit URL takes precedence over `OPENAI_BASE_URL`, then `OPENAI_API_URL`. The OpenAI client reads `OPENAI_API_KEY` when `api_key` is omitted. `params` contains model request parameters. `timeout` and `max_retries` configure the client.

## Marie tool integration

| Import | Purpose |
|--------|---------|
| `marie.agent.tools.base.AgentTool` | Implement a domain tool with metadata and a callable operation. |
| `marie.agent.tools.base.ToolMetadata` | Declare the tool name, description, and input schema. |
| `marie.agent.tools.base.ToolOutput` | Provide tool output text and error status. |

Register a Marie tool by passing its instance to `Agent(tools=[...])`. [Tool development](./tool-development.md)
