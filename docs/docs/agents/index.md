---
sidebar_position: 1
---

# Agents

Marie applications run agents with the Strands Agents SDK. The SDK owns conversation history, model turns, tool execution, streaming, and structured output. The `marie-agent` package supplies document and filesystem tools plus configuration for OpenAI-compatible models.

## Run an example

Install `marie-agent[openai]` in a Python 3.12 environment and export `OPENAI_API_KEY`. From a Marie-AI source checkout, run the arithmetic example with a model that supports function calling.

```bash
python examples/agents/agent_simple.py --model gpt-4o-mini --task "Add 5 and 3"
```

The model requests `add`, Strands executes the Python function, and the next model turn receives its result. For a local model, set `OPENAI_BASE_URL` to the OpenAI-compatible API base and pass the served model ID.

## Guides

- Build a runnable agent and verify the endpoint. [Getting started](./getting-started.md)
- Work with SDK messages, results, and conversation history. [Core concepts](./core-concepts.md)
- Write native tools and register existing Marie tools. [Tool development](./tool-development.md)
- Choose tools from a larger catalog. [Tool discovery](./tool-discovery.md)
- Explore planners, specialists, and document workflows. [Agent patterns](./built-in-agents.md)
- Run the CLI examples. [Examples](./examples.md)
- Look up the native types and Marie integration helpers. [API reference](./api-reference.md)
