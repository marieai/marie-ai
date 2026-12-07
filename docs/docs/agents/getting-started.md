---
sidebar_position: 2
---

# Getting Started

## Installation

Use Python 3.12 and install the OpenAI integration in your application environment.

```bash
pip install 'marie-agent[openai]'
```

Export `OPENAI_API_KEY` for your provider. A self-hosted deployment also needs `OPENAI_BASE_URL`, for example `http://localhost:8000/v1`. Select a served model that supports tool calling. The snippets below read its identifier from `OPENAI_MODEL`.

```bash
export OPENAI_MODEL=gpt-4o-mini
```

## Your first agent

Write a typed Python function and decorate it with `strands.tool`. Strands derives the tool schema from its signature and docstring.

```python
import os

from strands import Agent, tool

from marie.agent.runtime import openai_model


@tool
def percentage(percent: float, amount: float) -> float:
    """Calculate a percentage of an amount."""
    return percent * amount / 100


agent = Agent(
    model=openai_model(os.environ["OPENAI_MODEL"]),
    tools=[percentage],
    system_prompt="Use the percentage tool for percentage calculations.",
    callback_handler=None,
)
result = agent("What is 15 percent of 80?")
print(result)
```

The model requests `percentage(percent=15, amount=80)`. The Python tool returns `12.0`, and the model uses that result to answer. `callback_handler=None` lets the application print the final answer itself.

## Run the examples

From the root of the Marie-AI source checkout, run a single task or start a conversation.

```bash
python examples/agents/agent_simple.py --model "$OPENAI_MODEL" --task "Add 5 and 3" --debug
python examples/agents/agent_simple.py --model "$OPENAI_MODEL" --tui
```

Debug output includes the tool request and the result sent back to the model. To run the same example with another compatible endpoint, change `OPENAI_BASE_URL` and pass its model ID to `--model`.

Explore file, vision, document API, and multi-agent workflows in the [examples guide](./examples.md).
