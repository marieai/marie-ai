---
sidebar_position: 3
---

# Core Concepts

## Agent turns

A `strands.Agent` combines a model, a system prompt, and its available tools. An invocation sends a user turn. If the model returns a tool request, Strands executes the selected tool, appends the result to the conversation, and calls the model again. The invocation returns an `AgentResult`.

Use the same agent instance for follow-up questions within a conversation. Create a separate agent for an independent conversation. Use `limits={"turns": 10}` on an invocation to cap the number of model calls.

## Messages and content

Strands messages are typed dictionaries. Each has a `role` and a list of content blocks. Set instructions with `system_prompt`. Supply text directly or pass content blocks for multimodal input.

```python
from pathlib import Path

from strands.types.content import ContentBlock, Message

history: list[Message] = [
    {"role": "user", "content": [{"text": "Return amounts in USD."}]},
    {"role": "assistant", "content": [{"text": "Understood."}]},
]
question: list[ContentBlock] = [
    {"text": "What total is printed on this invoice?"},
    {"image": {"format": "png", "source": {"bytes": Path("invoice.png").read_bytes()}}},
]
```

Use `Agent(model=model, messages=history)` to initialize the conversation and call `agent(question)` to add the next turn. The resulting history is in `agent.messages`. During tool use the assistant message contains a `toolUse` block and the following user message contains a `toolResult` block with the matching `toolUseId`.

## Results and streaming

`str(result)` renders the final answer. Use `result.message` to inspect content blocks, `result.stop_reason` to inspect why execution ended, and `result.metrics` to inspect usage.

Applications in an event loop can await `agent.invoke_async(prompt)` or consume text as it arrives with `agent.stream_async(prompt)`.

```python
from strands import Agent


async def print_reply(agent: Agent, question: str) -> None:
    async for event in agent.stream_async(question):
        if "data" in event:
            print(event["data"], end="", flush=True)
```

## Structured output

Pass a Pydantic model with `structured_output_model`. Strands validates the result and makes it available through `result.structured_output`. The document review workflow uses this pattern for specialist findings, debate turns, and approval decisions. [Document review workflow](./examples.md#document-review-workflow)

## Persistent memory with Mem0

Install `marie-agent[memory]` to use Mem0 v2 with the SDK's `MemoryManager`. Create a store for the authenticated organization and user. The store uses that same scope for every search and write. Set `agent_id` to further scope the memories to an agent.

```python
from mem0 import AsyncMemory
from strands import Agent
from strands.memory import MemoryManager
from strands.models import Model

from marie.agent.memory import Mem0Store


async def answer(
    model: Model, client: AsyncMemory, organization_id: str, user_id: str, question: str
) -> str:
    store = Mem0Store(client, tenant_id=organization_id, user_id=user_id, agent_id="billing")
    manager = MemoryManager(stores=[store], search_tool_config=False)
    agent = Agent(model=model, memory_manager=manager, callback_handler=None)
    result = await agent.invoke_async(question)
    await manager.flush()
    return str(result)
```

The manager retrieves memories for the current turn and sends new user and assistant text to Mem0 for extraction. `flush()` waits for pending writes before the request's manager is discarded. [Run the cross-session memory example](./examples.md#agent-memory-with-mem0).

For a hosted Marie executor, configure `mem0.enabled: true` and provide the Mem0 client settings (such as `vector_store`, `llm`, and `embedder`) under `mem0`. Each request must supply its authenticated `organization_id` and `user_id`. The executor persists accepted output after its response guardrails have run.

On `/agent/execute`, `/chat`, and `/chat/stream`, an output guardrail can end a turn with `tags.status` set to `blocked` or `escalated`. The response contains a refusal or human-review message. Both decisions skip structured-output retries and writes to conversation history and Mem0.
