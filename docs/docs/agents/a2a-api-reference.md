---
sidebar_position: 10
---

# A2A API Reference

Complete API documentation for Marie AI's A2A protocol implementation.

## A2AServer

`strands.multiagent.a2a.A2AServer` serves a native Strands agent over HTTP.
Supply an `agent_factory(context_id)` to isolate conversation state across
A2A contexts. The server generates the agent card from the agent name,
description, and tools. `server.public_agent_card` returns the card and
`server.to_starlette_app()` builds its ASGI application.

The default RPC route is `/` for both `message/send` and `message/stream`.
Discovery is available at `/.well-known/agent-card.json` and the older
`/.well-known/agent.json`.

### Example

```python
from strands import Agent
from strands.multiagent.a2a import A2AServer

from marie.agent.runtime import openai_model

def make_agent(context_id: str) -> Agent:
    return Agent(
        model=openai_model("gpt-4o-mini"),
        name="MyAgent",
        description="Answer questions concisely.",
        system_prompt="Answer questions concisely.",
        callback_handler=None,
    )

server = A2AServer(
    agent_factory=make_agent,
    http_url="http://localhost:8000",
    enable_a2a_compliant_streaming=True,
)
app = server.to_starlette_app()

if __name__ == "__main__":
    server.serve(host="0.0.0.0", port=8000)
```

---

## Official A2A client

Install `marie-agent[a2a]` for the A2A 0.3 client used with this server.

| Operation | SDK interface |
| --- | --- |
| Discover capabilities and skills | `await A2ACardResolver(http, url).get_agent_card()` |
| Connect using discovery | `await ClientFactory.connect(url, client_config=config)` |
| Reuse an existing card | `ClientFactory(config).create(card)` |
| Create a user message | `create_text_message_object(content=question)` |
| Send or stream a message | `async for event in client.send_message(message)` |
| Get a task | `await client.get_task(TaskQueryParams(id=task_id))` |
| Cancel a running task | `await client.cancel_task(TaskIdParams(id=task_id))` |

Import the client functions from `a2a.client` and the request and event types
from `a2a.types`. Pass an `httpx.AsyncClient` to `ClientConfig(httpx_client=http)`
to control connection lifetime, authentication headers, and timeouts.

### Messages and events

`send_message` yields a `Message` for an immediate reply, or a pair
`(Task, update)` for a task-based reply. The task contains the accumulated
state. An update can be a `TaskStatusUpdateEvent`, a `TaskArtifactUpdateEvent`,
or `None`. With Strands compliant streaming, text deltas arrive in artifact
updates. After completion, `task.artifacts` contains the assembled response.
Use `get_message_text` and `get_artifact_text` from `a2a.utils` to read them.

### Task lifecycle

A client configured with `streaming=False` waits for completion by default.
Set `polling=True` as well to receive a task ID while the agent is working.
Pass that ID to `get_task` or `cancel_task`. A server may reject cancellation
once work has reached a terminal state. SDK transport errors derive from
`a2a.client.errors.A2AClientError`.

## Marie DocList endpoints

| Endpoint | DocList response |
| --- | --- |
| `/.well-known/agent-card.json` | Gateway agent card encoded as JSON in a text document |
| `/.well-known/agent.json` | Legacy discovery path for the same card |
| `/a2a` | JSON-RPC response for the request in the first text document |
| `/` | Endpoint names and agent identity |

The gateway card advertises `capabilities.streaming: false`, so the default
SDK client selects `message/send`. The default gateway returns an SDK
`Task`. Setting `a2a_config.streaming: false` returns a `Message` for a
completed send. Plain text deltas form a single text part. A reply that
contains file, data, or annotated text parts preserves each part in artifact
order, including its metadata. For SSE, use the native Strands HTTP application.

[Integration guide](./a2a-integration.md) · [Examples](./a2a-examples.md)
