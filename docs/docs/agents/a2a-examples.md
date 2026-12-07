---
sidebar_position: 11
---

# A2A Examples

Working examples demonstrating A2A protocol integration with Marie AI.

## Example 1: Simple Echo Agent

A minimal A2A agent that echoes messages back.

```python
from strands import Agent
from strands.multiagent.a2a import A2AServer

from marie.agent.runtime import openai_model

def make_agent(context_id: str) -> Agent:
    return Agent(
        model=openai_model("gpt-4o-mini"),
        name="Echo Agent",
        description="Repeat the user's message prefixed with 'Echo: '.",
        system_prompt="Repeat the user's message prefixed with 'Echo: '.",
        callback_handler=None,
    )

server = A2AServer(
    agent_factory=make_agent,
    http_url="http://localhost:9001",
    enable_a2a_compliant_streaming=True,
)
app = server.to_starlette_app()

if __name__ == "__main__":
    server.serve(host="0.0.0.0", port=9001)
```

### Testing the Echo Agent

```bash
# Check agent card
curl http://localhost:9001/.well-known/agent-card.json | jq

# Send a message
curl -X POST http://localhost:9001/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "Hello World!"}],
        "messageId": "msg-001"
      },
      "configuration": {"blocking": true}
    },
    "id": "1"
  }'
```

---

## Stream a response

Run this client against the echo server above. The SDK tracks task state as
status and artifact updates arrive. Supplying an HTTP client keeps its
connection pool available for subsequent messages and task queries.

```python
import asyncio

import httpx
from a2a.client import ClientConfig, ClientFactory, create_text_message_object
from a2a.types import Message, TaskArtifactUpdateEvent, TaskQueryParams
from a2a.utils import get_artifact_text, get_message_text

async def stream_reply(url: str, question: str) -> None:
    async with httpx.AsyncClient(timeout=60) as http:
        client = await ClientFactory.connect(url, ClientConfig(httpx_client=http))
        message = create_text_message_object(content=question)
        async for event in client.send_message(message):
            if isinstance(event, Message):
                print(get_message_text(event))
                return
            task, update = event
            if isinstance(update, TaskArtifactUpdateEvent):
                print(get_artifact_text(update.artifact, delimiter=""), end="", flush=True)
        stored = await client.get_task(TaskQueryParams(id=task.id))
        print(f"\nTask {stored.id}: {stored.status.state.value}")

if __name__ == "__main__":
    asyncio.run(stream_reply("http://localhost:9001", "Hello!"))
```

## Call a remote agent from a Strands tool

A tool can call a remote service that returns an immediate message or a
completed task. This example requests a blocking response and returns the
remote agent's text to the local model.

```python
import httpx
from a2a.client import ClientConfig, ClientFactory, create_text_message_object
from a2a.types import Message
from a2a.utils import get_artifact_text, get_message_text
from strands import Agent, tool

from marie.agent.runtime import openai_model

@tool
async def ask_echo(question: str) -> str:
    """Ask the remote echo agent to repeat a message."""
    async with httpx.AsyncClient(timeout=60) as http:
        config = ClientConfig(httpx_client=http, streaming=False)
        client = await ClientFactory.connect("http://localhost:9001", config)
        async for event in client.send_message(create_text_message_object(content=question)):
            if isinstance(event, Message):
                return get_message_text(event)
            task, _ = event
            if task.artifacts:
                return "".join(get_artifact_text(a, delimiter="") for a in task.artifacts)
            if task.status.message:
                return get_message_text(task.status.message)
            raise RuntimeError(f"Task {task.id} ended in {task.status.state.value}")
    raise RuntimeError("The remote agent returned no response")

agent = Agent(model=openai_model("gpt-4o-mini"), tools=[ask_echo])
```

## Run the examples

Install `marie-agent[a2a,openai]` for the client and OpenAI model, and
`strands-agents[a2a]` for the HTTP server. Set `OPENAI_API_KEY` when using
the hosted OpenAI model.

The repository also provides deterministic echo, calculator, streaming, and
task-lifecycle agents on ports 9001 through 9004 for local protocol testing.

```bash
docker compose -f tests/agents/test_a2a/docker-compose.yml up --build
```

[Integration guide](./a2a-integration.md) · [API reference](./a2a-api-reference.md)
