---
sidebar_position: 9
---

# A2A Protocol Integration

Marie AI supports Google's Agent-to-Agent (A2A) protocol for bidirectional agent interoperability. This enables Marie agents to communicate with external A2A-compatible agents and expose Marie agents to external systems.

The Strands A2A server exposes a native agent over HTTP. Clients use the
official A2A SDK to discover the agent card, negotiate streaming and track
tasks. Marie deployments can also send JSON-RPC through the DocList gateway.

## Quick Start

### Exposing a Marie Agent via A2A

Install `marie-agent[openai]` and `strands-agents[a2a]` and set `OPENAI_API_KEY`
for the model. The SDK serves the agent card at `/.well-known/agent-card.json`
and accepts JSON-RPC requests at `/`.

```python
from strands import Agent
from strands.multiagent.a2a import A2AServer

from marie.agent.runtime import openai_model

def make_agent(context_id: str) -> Agent:
    return Agent(
        model=openai_model("gpt-4o-mini"),
        name="WeatherBot",
        description="Explain weather terms and forecasts.",
        system_prompt="Explain weather terms and forecasts.",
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

### Call an external agent

Install `marie-agent[a2a]` for the compatible Python client dependencies.
`ClientFactory.connect` fetches the agent card, chooses a transport and
creates a client. Use `streaming=False` for a single blocking response. The
client yields either a message or a pair containing the current task and its
latest update.

```python
import httpx
from a2a.client import ClientConfig, ClientFactory, create_text_message_object
from a2a.types import Message
from a2a.utils import get_artifact_text, get_message_text

async def call_external_agent(url: str, question: str) -> str:
    async with httpx.AsyncClient(timeout=60) as http:
        config = ClientConfig(httpx_client=http, streaming=False)
        client = await ClientFactory.connect(url, client_config=config)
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
```

For a stateful conversation, set `message.context_id` to the same value on
subsequent messages. Give independent conversations distinct context IDs.
The Strands examples show how to expose this call as a tool.
[Remote agents as tools](./a2a-examples.md#call-a-remote-agent-from-a-strands-tool)

## Marie gateway configuration

In a Marie deployment, `A2AMarieExecutor` forwards the gateway's DocList JSON
payloads to the Strands server. Clients discover the gateway card at
`/.well-known/agent-card.json` or the legacy `/.well-known/agent.json`.
The card advertises `streaming: false`, so the default SDK client sends
`message/send` to `/a2a`. For SSE, connect to the native Strands HTTP server.
A custom `agent_factory(context_id, **agent_config)` can build each context’s
agent. The `agent_class` option also accepts a fully qualified Strands agent
class and passes `context_id` when its constructor declares it.

```yaml
jtype: A2AMarieExecutor
with:
  agent_config:
    model: gpt-4o-mini
    name: WeatherBot
    description: Explain weather terms and forecasts.
  a2a_config:
    url: http://localhost:8000/a2a
```

By default, the gateway returns the SDK `Task` for a blocking send.
Set `a2a_config.streaming: false` to receive a `Message` when the send completes.

## Studio Integration

Marie Studio provides a comprehensive UI for managing external A2A agents.

### Accessing External Agents

1. Navigate to **Agents** in the main sidebar
2. Click the **External A2A** tab

### Adding an External Agent

1. Click the **Add Agent** button
2. Enter the agent's base URL (e.g., `https://my-agent.example.com`)
3. Click **Discover** to fetch the agent card
4. Optionally override the agent name
5. Click **Register Agent** to add it to your repository

### Agent Card Display

Once registered, you can view detailed information about each agent:

- **Status**: Online, offline, or error state
- **Version**: Agent version from the card
- **Skills**: List of capabilities with descriptions and examples
- **Capabilities**: Streaming, push notifications, state history
- **Input/Output Modes**: Supported content types

### Health Monitoring

- **Individual Refresh**: Click the refresh icon on any agent row
- **Bulk Health Check**: Click **Health Check** to verify all agents
- **Status Indicators**: Visual badges showing connection status
- **Error Details**: View error messages when agents are unreachable

### Testing Agents

The detail panel includes a test interface:

1. Select an agent to view its details
2. Enter a test message in the **Test Connectivity** section
3. Click **Send Test Message**
4. View the response time and success/error status

For streaming-capable agents, the test interface shows real-time task status updates.

### Managing Agents

- **Refresh**: Update the agent card from the source
- **Documentation**: Quick link to agent documentation (if provided)
- **Remove**: Unregister the agent (does not affect the remote agent)

### Best Practices

- Use descriptive names when overriding auto-discovered names
- Regularly run health checks to identify connectivity issues
- Review agent capabilities before integrating into workflows
- Test agents with sample messages before production use

## Messages

Strands converts incoming A2A parts into model content. With compliant streaming
enabled, generated text arrives as artifact updates followed by the final task
state. Each context has its own agent and conversation history.

## Next Steps

- [A2A API Reference](./a2a-api-reference.md) - Detailed class documentation
- [A2A Examples](./a2a-examples.md) - Working code examples
- [Tool Development](./tool-development.md) - Creating custom tools
