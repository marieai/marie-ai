# Marie Agent

`marie-agent` provides Marie domain tools and configuration for the Strands SDK under the `marie.agent` Python namespace. It runs independently of the
Marie server and gateway. Applications can supply a Strands model and choose
their own tools.

## Run a Studio download

Extract the ZIP from **Agent Repository → Download package**. Review the code
before running it. This command executes on your machine outside the sandbox.
Set `MODEL_URL` (or `OPENAI_BASE_URL`) and `OPENAI_API_KEY` in your shell for
a gateway that serves the saved model. In the extracted folder, run

```bash
uv sync --locked
uv run agent "Summarize this delivery notice."
```

Use `uv run agent` for a prompt or pipe a text file into the command.
Use `--system-message` to supply runtime instructions. For Studio-managed
tools, delegation, and graph or swarm members, use **Start session** in Studio.

## Author a Python agent

Implement `build_agent(*, model, tools)` in `agent.py`. Return a native Strands
`Agent`, `Graph` or `Swarm`. Configure the behavior, local tools and hooks there.
Use the injected model for the deployment's selected model and endpoint.

Studio saves the import root (`entryPoint`) and the qualified `factory` in
`manifest.json`. Format 2 packages use `marie.agent.runtime`. A developer
can edit the factory and helpers without implementing the executor protocol.
The SDK validates the request before importing a Python factory and handles
session history and token reporting. A graph or swarm receives earlier
messages as context. Intermediate graph state stays within the invocation.

From a trusted Studio export with `MODEL_URL` and `OPENAI_API_KEY` set,
run a task with `uv run --locked agent "Review the order."`. To test the
JSON protocol for a Python factory directly, run

```bash
echo '{"task":"Review the order.","system_message":"Follow the saved instructions."}' | uv run --locked python -m marie.agent.runtime --entrypoint agent:build_agent
```

Omit `--entrypoint` to use the saved factory. Supplying it checks the saved
export and cannot redirect execution to another module. A visual single agent
exports `agent:definition`. Studio compositions with managed members run
through the member scheduler. Existing format 1 packages retain their own
`__main__.py` until saved again.

When releasing changes to the runner, rebuild the Studio export wheels and
the Firecracker guest from the same SDK checkout. Update the guest before
deploying packages that call a new SDK entry point.

## Define a Studio agent

Studio generates a definition and exports its bound `build` method. The same
definition can build a fresh agent for each conversation.

```python
from marie.agent import AgentDefinition, ModelConfig

definition = AgentDefinition(
    name="Receiving clerk",
    model=ModelConfig(model_id="delivery-model", temperature=0),
    instructions=("Review the delivery notice.", "Report missing quantities."),
)

build_agent = definition.build
```

Set `MODEL_URL` and `OPENAI_API_KEY` before calling `build_agent("Runtime instructions")`.
The factory applies the runtime system message, admitted tool descriptors,
assigned skills, specialist agents and session options. A tool mentioned in
the prompt still needs a saved assignment and a matching runtime grant.

For structured responses, supply `schema_name` and `output_schema`. The SDK
requests strict JSON from the model. The Studio package runner also validates
the returned document before emitting it.

## Run the simple agent

Install the package with OpenAI-compatible model support in a Python 3.12
environment.

```bash
pip install 'marie-agent[openai]'
```

Set `OPENAI_API_KEY` in the checkout's `.env` file or export it in your shell.
Exported variables take precedence. For a self-hosted deployment, also set
`OPENAI_BASE_URL` to the API base, including `/v1` when your server expects it.
Set `OPENAI_MODEL` to a served model that supports function calling, or pass
its ID with `--model` when running the example.

```bash
python examples/agents/agent_simple.py --model YOUR_MODEL_ID --task 'Add 5 and 3'
```

The example registers an `add` tool. Strands sends its schema to the model,
executes the requested call in Python, and sends the result back for the final
answer. Existing deployments can use the same endpoint URL that they use with
other OpenAI-compatible clients. The example also accepts the older
`OPENAI_API_URL` environment variable.

## Review a tool call before it runs

From the source checkout, run the standalone human-in-the-loop example with the same provider configuration:

```bash
python examples/agents/marie_agent_human_in_the_loop.py --model YOUR_MODEL_ID
```

The application displays the file edit proposed by `marie.agent.Agent`, collects your decision, and resumes the agent. Approving the default request lets Marie’s `FileWriteTool` append a line to `review-summary.txt` in your current directory.

## Use Marie tools with a Strands agent

```python
import os

from strands import Agent
from strands.models.openai import OpenAIModel

from marie.agent.tools.filesystem import FileReadTool

model = OpenAIModel(model_id=os.environ["OPENAI_MODEL"])
agent = Agent(model=model, tools=[FileReadTool()])
agent("Summarize the README.md file in this directory.")
```

The model object controls inference. For an OpenAI-compatible provider, set
`OPENAI_BASE_URL` to the provider's API base. This also works with a gateway
that exposes Chat Completions and supports the model's tool calls.

## Connect an MCP tool server

The [runnable MCP example](../../examples/agents/mcp_document_agent.py) uses
`marie.agent.Agent` to discover and call a remote tool. Run it with the
[local AIMock fixture or your own MCP endpoint](../../docs/docs/agents/examples.md#classify-a-document-through-mcp).

Applications can give Strands an MCP server URL directly. For example, with an
MCP server that publishes a document search tool, set `MCP_SERVER_URL` to its
streamable HTTP endpoint.

```python
import os

from strands import Agent
from strands.models.openai import OpenAIModel
from strands.tools.mcp import MCPClient

model = OpenAIModel(model_id=os.environ["OPENAI_MODEL"])
documents = MCPClient(url=os.environ["MCP_SERVER_URL"])
with Agent(model=model, tools=[documents]) as agent:
    agent("Find documents about invoice reconciliation.")
```

Marie deployments can also resolve named database tools and signed plugins
through their executor configuration. The standalone A2A example uses the
official client SDK, available with `marie-agent[a2a]`. Install
`marie-agent[memory]` for Mem0 and pass a tenant-scoped `Mem0Store` to the
Strands memory manager. [Run the Mem0 example across two agent sessions](../../docs/docs/agents/examples.md#agent-memory-with-mem0).

## Migrating Python callers

Use `strands.Agent` for execution, `await agent.invoke_async(...)` for one
response, and `agent.stream_async(...)` for SDK events. The SDK owns the
conversation in `agent.messages`. Each message has role `user` or `assistant`
and an ordered list of content blocks. Pass system instructions to the agent
constructor. Supply images as SDK image blocks with image bytes.

| Previous API | Replacement |
| --- | --- |
| `ReactAgent` and `OpenAICompatibleWrapper` | `strands.Agent` with a Strands model such as `OpenAIModel` |
| `Message.user(text)` | Pass the text to the agent, or construct an SDK message with content blocks |
| `FunctionTool.from_defaults` and `register_tool` | Decorate a Python function with `strands.tool` and pass it in `Agent(tools=[...])` |
| `--backend marie` | Select a served model with `--model` and configure its OpenAI-compatible API base with `OPENAI_BASE_URL` |
| `marie.agent.a2a.A2AClient` | Use the official `a2a.client.ClientFactory` |
| `marie.agent.config.AgentConfig` | For executor YAML, import `marie.executor.agent.config.AgentConfig` in the host application |

Tool-enabled examples require a model that supports native function calls. The
Marie server converts its HTTP payloads at the endpoint boundary. Install
`marie-ai[agent-a2a-server]` to expose a native Strands agent through the
gateway A2A routes.
