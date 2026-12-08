---
sidebar_position: 7
---

# Examples

This guide covers the example agents included with Marie-AI. Run the commands from the root of the source checkout. The model-driven examples use the Strands SDK.

## Overview

| Example | Description | Use Case |
|---------|-------------|----------|
| `mcp_document_agent.py` | Discover and call an MCP tool | Document classification with AIMock or a live provider |
| `agent_simple.py` | Basic tools demo | Learning fundamentals |
| `agent_memory.py` | Recall preferences across fresh agent sessions with Mem0 | User-scoped long-term memory |
| `resume_agent_approval.py` | Persist a pending tool approval and resume in a new process | Asynchronous invoice review |
| `marie_agent_human_in_the_loop.py` | Pause and resume a standalone Marie agent | Review a proposed file edit |
| `executor_mcp_human_in_the_loop.py` | Human approval before an executor calls MCP | Review a remote document classification request |
| `query_plan_tool_review.py` | Dispatch a query-plan task to an agent and wait for a human before a tool runs | Review the exact arguments of an invoice file write |
| `executor_human_in_the_loop.py` | Run AgentExecutor with a simulated reviewer and model | Exercise a worker locally |
| `human_in_the_loop.py` | Human approval before a tool call | Recording document review notes |
| `agent_assistant.py` | Full-featured assistant | General-purpose tasks |
| `assistant_vision.py` | Vision-language agent | Image analysis |
| `planning_with_subagents.py` | Lead tracks a plan and delegates its steps | Classification and review queue selection |
| `publish_agent_events.py` | Publish from inside a running agent tool | Notify a subscriber when an invoice total has been checked |
| `planning_agent.py` | Multi-step planning | Complex workflows |
| `document_agent.py` | Marie API integration | Document processing |
| `vision_document_agent.py` | Advanced document agent | Document understanding |
| `agent_with_subagent.py` | Create a specialist with `Agent.as_tool()` | Lead-agent synthesis or direct handoff |
| `compare_workflow_routing.py` | Run the same invoice under two workflow routing policies | Fixed steps or a validation loop |
| `watch_cancel_workflow.py` | Subscribe to workflow events and cancel an active run over HTTP | Observe a worker from a separate client |
| `multi_agent_router.py` | Task routing | Multi-agent orchestration |
| `document_review_workflow.py` | Concurrent review and structured decisions | Approval or escalation |

## Running Examples

Install `marie-agent[openai]` in a Python 3.12 environment. Set `OPENAI_API_KEY` in the checkout's `.env` file or your shell. For a self-hosted model, set `OPENAI_BASE_URL` to its OpenAI-compatible API base and use `--model` to select a served model that supports tool calls.

```bash
# Task mode (single query)
python examples/agents/agent_simple.py --task "Add 5 and 3"

# Interactive mode
python examples/agents/agent_simple.py --tui

# With a specific model
python examples/agents/agent_assistant.py --model gpt-4o-mini --task "What time is it?"
```

## Simple Agent

**File:** `examples/agents/agent_simple.py`

The starter agent exposes arithmetic, date and time, file listing, file reading, image metadata, and a stateful counter. Strands sends the tool schemas to the model, executes the requested function, and returns the tool result to the model to compose its answer.

### Tools Included

The example decorates Python functions with `strands.tool`. The function signature supplies the input schema.

```python
import json

from strands import tool


@tool
def add(a: float, b: float) -> str:
    """Add two numbers."""
    return json.dumps({"a": a, "b": b, "result": a + b})
```

### Class-Based Tool Example

`CounterTool` implements Marie's `AgentTool` interface. Pass the instance to Strands to retain its input schema and counter state across calls. This example registers both kinds of tool on the same Strands agent.

```python
from strands import Agent

from examples.agents.agent_simple import CounterTool, add
from marie.agent.cli import create_model

agent = Agent(
    model=create_model(),
    tools=[add, CounterTool(start=0)],
    callback_handler=None,
)
print(agent("Use add to add 5 and 3."))
```

### Running

```bash
python examples/agents/agent_simple.py --task "Add 5 and 3"
python examples/agents/agent_simple.py --task "What time is it?"
python examples/agents/agent_simple.py --task "Increment counter by 5, then multiply by 2"
python examples/agents/agent_simple.py --tui
```

## Agent memory with Mem0

Install the memory extra from the source checkout in your active Python 3.12 environment. The configured endpoint must serve both chat completions and embeddings. Use `OPENAI_MODEL` for the agent and Mem0 extraction. The default embedding model is `text-embedding-3-small` with 1536 dimensions. For another embedding model, set `OPENAI_EMBEDDING_MODEL` and `OPENAI_EMBEDDING_DIMENSIONS` to match it.

```bash
uv pip install ./packages/marie-instrumentation './packages/marie-agent[openai,memory]'
python examples/agents/agent_memory.py --user alice "I prefer my invoice summaries in euros."
python examples/agents/agent_memory.py --user alice "Which currency do I prefer for invoice summaries?"
python examples/agents/agent_memory.py --user bob "Which currency do I prefer for invoice summaries?"
```

Each command starts a new agent. The first waits for Mem0 to extract and save Alice's preference. On the second, Strands retrieves the preference for Alice and supplies it to the model. On a fresh demo store, Bob's preference is unknown. The demo keeps Qdrant vectors and SQLite history under `~/.marie/agent-memory-demo`. Use the same `--store-dir` across runs, or choose a new directory to start over.

## Human approval before a tool call

From the source checkout, run the example with your tool-capable model:

```bash
python examples/agents/human_in_the_loop.py --model YOUR_MODEL_ID
```

The default request asks the agent to record “Total verified” for document `INV-1042`. Strands shows the proposed tool call and its arguments in the terminal. Enter `y` to append the note to `review-notes.jsonl` in the current directory, or `n` to decline the write. Use `--task` to try your own document ID and note.

The agent registers `HumanInTheLoop(ask="stdio")`. Strands collects the decision before calling the tool and returns the outcome to the model. [Strands human-in-the-loop guide](https://strandsagents.com/docs/user-guide/sdk/agents/interventions/human-in-the-loop/)

## Pause and resume a Marie agent

```bash
python examples/agents/marie_agent_human_in_the_loop.py --model YOUR_MODEL_ID
```

This standalone example imports `Agent` and `openai_model` from `marie.agent` and registers Marie’s `FileWriteTool`. When Strands returns an interrupt, the application displays the proposed path, content, and write mode. Enter `y` to allow the write or press Enter to decline. The application passes each decision and its interrupt ID back to the same agent. The default task appends an invoice review to `review-summary.txt` in the working directory. [Strands interrupt and resume example](https://strandsagents.com/docs/user-guide/sdk/agents/interventions/human-in-the-loop/)

## Resume approval in another process

Start the [AIMock fixture](#classify-a-document-through-mcp) and use a Python environment with `marie-agent[openai]` installed. From the checkout root, start an invoice review in a new local directory:

```bash
session_dir=$(mktemp -d)
python examples/agents/resume_agent_approval.py --session-dir "$session_dir" start invoice-1042
```

The process exits with a tool call waiting for review. From another Python process, choose one decision for that session:

```bash
python examples/agents/resume_agent_approval.py --session-dir "$session_dir" resume invoice-1042 approve
```

If you open a second terminal, use the same directory path and session ID. Approval writes a review receipt under `reviews/` in the session directory. To decline, replace `approve` with `deny`. Denial creates no receipt for that session. Use a fresh session ID to try the other decision. The first reviewer’s decision is saved before the tool runs. If that process stops, retry the same decision to finish. The CLI rejects a conflicting decision. Use a private directory on a local POSIX filesystem that supports file locking and atomic rename.

## Run the executor with a mock reviewer

From a Marie AI checkout with its server and agent dependencies installed, run either decision:

```bash
python examples/agents/executor_human_in_the_loop.py --decision deny
python examples/agents/executor_human_in_the_loop.py --decision approve
```

The example calls the real `AgentExecutor.execute_endpoint` (`/agent/execute`) in process. A mock model requests `file_write`, and the executor’s `review_tool_call` callback receives the proposal. Denial returns the tool error. Approval appends one line to `review-summary.txt`. An in-memory HTTP transport supplies the model responses, so both commands run offline.

The callback is configured when constructing the executor. It returns a boolean while the request is active. An application can replace the mock reviewer with an async callback that waits for its reviewer’s decision.

## Run a query plan that waits before a tool call

From a Marie AI checkout with the server and agent dependencies installed, run the example with an offline model.

```bash
python -m examples.agents.query_plan_tool_review
```

The `agent_tool_review` planner produces one job for `agent_executor://agent/execute-reviewed`. The example dispatches that job to a local `AgentExecutor`. When the agent proposes `file_write`, the terminal displays the path, content, and append flag. The file stays untouched while the prompt is open. Enter `y` to append a line to `review-summary.txt` in the working directory, or press Enter to decline. Strands gives the same agent the tool result or denial so it can finish its turn.

For a scheduled run, supply this submission metadata and configure the target executor with its tools, model, and async `review_tool_call` callback.

```json
{
  "planner": "agent_tool_review",
  "run_params": {"task": "Append the invoice review to review-summary.txt."}
}
```

For a Python-hosted worker, pass the async callback directly. In worker YAML, set `with.review_tool_call` to the import path of a deployment-owned callback, for example `my_service.approvals:review_tool_call`. It receives the job ID, a fresh review ID, and the Strands proposal as one string. Return the boolean `True` to approve that call. The response includes counts in `tags.tool_reviews`.

Each proposed tool call gets its own review. A task that uses no tool can finish immediately. An executor with no reviewer configured rejects this route before invoking the model. Review time counts toward the executor request timeout (300 seconds by default) and the scheduler's job deadline. The pending decision lives in the active worker request. Restarting the worker loses that wait. A scheduler retry starts a fresh agent. For tools with side effects, use idempotent tools or disable job retries for the submission.

## Classify a document through MCP

The standalone Marie agent connects to a Streamable HTTP MCP server. Strands discovers the tool schema, asks the model which tool to use, and sends the tool result back to the model.

To try both endpoints locally, start the repo’s AIMock fixture in one terminal:

```bash
cd Dockerfiles/aimock/programmatic
npm ci
node agent-mcp.mjs
```

From the checkout root in a second terminal, run:

```bash
python examples/agents/mcp_document_agent.py --aimock-url http://127.0.0.1:4010
```

AIMock serves Chat Completions at `/v1` and MCP at `/mcp`. Its model requests `classify_document` for `doc_12345` and echoes the tool result. The fixture returns `invoice` with confidence `0.97`. Add `--review` to inspect the arguments and approve or deny the call. Set `AIMOCK_PORT` when starting the fixture to use another port.

For your own deployment, set `MCP_SERVER_URL` to your MCP endpoint, `OPENAI_MODEL` to a tool-capable model, and the usual `OPENAI_API_KEY` and `OPENAI_BASE_URL` for your provider. Choose a task supported by your server. For example, with a document search tool:

```bash
python examples/agents/mcp_document_agent.py --task "Find the vendor payment terms" --review
```

## Review an MCP call from AgentExecutor

Start the [AIMock fixture](#classify-a-document-through-mcp). From the checkout root in a Python environment with the Marie server and agent dependencies, run:

```bash
python examples/agents/executor_mcp_human_in_the_loop.py
```

The example discovers `classify_document` from MCP and passes that tool to the real `AgentExecutor`. It invokes the executor’s `/agent/execute` handler in process. When the model proposes sending `doc_12345`, the executor’s async review callback displays the tool name and arguments.

- Enter `y` to send the classification request. AIMock returns `invoice` with confidence `0.97`, and the model echoes the result.
- Enter `n` or press Enter to decline. The executor sends the denial back to the model and skips the MCP tool call.

The MCP session stays open until the executor finishes. Human review happens during that request. Pass `--aimock-url` to use a different fixture address.

## Watch and cancel a running workflow

From the checkout root, start the example server in an environment with the Marie server and agent dependencies installed. It runs a Strands reviewer with a delayed local model, giving the client time to cancel an active agent call.

```bash
python -m uvicorn examples.agents.cancel_workflow_server:app --port 8000
```

Run the client in another terminal for the complete demonstration.

```bash
python -m examples.agents.watch_cancel_workflow
```

The client opens the event stream, starts an invoice review, and waits until the reviewer is running before requesting cancellation. Look for `SSE workflow_cancelled` followed by a GET reporting `status=cancelled current_agent=None`.

To put the observer and operator in separate processes, leave the server running. In the operator terminal, start a new review and print its ID. The example reviewer takes two minutes to finish on its own.

```bash
url=http://127.0.0.1:8000/api/agent-workflows
workflow_id=$(curl -fsS -X POST "$url" -H 'Content-Type: application/json' \
  -d '{"goal":"Review invoice INV-1042.","agents":["reviewer"],"config":{"timeout":150}}' \
  | python -c 'import json,sys; print(json.load(sys.stdin)["workflow_id"])')
echo "$workflow_id"
```

In the observer terminal, substitute the printed ID.

```bash
python -m examples.agents.watch_cancel_workflow --workflow-id WORKFLOW_ID
```

Once the observer prints `SSE connected`, cancel from the operator terminal.

```bash
curl -fsS -X POST "$url/$workflow_id/cancel"
```

The observer reads the terminal event and checks the final workflow status. If the run has already ended when the observer attaches, it reads the checkpoint directly. The stream has no replay, and the example server keeps checkpoints in memory for its process lifetime.

## Compare workflow routing policies

From the checkout root, run this example with the Marie server and agent dependencies installed:

```bash
python -m examples.agents.compare_workflow_routing
```

Both runs give the same invoice to the same extractor and validator. The invoice header omits the currency, but the remittance section contains it. Watch what each coordinator does when the validator requests a second extraction:

| Policy | Order of execution | Invoice outcome |
| --- | --- | --- |
| `SequentialRoutingPolicy` | extraction → validation | The sequence ends after validation flags the missing currency. |
| `MessageDrivenRoutingPolicy` | extraction → validation → extraction → validation | The extractor follows the request back to the remittance section. The validator receives the corrected currency. |

A completed workflow can still return an incomplete invoice. Read the validation result alongside the workflow status.

## Create a lead agent with a specialist subagent

The `review_lead` agent delegates document classification to a second `marie.agent.Agent` named `document_classifier`. The specialist owns the MCP connection. Its name and description tell the lead when to call it, and the lead passes the document ID in the delegated task.

Start the [AIMock fixture](#classify-a-document-through-mcp), then run either strategy from the checkout root with `marie-agent[openai]` installed:

```bash
python examples/agents/agent_with_subagent.py --strategy synthesize
python examples/agents/agent_with_subagent.py --strategy handoff
```

| Strategy | How to register the specialist on the lead | What the caller receives |
| --- | --- | --- |
| `synthesize` | `tools=[specialist.as_tool()]` | The lead reads the specialist’s classification and writes “doc_12345 is an invoice (97% confidence).” |
| `handoff` | `tools=[specialist.as_tool(delegate=True)]` | The specialist’s JSON record, including the confidence and alternative categories. The run ends after the specialist answers. |

Both strategies use the same specialist and make one MCP call. To try your own deployment, pass its Strands model, MCP URL, and task to `review_document()`. The MCP server must expose `classify_document`. [Strands subagent guide](https://strandsagents.com/docs/user-guide/harness/configure/subagents/)

For a lead that chooses among several specialists, see `multi_agent_router.py`. For concurrent specialists whose findings feed a decision, see `document_review_workflow.py`. Marie’s server-side `WorkflowCoordinator` also supports sequential and message-driven routing when the workflow needs to control which agent runs next.

## Basic Assistant

**File:** `examples/agents/agent_assistant.py`

The assistant combines time and calculation tools with local file and shell operations.

### Tools Included

| Tool | Description |
|------|-------------|
| `get_current_time` | Get the date and time in an IANA timezone |
| `calculator` | Evaluate arithmetic, percentages, and scientific functions |
| `run_shell_command` | Execute a local shell command with a timeout |
| `read_file` | Read lines from a local file |
| `write_file` | Create, replace, or append to a local file |
| `web_fetch` | Fetch a URL and extract its text |
| `system_info` | Get system information |

The file and shell tools operate with the permissions of the process running the example.

### Running

```bash
python examples/agents/agent_assistant.py --task "What time is it in Tokyo?"
python examples/agents/agent_assistant.py --task 'Calculate 15% tip on $85.50'
python examples/agents/agent_assistant.py --task "List files in current directory"
python examples/agents/agent_assistant.py --tui
```

## Vision Assistant

**File:** `examples/agents/assistant_vision.py`

Image analysis and manipulation using vision-language models.

### Tools Included

| Tool | Description |
|------|-------------|
| `image_info` | Get image metadata, including dimensions and format |
| `crop_image` | Crop by region or coordinates |
| `resize_image` | Resize with aspect ratio preservation |
| `convert_image` | Format conversion (PNG, JPG, WebP, etc.) |
| `executor_document_analysis` | Demonstrate the Marie executor interface with a simulated response |

### Multimodal Input

Use a vision-capable model. The example's `file_prompt` helper reads the image into a Strands content block and includes the file path in the text so tools can open the same image. Install Pillow for the image inspection and manipulation tools.

```python
from examples.agents.assistant_vision import create_vision_assistant
from marie.agent.cli import file_prompt

agent = create_vision_assistant()
print(agent(file_prompt("Describe this image", "photo.jpg")))
```

### Running

```bash
python examples/agents/assistant_vision.py --image photo.jpg --query "Describe this image"
python examples/agents/assistant_vision.py --image doc.png --query "Crop the top half"
python examples/agents/assistant_vision.py --tui
```

## Publish an event during agent execution

Start the [AIMock fixture](#classify-a-document-through-mcp). In a second terminal, from the checkout root with the Marie server and agent dependencies installed, run:

```bash
python examples/agents/publish_agent_events.py
```

The application registers an async subscriber on Marie’s in-process `EventPublisher` before invoking the agent. Inside the `check_invoice_total` tool, Python sums the line totals and publishes `invoice.total_checked`. The event carries the job ID, invoice ID, computed and stated totals in cents, and a `matches` boolean. The tool then returns its finding to the model.

The terminal shows two outputs: a `[subscriber]` line when the event is delivered, followed by the `[agent]` reply. The sample invoice totals 2,000 cents and produces `"matches": true`. Each run generates a new job ID for correlation. The publisher delivers to subscribers in the same process and drains pending events on shutdown.

To use your own provider, pass `--model "$OPENAI_MODEL"`. Add `--task` to check a different invoice.

## Plan with specialist subagents

Start the [AIMock fixture](#classify-a-document-through-mcp) and run the example from the checkout root:

```bash
python examples/agents/planning_with_subagents.py
```

The lead is a `marie.agent.Agent` with the Strands `Todos` plugin and two specialists registered with `as_tool()`. The terminal shows its checklist and each assignment as the model makes the call.

1. The lead writes a plan to classify the document and recommend a queue.
2. The classification subagent calls `classify_document` over MCP. The lead passes the returned record, including the confidence, to the queue reviewer.
3. The queue reviewer applies the example’s routing policy. An invoice with confidence of at least 0.95 goes to accounts payable. Other records go to manual review.
4. The lead completes the checklist and summarizes both findings. For `doc_12345`, the fixture returns an invoice with 97% confidence, so the recommended queue is accounts payable.

AIMock scripts the model turns for that fixture task. To have a live model plan a different review, set `MCP_SERVER_URL` and your usual provider credentials, then supply the task:

```bash
python examples/agents/planning_with_subagents.py --model "$OPENAI_MODEL" \
  --task "Classify document INV-1042 and recommend its review queue."
```

The MCP server must advertise `classify_document`. The queue recommendation is returned to the caller.

## Planning Agent

**File:** `examples/agents/planning_agent.py`

Multi-step task planning and execution.

### Tools Included

| Tool | Description |
|------|-------------|
| `list_files` | List files with recursion support |
| `read_file` | Read file contents |
| `write_file` | Write files |
| `analyze_text` | Text statistics (words, patterns) |
| `analyze_code` | Code metrics (functions, classes) |
| `create_csv` | Create CSV files |
| `read_csv` | Read CSV files |
| `generate_report` | Generate markdown/text reports |
| `run_calculation` | Math with variables |

### Planning Pattern

The agent's system prompt asks the model to create a numbered plan, use tools to execute each step, verify the results, and summarize its findings. Each CLI invocation allows up to 15 model turns.

```python
from examples.agents.planning_agent import create_planning_agent

agent = create_planning_agent()
print(agent("List the Python examples and count their functions.", limits={"turns": 15}))
```

### Running

```bash
python examples/agents/planning_agent.py --task "Analyze all Python files in ./src"
python examples/agents/planning_agent.py --task "Create a summary report of this project"
python examples/agents/planning_agent.py --tui
```

## Document Agent

**File:** `examples/agents/document_agent.py`

Document processing using Marie API.

### Tools Included

| Tool | Description |
|------|-------------|
| `document_ocr` | Text extraction via Marie OCR |
| `document_classifier` | Document type classification |
| `table_extractor` | Table detection and extraction |
| `ner_extractor` | Named entity recognition |
| `kv_extractor` | Form field extraction |
| `document_info` | File metadata |
| `check_marie_status` | API health check |

### Marie API Integration

Configure the document tools with `MARIE_API_URL`, `MARIE_API_KEY`, and `MARIE_QUEUE_ID`. The model endpoint selects tools. The tools call the Marie API using their own connection settings.

### Document Message Format

`file_prompt` attaches supported documents, including PDFs, as Strands document blocks. It attaches supported images as image blocks and includes the local path for the OCR and extraction tools.

```python
from examples.agents.document_agent import init_document_agent
from marie.agent.cli import file_prompt

agent = init_document_agent(use_planning=True)
print(agent(file_prompt("Extract the invoice totals.", "invoice.pdf"), limits={"turns": 15}))
```

### Running

```bash
# Requires running Marie API server
python examples/agents/document_agent.py --document invoice.pdf --task "Extract all text"
python examples/agents/document_agent.py --document form.png --task "Extract name and date fields"
python examples/agents/document_agent.py --demo
python examples/agents/document_agent.py --tui
```

## Vision Document Agent

**File:** `examples/agents/vision_document_agent.py`

Advanced document understanding with task categorization.

### Tools Included

Function-based tools wrapping Marie APIs include the following.

- `ocr(image, language, mode)` - Text extraction
- `detect_tables(image)` - Table detection
- `extract_table_structure(image, table_bbox)` - Detailed table parsing
- `classify_document(image)` - Document classification
- `extract_key_value(image, fields)` - Form field extraction
- `extract_entities(text, image)` - NER with fallback patterns
- `vqa(image, question)` - Visual question answering
- `detect_layout(image)` - Layout analysis

### Agent Types

```python
from examples.agents.vision_document_agent import init_vision_document_agent

# Standard vision document agent
agent = init_vision_document_agent(agent_type="vision")

# Extraction-focused agent
agent = init_vision_document_agent(agent_type="extraction")

# Question-answering agent
agent = init_vision_document_agent(agent_type="qa")
```

### Task Categorization

The CLI enriches the task with a category, suggested tools, and a design pattern when available. In interactive mode, enter `info Extract tables from this document` to inspect this analysis before running the agent.

```python
from examples.agents.vision_document_agent import task_prompt

print(task_prompt("Extract tables from this document", agent_type="vision"))
```

### Demos

Use `--demo table`, `--demo invoice`, `--demo qa`, or `--demo form` to print a walkthrough of a document task.

### Running

```bash
python examples/agents/vision_document_agent.py --task "Extract tables" --image doc.png
python examples/agents/vision_document_agent.py --demo table
python examples/agents/vision_document_agent.py --demo invoice
python examples/agents/vision_document_agent.py --tui
```

## Multi-Agent Router

**File:** `examples/agents/multi_agent_router.py`

The router is a Strands agent with three specialists registered as tools.

### Architecture

| Specialist tool | Tool available to that specialist |
|-----------------|-----------------------------------|
| `time_assistant` | `get_time` |
| `math_assistant` | `calculator` |
| `file_assistant` | `list_files` |

For a calculation, the router calls `math_assistant`. The specialist calls `calculator`, receives the result, and returns its answer to the router. The router can answer general questions directly.

### Specialized Agents

Each specialist's name and description become its tool interface. This two-agent version shows the registration used by the full example.

```python
from strands import Agent

from examples.agents.multi_agent_router import calculator
from marie.agent.cli import create_model

model = create_model()
math_assistant = Agent(
    model=model,
    name="math_assistant",
    description="Calculate arithmetic and percentages.",
    tools=[calculator],
    callback_handler=None,
)
router = Agent(
    model=model,
    tools=[math_assistant],
    system_prompt="Delegate calculations to the math assistant.",
    callback_handler=None,
)
print(router("Calculate 25 * 4", limits={"turns": 10}))
```

### Running

```bash
python examples/agents/multi_agent_router.py --task "What time is it?"
python examples/agents/multi_agent_router.py --task "Calculate 25 * 4"
python examples/agents/multi_agent_router.py --task "List Python files"
python examples/agents/multi_agent_router.py --tui
```

## Document Review Workflow

`examples/agents/document_review_workflow.py` routes each request to review specialists, compares approval and escalation arguments, and emits a JSON decision with its evidence. Deterministic mode runs locally. In live mode, Strands agents produce validated Pydantic outputs for the specialist findings, debate turns, and final decision.

```bash
python examples/agents/document_review_workflow.py --sample risky
python examples/agents/document_review_workflow.py --sample safe --mode live --model gpt-4o-mini
```

## Test Suite

**File:** `examples/agents/test_agents.py`

This interactive test driver sends example prompts to the configured endpoint and prints its responses.

### Usage

```bash
# List all available tests
python examples/agents/test_agents.py --list

# Show usage examples
python examples/agents/test_agents.py --usage

# Run all tests
python examples/agents/test_agents.py --all

# Quick smoke tests
python examples/agents/test_agents.py --quick

# Test specific example
python examples/agents/test_agents.py --example agent_simple

# Test with a specific model
python examples/agents/test_agents.py --example agent_assistant --model gpt-4o-mini
```

### Test Coverage

The test driver exercises the simple agent, assistant, planner, router, and document agent. The full run includes the document agent when the Marie API is reachable. Use `--list` to see the current cases or `--example agent_simple --test 0` to run the addition case.

## Configuration

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Credential for the model endpoint |
| `OPENAI_BASE_URL` | OpenAI-compatible API base URL. The examples also accept the older `OPENAI_API_URL` |
| `OPENAI_MODEL` | Default model ID when `--model` is omitted. The examples otherwise use `gpt-4o-mini` |
| `MARIE_API_URL` | Document processing API base, defaulting to `http://127.0.0.1:51000/api` |
| `MARIE_API_KEY` | Credential for the document processing API |
| `MARIE_QUEUE_ID` | Queue ID sent with document processing requests |
| `MARIE_VQA_EXECUTOR_URL` | Optional VQA executor endpoint for the vision document agent |

### Model selection

Use the served model ID and the API base expected by your endpoint.

```bash
OPENAI_BASE_URL=http://localhost:8000/v1 python examples/agents/agent_simple.py --model document-model --task "Add 5 and 3"
```

## Next Steps

- **[Tool Development](./tool-development.md)**: Create your own tools
- **[Agent patterns](./built-in-agents.md)**: Compare example workflows
- **[API Reference](./api-reference.md)**: Detailed API documentation
