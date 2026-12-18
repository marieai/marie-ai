# AIMock - Comprehensive AI Stack Mocking

A complete mock server for the entire AI stack, built on [AIMock by CopilotKit](https://github.com/CopilotKit/aimock).

## What It Mocks

| Component | Providers/Protocols |
|-----------|---------------------|
| **LLMs** | OpenAI, Claude, Gemini, Bedrock, Azure, Vertex AI, Ollama, Cohere (13 total) |
| **MCP** | Full JSON-RPC 2.0 protocol (tools, resources, prompts) |
| **A2A** | Agent-to-agent protocol with SSE streaming |
| **Vector DBs** | Pinecone, Qdrant, ChromaDB |
| **Services** | Web search (Tavily), reranking (Cohere), moderation |

## Quick Start

### Option 1: Fixture-Based Mocking (Simple, No Code)

```bash
# Start AIMock server with JSON fixtures
docker compose -f docker-compose.mock-llm.yml up -d

# Verify it's running
curl http://localhost:4010/health
```

### Option 2: Programmatic Mocking (Custom Logic)

```bash
# Start AIMock server with custom handlers
docker compose -f docker-compose.mock-llm-programmatic.yml up -d --build

# Verify health and an OpenAI-compatible request
curl http://localhost:4010/health
curl -X POST http://localhost:4010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"extract invoice data"}]}'

# Or run directly
cd aimock/programmatic
npm install
npm start
```

### Test an agent with MCP

Run the optional `aimock-mcp` service from the `marie-ai` repository root.
It serves a scripted model and a Streamable HTTP MCP server on Linux loopback.
It runs independently of the inference and admin ports on 4010 and 4011.

```bash
docker compose -f Dockerfiles/docker-compose.mock-llm-programmatic.yml up -d --build aimock-mcp
curl -f http://127.0.0.1:4013/health
.venv/bin/python examples/agents/executor_mcp_human_in_the_loop.py --aimock-url http://127.0.0.1:4013
```

The example asks the agent to classify `doc_12345`. Approve with `y` to call
`classify_document` and get the fixture invoice with 97% confidence. Decline
to exercise the denial path. Use synthetic inputs only.

The local `marie gateway-FILE` IDE profile permits private and loopback MCP
servers by default and logs a warning at startup. Other local launchers can
set `MARIE_MCP_ALLOW_PRIVATE_HOSTS=true` once for the gateway. This affects
all workspaces on that gateway. Leave it unset or false on shared deployments.

In **Settings → MCP Servers**, add **AIMock** with
`http://127.0.0.1:4013/mcp`, Streamable HTTP
and no authentication. Test the connection and discover tools. Registration
does not grant an agent permission to call a tool.

In the same workspace, create a **personal** agent and select
**AIMock · classify_document** from its tool library. Save the agent, start a
session and send `Classify document doc_12345.` Check the turn trace for a
successful tool call and a response reporting an invoice with 97% confidence.
The agent uses your selected model. Its host worker must be able to reach
the mock. The local Firecracker runner permits private hosts by default.
Set `MARIE_MCP_ALLOW_PRIVATE_HOSTS=false` on the worker and gateway to block them.
Changing the MCP destination or input schema requires reassigning the tool.

To change the port, set `AIMOCK_MCP_PORT` for Compose and update both URLs.
To stop the fixture, run
`docker compose -f Dockerfiles/docker-compose.mock-llm-programmatic.yml stop aimock-mcp`.

## Endpoints

Programmatic AIMock uses Linux host networking and binds to loopback by default;
only `docker-compose.mock-llm-programmatic.yml` is needed. The inference/admin
ports are `4010`/`4011`, configurable through `AIMOCK_PORT`/`AIMOCK_ADMIN_PORT`.
This supports the [local queued-dispatch stress suite](../../docs/docs/guides/llm-dispatcher-setup.md#use-direct-aimock-networking-for-the-local-stress-suite):
published bridge ports can turn a stopped inference listener into an ambiguous
read failure, which cannot qualify its pre-write refund check. Set `AIMOCK_HOST`
explicitly for clients that need another host interface; isolated bridge clients
must use a reachable host address rather than their own loopback.

| Endpoint | Description |
|----------|-------------|
| `http://localhost:4010/v1` | OpenAI-compatible API |
| `http://localhost:4010/anthropic` | Anthropic/Claude API |
| `http://localhost:4010/gemini` | Google Gemini API |
| `http://127.0.0.1:4013/mcp` | Agent MCP fixture (optional `aimock-mcp` service) |
| `http://127.0.0.1:4013/v1` | Scripted agent model (same service) |
| `http://localhost:4010/vector` | Vector DB APIs |
| `http://localhost:4010/metrics` | Prometheus metrics |

`/v1` is the OpenAI client base URL. A direct `GET /v1` returns a JSON 404; use `/health` or a provider endpoint such as `/v1/chat/completions` for checks.

## Usage Examples

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:4010/v1", api_key="mock-key")

response = client.chat.completions.create(
    model="gpt-4o", messages=[{"role": "user", "content": "extract invoice data"}]
)
print(response.choices[0].message.content)
```

### With LiteLLM

```python
import litellm

# Point to AIMock
litellm.api_base = "http://localhost:4010/v1"
litellm.api_key = "mock-key"

response = litellm.completion(
    model="openai/gpt-4o",
    messages=[{"role": "user", "content": "classify this document"}],
)
```

### Anthropic SDK

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:4010/anthropic", api_key="mock-key")

message = client.messages.create(
    model="claude-3-opus-20240229",
    messages=[{"role": "user", "content": "summarize this document"}],
)
```

### Streaming

```python
response = client.chat.completions.create(
    model="gpt-4o", messages=[{"role": "user", "content": "stream test"}], stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

## Configuration

### Main Config: `aimock/config/aimock.json`

```json
{
  "llm": {
    "fixtures": "/fixtures/llm",
    "providers": ["openai", "claude", "gemini"],
    "streaming": {
      "ttft": 50,        // Time to first token (ms)
      "tps": 50,         // Tokens per second
      "jitter": 10       // Randomness (ms)
    }
  },
  "mcp": {
    "tools": "/fixtures/mcp/tools.json",
    "resources": "/fixtures/mcp/resources.json"
  },
  "chaos": {
    "enabled": false,
    "errorRate": 0.0,    // Probability of 500 errors
    "malformedRate": 0.0 // Probability of malformed JSON
  }
}
```

## Fixture Format

### LLM Fixtures (`fixtures/llm/*.json`)

```json
[
  {
    "match": {
      "userMessage": "keyword to match"
    },
    "response": {
      "content": "Response text here",
      "model": "gpt-4o",
      "finishReason": "stop"
    },
    "opts": {
      "chunkSize": 10,    // For streaming
      "latency": 100      // Response delay (ms)
    }
  }
]
```

### Tool Call Response

```json
{
  "match": {
    "userMessage": "search documents"
  },
  "response": {
    "toolCalls": [{
      "id": "call_001",
      "type": "function",
      "function": {
        "name": "search_documents",
        "arguments": "{\"query\": \"invoice\", \"limit\": 10}"
      }
    }],
    "finishReason": "tool_calls"
  }
}
```

## Included Fixtures

### Document Processing (`document-processing.json`)
- `extract` - Invoice/document extraction
- `classify` - Document classification
- `summarize` - Document summarization
- `analyze` - Entity analysis
- `ocr` - OCR text extraction

### RAG Queries (`rag-queries.json`)
- `query` - Knowledge base Q&A
- `search` - Document search
- `find` - Document lookup
- `compare` - Document comparison

### General (`general.json`)
- `hello` - Greeting response
- `help` - Help documentation
- `test` - Test confirmation
- `json` - JSON response
- `error` - Error message
- `stream` - Streaming test

## Programmatic Custom Handlers

For dynamic responses based on request content, use the programmatic approach:

### LLM Message Handlers

```typescript
import { LLMock } from "@copilotkit/aimock";

const mock = new LLMock({ port: 4010 });

// Pattern-based handler with dynamic response
mock.onMessage(/extract.*invoice/i, async (message: string) => {
  const hasLineItems = message.toLowerCase().includes("line item");
  return {
    content: JSON.stringify({
      document_type: "invoice",
      extracted_fields: {
        invoice_number: "INV-" + Math.floor(Math.random() * 10000),
        ...(hasLineItems && { line_items: [...] }),
      },
      confidence: 0.95,
    }),
  };
});

// Simple static response
mock.onMessage(/classify/i, {
  content: JSON.stringify({ classification: "invoice", confidence: 0.97 }),
});

// Tool call response
mock.onMessage(/search.*documents/i, {
  content: null,
  tool_calls: [{
    id: "call_" + Date.now(),
    type: "function",
    function: {
      name: "search_documents",
      arguments: JSON.stringify({ query: "...", limit: 10 }),
    },
  }],
});

await mock.start();
```

### MCP Tool Handlers

```typescript
import { MCPMock } from "@copilotkit/aimock";

const mcp = new MCPMock({ port: 4011 });

// Dynamic tool execution
mcp.onToolCall("extract_document", async (args) => {
  const documentId = args.document_id || "unknown";
  return {
    content: [{
      type: "text",
      text: JSON.stringify({
        document_id: documentId,
        extracted_fields: { ... },
        confidence: 0.94,
      }),
    }],
  };
});

// Resource handler
mcp.onResourceRead("documents://recent", async () => {
  return {
    contents: [{
      uri: "documents://recent",
      mimeType: "application/json",
      text: JSON.stringify([...recentDocs]),
    }],
  };
});

await mcp.start();
```

### Vector Database Handlers

```typescript
import { VectorMock } from "@copilotkit/aimock";

const vector = new VectorMock({ port: 4012 });

// Custom semantic search
vector.onQuery("documents", async (query) => {
  const results = searchDocuments(query.vector, query.topK);
  return {
    matches: results.map(doc => ({
      id: doc.id,
      score: doc.relevance,
      metadata: { title: doc.title },
    })),
  };
});

// Stateful upsert
const store = new Map();
vector.onUpsert("documents", async (vectors) => {
  vectors.forEach(v => store.set(v.id, v));
  return { upsertedCount: vectors.length };
});

await vector.start();
```

### Running Programmatic Server

```bash
# Build and run with Docker
docker compose -f docker-compose.mock-llm-programmatic.yml up -d

# Or run directly for development
cd aimock/programmatic
npm install
npm run dev  # Watch mode
```

### Fault Profiles For Scheduler Stress

The programmatic server supports explicit fault profiles for gateway and scheduler testing:

- `normal` - deterministic successful responses
- `timeout` - every request sleeps for `AIMOCK_TIMEOUT_MS`
- `error` - every request returns a retryable provider-unavailable error
- `transient_error` - a bounded number of requests return provider-unavailable, then normal responses resume
- `terminal_error` - every request returns a non-retryable provider rejection
- `max_tokens` - every request returns a successful partial completion with `finish_reason: length`
- `repetition` - returns repetitive length-limited output until recovery sampling is applied
- `persistent_repetition` - returns repetitive length-limited output after recovery sampling
- `invalid_json` - every request succeeds with an invalid structured response
- `chaos` - randomized mix of slow, timeout, terminal-error, and normal responses

You can set the startup profile with environment variables:

```bash
export AIMOCK_FAULT_PROFILE=chaos
export AIMOCK_TIMEOUT_MS=180000
export AIMOCK_MAX_CONCURRENT_CALLS=4
export AIMOCK_PROCESSING_DELAY_MS=100
docker compose -f docker-compose.mock-llm-programmatic.yml up -d
```

Or change it at runtime through the admin endpoint:

```bash
curl http://localhost:4011/fault-profile

curl -X POST http://localhost:4011/fault-profile \
  -H 'Content-Type: application/json' \
  -d '{"profile":"timeout"}'

# Stop only the inference listener for five seconds. The admin listener remains
# available and the inference listener restarts automatically.
curl -X POST http://localhost:4011/fault-profile \
  -H 'Content-Type: application/json' \
  -d '{"profile":"normal","outageMs":5000}'

# Return three explicit 503 responses, then resume normal responses.
curl -X POST http://localhost:4011/fault-profile \
  -H 'Content-Type: application/json' \
  -d '{"profile":"transient_error","transientErrors":3}'

# Return valid but truncated Chat Completions responses.
curl -X POST http://localhost:4011/fault-profile \
  -H 'Content-Type: application/json' \
  -d '{"profile":"max_tokens"}'
```

Supported admin fields:

- `profile`
- `timeoutMs`
- `transientErrors`
- `outageMs` - stop the inference listener for 1 to 300000 milliseconds
- `chaosErrorRate`
- `chaosTimeoutRate`
- `chaosSlowRate`
- `chaosSlowMs`
- `maxConcurrentCalls` - shared provider call limit; `0` means unlimited
- `processingDelayMs` - deterministic delay added to every provider call
- `resetCounters` - reset the request counters returned by the admin endpoint

The admin response includes active, peak, and waiting call counts plus cumulative
capacity wait time. The dispatch stress suite records these values to verify that
direct and queued benchmarks used the same provider capacity.

The admin response includes `requestCount` and `requestsByProfile`. Stress tests
use these counters to detect unintended retries and duplicate inference calls.

### Watch queued requests in m3top

Use the programmatic AIMock server with the
[queued LLM handoff walkthrough](../../tools/stress/mock-llm-handoff.md) to run
`mock_llm_prepare -> annotator_llm -> mock_llm_reader` through the real dispatcher.
In m3top, open **LLM Dispatcher**, then **Requests**. This view samples live
requests; completed requests disappear. Fast mock responses can finish between
snapshots and never appear in the table.

Add a five-second delay before submitting work:

```bash
curl --fail -X POST http://127.0.0.1:4011/fault-profile \
  -H 'Content-Type: application/json' \
  -d '{"profile":"normal","processingDelayMs":5000}'
```

Submit another handoff test while watching Requests. This setting takes effect
without restarting AIMock and affects every provider call. After the test,
restore normal speed:

```bash
curl --fail -X POST http://127.0.0.1:4011/fault-profile \
  -H 'Content-Type: application/json' \
  -d '{"processingDelayMs":0}'
```

### Test concurrent queued requests

Concurrency depends on several independent limits:

| Layer | What limits concurrency |
| --- | --- |
| Scheduler / annotator | Available `annotator_llm` slots determine how many document jobs can enter the annotator together. |
| LLM dispatcher | The active routing policy's pool and global limits bound concurrent provider requests. |
| AIMock | `maxConcurrentCalls` limits provider calls; `0` means unlimited. |

The mock service config starts with one `annotator_llm` replica. With one-page
documents, each job produces one LLM request, so only one request runs at a time
even when `document-small` allows four. Other documents wait for the annotator
slot before reaching the LLM queue. Capacity belonging to other executor names
does not increase annotator capacity. Likewise, `dispatchers 1/1` counts live
dispatcher instances; it does not mean only one request can run.

To exercise four concurrent one-page requests:

1. Change the existing `annotator_llm` deployment's `replicas: 1` to `replicas: 4`
   in the mock server's loaded config, normally
   `/mnt/data/marie-ai/config/service/mock/marie-mock-scheduler-test.yml`, and
   restart the mock server. Confirm its gateway slot summary reports capacity 4.
2. Confirm the active dispatcher policy permits at least four requests globally
   and in `document-small`. Check `GET http://127.0.0.1:4011/fault-profile` and
   ensure AIMock's `maxConcurrentCalls` is `0` or at least `4`.
3. Enable the five-second delay above. Run the submission command in the handoff
   walkthrough with `--job-count 20 --submit-concurrency 4`. Ensure scheduler
   limits allow multiple active DAGs.
4. Watch the pool's in-flight count in m3top and AIMock's `activeCalls` and
   `peakConcurrentCalls` in the admin response. Restore the delay afterward.

A single annotator can also submit concurrent page requests for a multipage
document, subject to its batch concurrency and dispatcher limits.
`mini_batch_size: 1` alone does not force those page requests to run serially.

## Advanced Features

### Record & Replay

Capture real API responses and save as fixtures:

```bash
# Start in record mode
docker compose -f docker-compose.mock-llm.yml up -d
docker exec marie-aimock aimock --record --provider-openai https://api.openai.com

# Captured responses saved to /fixtures
```

### Chaos Testing

Enable failure injection:

```json
{
  "chaos": {
    "enabled": true,
    "errorRate": 0.1,      // 10% of requests return 500
    "malformedRate": 0.05, // 5% return malformed JSON
    "disconnectRate": 0.02 // 2% disconnect mid-stream
  }
}
```

### Prometheus Metrics

```bash
# Get metrics
curl http://localhost:4010/metrics

# Example metrics:
# aimock_requests_total{provider="openai"} 150
# aimock_latency_seconds{quantile="0.99"} 0.045
# aimock_fixture_matches_total{fixture="extract"} 42
```

## Integration with Marie Batch Queue

For testing the batch queue system:

```python
from marie.engine.batch_processor import BatchProcessor

# Configure to use AIMock
# Host-network/local process example:
#   api_base="http://127.0.0.1:4010/v1"
# Docker bridge-network example:
#   api_base="http://aimock:4010/v1"  # fixture-based mock service
processor = BatchProcessor(api_base="http://127.0.0.1:4010/v1", api_key="mock")

# Deterministic responses for testing
results = await processor.process_batch(
    [
        {"content": "extract invoice data"},
        {"content": "classify this document"},
    ]
)
```

## CI/CD Integration

### GitHub Actions

```yaml
services:
  aimock:
    image: ghcr.io/copilotkit/aimock:latest
    ports:
      - 4010:4010
    volumes:
      - ./fixtures:/fixtures

steps:
  - name: Run tests
    env:
      OPENAI_BASE_URL: http://localhost:4010/v1
      OPENAI_API_KEY: mock
    run: pytest tests/
```

### GitLab CI

```yaml
services:
  - name: ghcr.io/copilotkit/aimock:latest
    alias: aimock

test:
  variables:
    # If the CI service alias is "aimock", container-to-container traffic can use:
    OPENAI_BASE_URL: http://aimock:4010/v1
    # For host-network/local runs use:
    # OPENAI_BASE_URL: http://127.0.0.1:4010/v1
  script:
    - pytest tests/
```

## Directory Structure

```
aimock/
├── config/
│   └── aimock.json          # Main configuration
├── fixtures/                # Fixture-based mocking
│   ├── llm/
│   │   ├── document-processing.json
│   │   ├── rag-queries.json
│   │   └── general.json
│   ├── mcp/
│   │   ├── tools.json
│   │   ├── resources.json
│   │   └── prompts.json
│   ├── vector/
│   │   └── collections.json
│   └── a2a/
│       └── agents.json
└── programmatic/            # Programmatic mocking
    ├── package.json
    ├── server.ts            # Main server with LLM handlers
    ├── mcp-handlers.ts      # MCP tool/resource handlers
    ├── vector-handlers.ts   # Vector DB handlers
    └── Dockerfile
```

## Choosing Between Approaches

| Feature | Fixture-Based | Programmatic |
|---------|--------------|--------------|
| **Setup** | Just JSON files | Requires Node.js |
| **Responses** | Static, pattern-matched | Dynamic, computed |
| **State** | Stateless | Can be stateful |
| **Use Case** | CI/CD, simple tests | Complex workflows |
| **Maintenance** | Edit JSON | Edit TypeScript |

## Troubleshooting

**Server not starting:**
```bash
docker compose -f docker-compose.mock-llm.yml logs aimock
```

**Fixture not matching:**
- Check that input contains the match keyword (case-insensitive)
- First matching fixture wins
- Restart container after changing fixtures

**Streaming not working:**
- Ensure `stream=True` in request
- Check `chunkSize` in fixture opts

## Resources

- [AIMock Documentation](https://aimock.copilotkit.dev/)
- [GitHub Repository](https://github.com/CopilotKit/aimock)
- [CopilotKit](https://www.copilotkit.ai/)
