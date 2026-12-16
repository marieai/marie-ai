# LiteLLM development gateway

Use one OpenAI-compatible URL on this Linux host, `http://127.0.0.1:4000/v1`.
Use `marie-default` for Studio and AgentExecutor. [config.dev.yml](config.dev.yml)
selects the default upstream model. The initial route points to the loaded LM Studio
model at `http://127.0.0.1:4012/v1`.

## Start or verify the gateway

From the Marie-AI checkout, install the files in the development mount if
they are missing. Review any existing local config before replacing it.
The mounted copy is the one used by the commands below.

```bash
dir=/mnt/data/marie-ai/config/litellm
install -d "$dir"
install -m 644 config/litellm/{config.dev.yml,internal_auth.py,README.md} "$dir/"
install -m 755 config/litellm/{docker-run-litellm.sh,check-litellm.sh} "$dir/"
```

For the first launch, start the LM Studio model server and load the configured
model, then run the following commands. If `litellm` is running, only run the
check. It sends a short arithmetic question.

```bash
cd /mnt/data/marie-ai/config/litellm
./docker-run-litellm.sh
./check-litellm.sh
```

The launcher uses Docker host networking, binds to loopback, and runs
`ghcr.io/berriai/litellm:v1.108.3` with one worker. Port 4000 must be free.
The launcher supports `LITELLM_CONFIG_FILE`, `LITELLM_ENV_FILE`, `LITELLM_PORT`,
`LITELLM_WORKERS` and `LITELLM_CONTAINER_NAME`. It creates a private environment
file with a random master key on first launch. Keep it out of source control.
An existing environment file must supply `LITELLM_MASTER_KEY` unless the caller
provides it in the process environment.

Any local process can list models and request chat completions.
`EMPTY` is an SDK placeholder. Keep the master key out of Studio, agent
definitions and executor configs. Keep this service off externally accessible
reverse proxies. The loopback URL works for processes on this host and containers
using host networking. A bridge container has its own loopback.

## Inspect protected model information

The master key grants proxy administrator access. The local auth policy allows
GET requests for model listings, native LM Studio metadata and model group
information, plus POST requests for chat completions, without this credential.
Keep the gateway on loopback. Only grant trusted operators access to Docker.

This example runs inside the default container. It uses the key already
present in the process environment and prints only names and vision flags.

```bash
docker exec -i litellm python - <<'PY'
import json, os, urllib.request
req = urllib.request.Request("http://127.0.0.1:4000/v1/model/info")
req.add_header("Authorization", "Bearer " + os.environ["LITELLM_MASTER_KEY"])
with urllib.request.urlopen(req, timeout=10) as response:
    for row in json.load(response)["data"]:
        print(row["model_name"], "vision", row["model_info"].get("supports_vision"))
PY
```

## Switch Studio

1. In **Settings → AI → Connections**, click **Add connection**. Use name
   `LiteLLM`, provider **OpenAI**, base URL `http://127.0.0.1:4000/v1`,
   API key `EMPTY` and ownership **System**. Keep the LM Studio connection
   for rollback.
2. Click **Test connection**, then **Discover models**. Verify that
   `marie-default` and the `lmstudio/` models appear. Studio reads the
   gateway's `/model_group/info` for alias capabilities and `/api/v1/models`
   for native LM Studio capabilities and model details. These are optional,
   read-only requests on the same gateway. If metadata is unavailable, use
   **Edit capabilities** for a manual override. Refresh discovery to persist
   newly reported capabilities for the rest of Studio.
3. In **Settings → AI → Features**, open **Chat assistant and agent execution**.
   Click the `marie-default` row under LiteLLM, then **Save changes**.
   The Chat switches only control the available alternatives. Turn off
   direct models if chat should only offer the gateway.
4. To cover other features that inherit the system default, choose
   **LiteLLM** and **marie-default** under **Default model** and click
   **Save default**. Check any separate overrides, Playground and Prompt
   compare if you want to restrict those features too.
5. In existing chat sessions choose `marie-default` if a previous selection
   is remembered. Refresh models in the agent editor. Existing packages keep
   their saved model until saved again. A runtime with a restricted catalog
   must also allow the alias.

## Switch the standard AgentExecutor

In `/mnt/data/marie-ai/config/service/agent/marie-agent.yml`, change only
`executors[] → agent_executor → uses → with → backend_config`. Preserve
other settings and remove the old AIMock comment. Leave model selection to
Studio or the workflow.

```yaml
backend_config:
  base_url: http://127.0.0.1:4000/v1
  api_key: EMPTY
```

Restart that executor with your usual launcher and run a new test session.
For [local Firecracker](../../deploy/firecracker/README.md#run-a-saved-agent-on-a-single-user-development-host),
set `MARIE_LOCAL_FIRECRACKER_DIR` on the same worker. The relay uses the
executor's `backend_config.base_url` and the saved agent's model ID.

## Discover the local catalog

The `lmstudio/*` route and `litellm_settings.check_provider_endpoint: true`
let LiteLLM list the model IDs from the configured server. Studio sees one
entry per upstream ID plus `marie-default`. Run **Discover models** on the
LiteLLM connection after the upstream catalog changes. Compare both lists
if entries are missing.

```bash
curl -fsS http://127.0.0.1:4012/v1/models | jq -r '.data[].id'
curl -fsS http://127.0.0.1:4000/v1/models | jq -r '.data[].id'
```

The separate `*` route accepts raw model IDs from existing clients.
Only this fallback uses `discoverable: false` so the same models do not
appear twice. Hiding the only wildcard leaves just the explicit entries.
Without `check_provider_endpoint`, LiteLLM can list provider catalog entries
that the upstream does not serve.

LiteLLM strips the `lmstudio/` prefix and sends the remaining model ID to
the same local server. Use a model that the server can serve. Depending on
its settings, selecting another model can trigger a model load.

```bash
curl -fsS http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer EMPTY' \
  -d '{"model":"lmstudio/qwen/qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17 plus 25?"}],"max_tokens":512}'
```

The upstream list can include embedding models. This local gateway permits
chat completions and model discovery for ordinary clients. Use a chat model
for agents. The Firecracker relay still enforces its configured model ID.
[LiteLLM wildcard routing](https://docs.litellm.ai/docs/router/learn/names)
gives explicit names priority.

## Change upstream or roll back

Keep `model_name: marie-default` stable. Change `litellm_params.model` and
`api_base` in the mounted config. Keep capability flags consistent across
replicas. When changing the LM Studio server, update the native model list
target under `pass_through_endpoints` as well. Remove that route if the
new upstream does not expose the LM Studio API. If you have changed a single-file bind mount by replacing the file,
recreate the container to pick up the new file. Confirm no requests are active
before stopping it.

```bash
cd /mnt/data/marie-ai/config/litellm
docker stop litellm
docker rm litellm
./docker-run-litellm.sh
./check-litellm.sh
```

To undo the client switch, select the previous LM Studio model in Studio
and restore the direct executor URL with its previous credential. Restore
the previous Firecracker model name and port if changed. Restart only the
clients you changed.

## Marie LLM Dispatch

For a separately configured dispatch runtime, set `OPENAI_API_BASE` to the
reachable gateway URL and `OPENAI_API_KEY` to the appropriate client credential.
Marie Dispatch queues calls in Valkey and tracks liveness, in-flight requests,
retries and spans. LiteLLM owns provider selection, replicas and fallback.
This development launcher is independent of the production scripts and the
optional Compose deployment.
