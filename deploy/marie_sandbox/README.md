# Marie Sandbox

For [saved agents](#run-a-saved-agent-repository-package), keep the existing AgentExecutor configuration. For dedicated sandbox workers, set `uses.with.sandbox.release` to the name of an installed release. Each executor serves applications or plugins. A fresh environment belongs to the **attempt**, including retries. The worker controls its lifetime. The plugin daemon can serve multiple approved packages during that lifetime.

| Deployment | How the attempt starts | How it ends |
| --- | --- | --- |
| [Self-hosted Flow](flow-canary.yml) | A leaf acquires a Firecracker guest through the [node supervisor](../firecracker/README.md). An authenticated private descriptor carries the invocation. | The worker requests disposal. The supervisor reconciles its inventory even if the worker exits. |
| [AWS AgentCore](aws-canary.md) | The worker calls one runtime ARN using the attempt UUID as the session ID. | The worker issues StopRuntimeSession. Recovery tracks an uncertain stop until settlement. |
| [Google Compute Engine](gce/README.md) | The worker starts a VM from a pinned image and authenticates the guest over mutual TLS. | The adapter checks VM and disk ownership and confirms deletion. |

**Rollout status** — The implementations are available for isolated testing. No production release or cloud account is qualified by the included fixtures. The [Kubernetes Job](kubernetes/README.md) checks the slim image independently. Keep existing durable invoices on their [checkpoint and approval route](../firecracker/durable-suspension.md) in a separate routing domain.

## Scheduled attempt design and offline examples

A plugin attempt can run **several authorized plugins through one guest daemon**. For example, the controller can ask the extraction plugin for capabilities, call its extract action, then send a bounded result to a validation plugin. One attempt owns the guest, daemon, scheduler ticket, deadline and final result. The daemon checks the package digest and permitted actions for every call. Direct plugins share guest access and must be trusted with its data. Box-required plugins each have their own policy and workspace. Calling a plugin never grants it unrestricted access to another plugin.

A standalone application, including a Python script, agent or Wasm workload, can run through its installed application profile without a daemon. Each independent job or retry gets a new environment.

The [worker](../../marie/executor/agent/sandbox_worker.py) admits one job at a time. On the extraction deployment, `binary_child` selects the [guest handler](plugin_handler.py). Only that handler starts the daemon. It checks signed, organization-scoped actions and prebuilt packages. Callbacks are disabled. An application deployment uses its installed Box profiles directly.

### Configure a worker

For an application worker, select the installed workloads under `uses.with`. The Gateway establishes organization identity for each request. A worker can serve jobs from multiple organizations without a local organization list.

```yaml
sandbox:
  release: sandbox-canary
  workloads: [default, python, echo, wasm]
```

A release workload uses text output by default. On a VM worker, select a JSON object result for an installed workload in the deployment entry. For example, `workloads: [default, {workload: receipt-audit, output_format: json}]` keeps the default agent on text and lets the audit program emit one UTF-8 JSON object on stdout. Rebuild the guest and roll out the updated worker before selecting this format. An older guest rejects the structured invocation before launching the workload. The worker validates the object before passing its text to agent guardrails. The scheduler’s separate 256 KiB job-output limit applies when storing a response. An existing invoice review binding continues to use the JSON checkpoint contract. AgentCore application invocations use text.

For extraction, declare the packages once in the existing plugin list. The scheduled worker uses guest `binary_child` discovery. Direct execution requires an explicit choice. Other plugins use Box.

```yaml
sandbox:
  release: sandbox-canary
  timeout_seconds: 120
plugins:
  - package: marie/document-extraction
    actions: [capabilities, extract]
    policy: direct
  - package: marie/validator
    actions: [validate]
    policy: box
```

The [Flow](flow-canary.yml) needs only the extraction package in a mixed image. Add the validator as shown above when the image includes it and its Box policy. For an application-only build, use the [single worker](worker-deployment.yml). Each workload uses its own installed Box profile. The short plugin configuration supports one shared installed plugin Box policy. If the image has zero or several policy files, a Box plugin cannot start through this format. Existing expanded deployments with explicit per-package policies still work.

The `sandbox` block selects isolated execution. When upgrading an older expanded deployment, remove the `isolation` key. The worker reads the provider and installed release from the rest of that block.

Install the build output at `/etc/marie/sandbox/releases/<name>.json` on each worker serving that release. Distribute it read-only through the same trusted process as the Flow. The [builder](release.py) measures the image, workloads and plugin catalog. The YAML only selects allowed entries. Missing releases or artifacts stop startup. Keep the same release and access policy on all replicas of one deployment. Use a fresh name for every rollout and retain old releases during recovery.

| Setting | Default |
| --- | --- |
| Database | The worker's configured PostgreSQL job store. A separate credential reference remains available for an existing deployment. |
| Timeout | 60 seconds, adjustable up to 300 |
| Application text input and output | 64 KiB each |
| Application JSON object output | 1 MiB. Set a smaller `max_output_bytes` on the deployment to enforce it while reading stdout. |
| Extraction input and output | 8 MiB and 1 MiB |

### How a job reaches a worker

Configure the executor once in its Flow or Deployment. The Gateway needs ordinary credentials and discovery. Keep release files, plugin policy and cloud permissions on the workers. The scheduler needs no executor file paths.

1. The Gateway authenticates the caller. The scheduler stores the verified `organization_id` on each job and in job history, reserves a ticket and activates the attempt.
2. Discovery reports claim support per endpoint. The scheduler decides which jobs require claims on a shared endpoint. Dedicated workers still require claims for all scheduled work. An ordinary request cannot use a pool that mixes dedicated and ordinary workers on the same route.
3. The worker uses `job.organization_id` as the sole owner, validates the task or document reference and resolves the installed release. A job without a verified owner cannot run. A submission can queue before these checks. Only a successful claim permits a guest launch.
4. The first claim fixes the input and release for retries. A queued job that has never been claimed uses the release installed at first claim. A previously targeted job or a conversation turn cannot fall back to an ordinary worker.

The gateway prepares the deployment's desired state in etcd before sending a
direct request. A busy worker keeps its existing status and job ID. The worker
publishes `SERVING` while busy and `NOT_SERVING` when idle. The gateway confirms
admission only after the worker acknowledges the PostgreSQL claim. If status
publication fails, check the desired state, owner and epoch in
`/api/deployment-status` and check the job attempt before retrying.

The node supervisor reconciles local guests. Cloud replicas recover abandoned resources for their installed runtime and image across organizations, even before receiving work. Keep at least one matching replica running until cleanup finishes. If every replica stops, reconciliation resumes when a matching worker returns.

| Record | Purpose |
| --- | --- |
| `job.data` | Submitted input, including the task. Apply job retention and access controls to prompts. |
| `job.output` | Result needed by the workflow. An ordinary task can request `store_response: true`. A text conversation stores its answer in the transcript. A named-schema result also records `text` and `structured` in job output. |
| `job.sandbox` | Empty object at first targeting, then an input and release fingerprint at first claim, the winning attempt ID and any extraction handoff. NULL for ordinary jobs. |
| `job_attempt.metadata` | Target and claim for this dispatch. |
| `execution_resource` | Recovery handle per claimed attempt. Keep it until cleanup succeeds even if job history expires. |

### Saved agent tool review

Apply the scheduler bundle through [revision 135](../../config/psql/schema/135_agent_tool_review.sql) and deploy the matching Studio and worker versions. For a self-hosted single agent, select **Require approval** on a tool or **Review every tool call** in Composition. The latter also covers additions in Query Plans.

Configure the organization's [review and resume bindings](../firecracker/durable-suspension.md) for the job queue and runtime group. Assign an active reviewer. Route `ai.marie.job.suspended.v1` with `data.kind=agent_tool` to that review binding. Route both approval and rejection on `ai.marie.review.completed.v1` to its resume binding. Pass `$.data` unchanged. Restrict access to these events, review rows and checkpoints because the proposal includes full tool arguments.

A wait releases the guest and ticket. The deadline is the earlier of 24 hours and the job's hard SLA. Cancellation or expiry closes the outstanding review. The new attempt uses the admitted package and rechecks live grants before dispatch. The approval covers only the recorded call. Keep destination-side idempotency for external writes.

To pause new gated submissions, set `MARIE_AGENT_TOOL_REVIEW_ENABLED=false` on every admitting gateway and restart them. Leave the event routes, package store, scheduler and workers available to settle existing waits. Unset the flag to restore admission.

### Durable invoice review

Select `workloads: [default, invoice]` on a self-hosted release and set `input_roots: {invoice: /var/lib/marie/invoices}` to the worker’s document directory. Both workloads use the same worker and VM provider. A native Strands interrupt pauses the invoice job. A fresh guest receives the review decision and resumes under the same job ID. [Invoice deployment and review](../firecracker/durable-suspension.md)

### Run a saved Agent Repository package

Use your existing `agent_executor` and `/agent/execute` route. The [minimal deployment](repository-agent-deployment.yml) leaves out the `sandbox` block. One worker handles ordinary requests, chat, tools and scheduled saved agents. Explicit sandbox deployments remain restricted to their selected workloads.

The [repository worker configuration](repository-agent-deployment.yml) sends agent spans and runtime diagnostics to the local Collector on port 4317. Set `with.traces_exporter_host` and `with.traces_exporter_port` to the collector address reachable from the worker. Enable `with.tracing` on the worker even when the gateway already exports traces. Restart the worker after changing these settings.

For a new turn, open the session timeline in Studio. Each attempt has its own `agent.invoke` trace. Model calls, skill activations and tool dispatches share its trace ID, DAG, job and attempt. The full trace viewer requires platform access.

**Organization attribution.** The same runtime tracer captures the scheduler claim and validates the job workspace against the active runtime catalog. Without a matching workspace the trace has organization scope only. The [shared Collector](../../config/clickhouse/workspace-isolation/README.md#collector-only-ingestion) receives all spans on 4317 and forwards them to private Vector. Vector routes marked application spans to telemetry and diagnostics to platform_telemetry. Model messages and host tool inputs and results use OpenInference input and output attributes. Remove obsolete `MARIE_AGENT_TRACE_WRITER` settings from worker deployments. No separate agent tracing switch or writer file is needed.

Verify a new turn after restarting the worker. Session records remain available during exporter outages. Failed span batches can be lost and never fall back to diagnostics.

**Web Search.** Select a `web_search` call in the session turn trace or in Observability. Each span records the provider, result count, tool retries and any safe provider error. Two searches requested by the model are separate calls. MCP event-stream reconnects do not count as search retries. The Exa adapter currently makes one search attempt per call.

Only the submitting user can inspect the query and source links from a retained private session record. The session summary strips URL credentials, query strings and fragments from the link list. Authorized telemetry readers can also access captured model and tool content. Set `OPENINFERENCE_HIDE_INPUTS=true` to omit search queries from trace details or `OPENINFERENCE_HIDE_OUTPUTS=true` to omit links. Set `OPENINFERENCE_HIDE_LLM_TOOLS=true` to hide both. The Studio API also honors these settings when displaying retained details. These controls apply to trace inspection. They do not erase model history or prevent a reply from citing a source.

Provide the worker's scheduler PostgreSQL job store and match the gateway's `llm_queue.fabric_group_id` to the Studio Runtime Fabric group ID.

**Single-user development host.** From the Marie-AI checkout, run the [local Firecracker installer](../firecracker/README.md#run-a-saved-agent-on-a-single-user-development-host) once as the worker user.

```bash
.venv/bin/python -m deploy.firecracker.install_local /mnt/data/marie-ai/sandbox/local-repository-agent
```

Set `MARIE_LOCAL_FIRECRACKER_DIR` to that directory in the worker run configuration.
Set `uses.with.backend_config.base_url` to the loopback model gateway, for example
`http://127.0.0.1:4000/v1`. The relay requires a loopback endpoint that accepts
unauthenticated requests. Restart only AgentExecutor for a worker configuration change.

**Production host.** Install the application guest with the repository launcher, configure the [node supervisor](../firecracker/README.md#operate-the-supervisor) and run the worker and supervisor with the same stable system hostname. The worker reads `signed-application-guest.json` from `/etc/marie/sandbox/releases` or `MARIE_SANDBOX_RELEASE_DIR`. Leave `MARIE_LOCAL_FIRECRACKER_DIR` unset.

**Verify startup.** Find `AgentExecutor sandbox configured` in the worker INFO log. Check the mode, host, provider, profile, workloads, timeout and image digest prefix. Local Firecracker also reports the resolved directory, supervisor socket and model relay. Check registration separately in the gateway's `/api/deployment-nodes` response. Confirm that `agent_executor` lists `supports_claim: true` for `/agent/execute`. Check that an ordinary request and a saved agent session both complete.

**Follow a saved agent run.** Filter the AgentExecutor console by job ID and look for `[agent]`. Each attempt reports its agent ID, session history when applicable, selected model, tool and member counts, and Firecracker startup time. The local model relay logs each request and response. Tool calls and graph, swarm or specialist visits have their own start and finish lines. The final line reports elapsed time and any token counts the guest supplied. An HTTP 200 confirms one model response. Look for `Run completed` to confirm the worker finished the run.

If the run pauses, look for `Run waiting_for_review` and check the Review Queue. On failure, use `stage` and `error` to locate the problem. For example, `stage=model error=HTTPStatusError http_status=503` points to the inference endpoint. These lines omit prompts, responses, tool arguments and exception messages.

The worker checks the scheduler store and sandbox configuration before registration. If startup fails, inspect the worker log for the missing directory, release, inference URL or invalid asset. Saved packages never fall back to host execution. The installed workload contract selects the repository launcher. A job cannot select the guest image or enable other installed workloads.

Give the scheduler and each eligible worker read-only access to the same organization store Studio writes. Set `MARIE_AGENT_PACKAGE_ROOT` to that mount, or use `MARIE_DEFAULT_MOUNT` (default `/mnt/data/marie-ai`). Install Studio’s `marie_runtime.agent_package_access` and `marie_runtime.agent_package_sessions` views in the runtime database. The package supplies the saved model ID. The qualification image serves the model fixture over loopback inside the VM. The current Firecracker release has no external network interface or model credential bridge. A deployment that needs an external model requires the scoped egress broker described in the [Firecracker deployment notes](../firecracker/README.md).

Studio exposes one current package through the relative link `organizations/<organization-id>/00000000-0000-0000-0000-000000000000/agents/<agent-id>`. Main and draft workspaces see the same current package. The gateway scheduler reads `.agent-packages/<agent-id>/<manifest-sha256>/` in that organization directory during admission. AgentExecutor reads the same package before launching the guest. Reserve the all-zero organization for shared assets.

Studio stores the deployment wheel at `dist/<wheel.filename>` beside the package sources and includes that layout in ZIP downloads. The manifest records the wheel basename and digest. Older saved packages keep their wheel at the package root. Both services check the package root only when `dist/` is absent.

Before Studio starts saving wheels in `dist/`, restart **both the gateway and AgentExecutor** with the updated package reader. A gateway still running the old reader can reject admission with `FileNotFoundError` even when the wheel exists in `dist/`. If no job was admitted, choose **Retry same turn** after the restart. This directory change requires no guest image rebuild or data migration.

When Studio submits a DAG, the scheduler looks up its authorized organization agent and pins the manifest digest. A conversation uses the digest reserved on its Studio thread and checks the thread owner’s current access on every turn. Save can replace the active definition during a run. Retries and subsequent turns use the immutable directory recorded at admission. Retain those directories while jobs or sessions refer to them.

Install Studio’s `20261215_agent_packages_settings` migration to admit packages with model settings or a named output schema. At admission the scheduler checks the selected fabric’s enabled model and capabilities and saves `job.data.metadata.agent_model_selection` with the model ID, settings and output contract. Withdrawn settings prevent new admissions. A retry uses its pinned package.

A named schema requires a JSON object. The worker validates the model reply and the output of any guardrail that modifies it. Successful runs store the accepted reply in `job.output.text` and its parsed object in `job.output.structured`. Conversation runs also retain the accepted text in the transcript and checkpoint. A malformed reply fails before publication. For a guardrail block, a conversation records the guardrail notice and a workflow node requiring a structured result fails.

The worker and guest independently verify the manifest and wheel. Package frames have separate limits of 64 KiB for the manifest and 4 MiB for the wheel. The guest accepts only approved Python modules and checks their source digests before launching Python inside Box. A missing file, a digest mismatch, or an unsupported package contract fails the run. For saved Python 3.12 agents, choose tools in Studio under **Composition**. Under **Definition**, copy up to eight instruction-only skills from the Skill Library. Studio includes the instructions in the verified agent package. Adding or removing assignments requires a save and a new session. The Firecracker image stays the same. Scripts, files and tool grants from the library are excluded. The worker checks each requested tool against the organization’s live grants.

To try this in Studio, open **Agents → New Agent → Invoice review planner → Use example**. Save and start a session, then select **Try sample input** and send it. The example asks the agent to check available workflow nodes and their defaults. Inspect the skill activation and tool calls in the turn trace.

For named specialists, deploy the updated Studio generator, scheduler, worker and a rebuilt self-hosted Firecracker guest together. Give each saved member a call description. The scheduler pins the package digest and tool grants for every occurrence in `agent_member_bundle` and includes the bundle digest in the attempt input. Retain the referenced directories until all active and suspended jobs have finished.

The parent calls one specialist at a time. The worker selects each package from the admitted path, rechecks current access and sends a separate signed request to the same guest. Each visit runs in its own Box workspace. A parent can reopen its workspace when a child returns in the same attempt. Human review preserves the pending Strands snapshots across attempts. Scratch files disappear when the VM stops.

Set `MARIE_AGENT_SPECIALISTS_ENABLED=false` on the scheduler to block new specialist admissions while keeping standalone agents and previously admitted jobs available. Set it before upgrading a mixed fleet. Enable admission once all eligible workers and guests support delegation.

### Graphs and swarms

Deploy the matching Studio generator, gateway, worker, Marie agent wheel and rebuilt self-hosted guest. Apply current Studio migrations after updating Studio and the scheduler. The cleanup migration removes obsolete enrollment data. Set the fabric group's `metadata.agentAttemptSeconds` to the actual qualified worker deadline in whole seconds. The default is 60 and the maximum is 300. A worker also checks the requested swarm timeout against its own binding.

Users with execution permission and access to the agent can run single agents, graphs and swarms on enabled runtimes. No organization enrollment is required. Verify the assigned reviewer and event routes for agents that require human review. Retain the worker release, catalog and package files for admitted jobs, including those waiting for a decision.

The worker coordinates visits within a leased VM. Two independent graph branches can run concurrently in separate Boxes when neither needs tools, delegation, review or a return edge. Other visits run sequentially. Each occurrence receives its saved task and active predecessor evidence. Only inputs receive the graph request. A return invalidates the target and its descendants while retaining independent results. The root checks the designated answer against its output schema.

Swarm members can transfer to a different admitted peer. The entry counts as a visit. A paused tool resumes in the same visit, with the time spent waiting for a reviewer excluded from the active budgets. The attempt deadline still applies to the host and guest. View the recorded visit sequence, effective limits and stop reason in Runs or the DAG job detail. The worker records these facts in `agent_composition_run` on job and attempt metadata. Checkpoints also carry private execution state and stay subject to the existing suspension size limit.

Use two distinct outputs of Studio’s `agent:build` command to exercise real deliveries through a local scheduler and VM. Set the existing test ports `MARIE_SANDBOX_TEST_PG_PORT` and `MARIE_SUSPENSION_HA_ETCD_PORT` to disposable services, and `MARIE_SANDBOX_TEST_KVM` to the built sandbox-canary guest directory.

```bash
MARIE_TEST_BUILT_PACKAGES="/path/to/first/package:/path/to/second/package" \
    .venv/bin/python -m pytest -q -o asyncio_mode=auto tests/integration/agent/firecracker/test_repository_package.py
```

### Cancel a saved agent run

In Studio, open Agent Repository → Runs or select the agent job in the DAG inspector. Choose **Cancel run** and enter the reason. The gateway records the requester and reason in `marie_runtime.agent_run_cancellation`. The scheduler treats a cancelled workflow step as a failure and cancels pending steps. A result published before cancellation wins the race. The worker loses permission to publish when the attempt stops. Sandbox cleanup runs separately and can retry after a worker restart.

Install the runtime receipt table from [revision 134](../../config/psql/schema/134_agent_run_cancellation.sql) and grant `job:cancel` to the Runtime Fabric service connection. A user also needs that permission in Studio. [Configure the gateway service credential](../../docs/gateway-authentication.md#cancel-an-agent-run-from-studio)

### Scheduled agent conversations

Install the full scheduler bundle through [revision 142](../../config/psql/schema/142_agent_checkpoints.sql). It installs the shared conversation records in the same database as the scheduler. An independent client can run this flow with only the runtime and scheduler schemas.

| Runtime record | Purpose |
| --- | --- |
| `marie_runtime.agent_thread` | Organization, user, optional saved assistant, one pending turn and job, and the latest conversation snapshot as UTF-8 JSON in `agent_snapshot`. Removing the membership deletes the thread and its messages. Suspending the membership blocks access by the worker. |
| `marie_runtime.agent_message` | User prompt, guarded assistant reply or tool outcome. Replies and tool outcomes carry the user message ID as `turn_id`, plus job and attempt IDs. Tool rows store `tool_call_id`, `tool_name` and `tool_success`. Clients choose how to display these fields. |

1. Configure a Gateway credential for the authenticated organization. Include `agent_turn` if queue subscriptions are restricted. Use `agent_executor` with the installed `default` profile. Rebuild and qualify the slim image with the updated protocol and profile.
2. In one transaction, a trusted client verifies active membership, creates or reserves the authenticated user's thread and inserts an `agent_message` with role `user`. Use a fresh message UUID as `pending_turn_id` and leave `pending_job_id` null. On an existing thread, require the expected user, organization, active thread, prior pending IDs and absence of a live job. Compare both pending IDs when replacing a stale reservation.
3. Submit the ordinary Gateway job command with name, planner and reference type `agent_turn`. Use the reserved message UUID for `metadata.ref_id`, its exact content for `metadata.run_params.task` and the usual project and organization fields. The scheduler matches the user message, task, membership and verified organization before binding the job in the DAG transaction. Never clear a bound job on a lost submission acknowledgement.
4. Grant the scheduler message and membership reads plus pending job updates. The trusted worker needs membership and thread reads, thread updates and message inserts. Keep database credentials outside guests. Studio omits the snapshot from its API.

A scheduled turn takes its model from the thread’s saved assistant. Studio’s Chat Assistant setting and then its system AI default supply the model when the assistant has none. The scheduler stores that choice on each new job. The default workload sends the model ID to its configured inference endpoint. Standalone agent profiles can supply their own model when running independently of Studio.

The default workload and newly generated single-agent Studio packages use Strands `SnapshotSessionManager` for scheduled conversations. Each guest stages one thread in memory. The worker supplies the thread ID and restores the last completed snapshot from PostgreSQL. The winning attempt saves its snapshot, guarded reply and tool summaries in the same transaction as the job result. The guest has no database access. Graph and swarm sessions retain the scheduler's existing conversation and member handoff behavior.

The checkpoint carries messages, agent state, model state, sliding-window state and inactive interrupt state. The worker retains authority over previous messages. Instructions and tool grants come from the current authorized deployment. Pending tool decisions use the separate review checkpoint. Blocked or escalated replies leave the previous snapshot intact. When output guards rewrite a reply, the worker keeps the prior state and stores only the prompt and guarded reply for that turn.

The worker keeps at most 128 messages and 48 KiB, first removing complete older turns. It can omit large tool data and substitute placeholders for oversized prompts and replies. If state still exceeds the budget, publication fails and the previous snapshot remains available. The transcript retains the guarded reply and tool summaries. Tool arguments and results in the snapshot can reach the configured model on later turns. Size both sandbox limits for the full request and response.

For rollout, upgrade the scheduler and workers and rebuild the guest with the updated `marie-agent` package before generating new packages in Studio. Save an agent again and start a new session to pick up the new generated entry point. Existing packages retain their original entry point. Message-only snapshots are readable when the ownership and deployment binding still match. A guest image change can change that binding. Keep the original deployment available to finish existing sessions or start new ones on the updated deployment.

#### Optional checkpoint history

By default, only the latest snapshot is saved. To retain a bounded history, set `MARIE_AGENT_SESSION_CHECKPOINTS` on all agent workers to a count from 1 to 100 and grant them SELECT, INSERT and DELETE on `marie_runtime.agent_checkpoint`. The count includes the current completed turn. Successful publication prunes older snapshots for that thread. Setting the count to zero stops recording history. Prior copies remain until explicitly purged or the thread is deleted. Protect these records like the live snapshot.

A trusted operator can list retained turn IDs by thread in descending `sequence_id` order and call `marie_runtime.restore_agent_checkpoint(organization_id, user_id, thread_id, turn_id)` using the authenticated owner's identifiers. Grant EXECUTE only to the operator role with the requisite table privileges. The function returns true only for an idle, active thread with active membership and matching snapshot ownership. It changes the context used by the next turn. It leaves the transcript, tool side effects and completed jobs intact.

When upgrading a worker from the encrypted prototype, remove `checkpoint_key_env` from its sandbox configuration. Existing transcripts remain readable. To continue an encrypted prototype thread, convert its snapshot offline with the original key and deployment binding, or start a new thread. The worker preserves an unreadable snapshot.

Recovery starts at the last completed turn. A failed attempt may already have called an external tool. Use idempotency at the destination for writes. Keep workflows requiring mid-tool approval on the durable execution path.

### Cloud extraction workers

Use the complete `uses.with` fragment for [AWS](aws-plugin-canary.yml) or [Compute Engine](gce/plugin-canary.yml). Both examples declare one Box plugin. Install the matching release using the [AWS guide](aws-canary.md) or [GCE guide](gce/README.md). Keep the existing PostgreSQL job store and etcd discovery configuration. The job store must point to the scheduler database with permission to claim and publish attempts. Supply the authenticated organization through ingress and a stable S3 input URI and verified `asset_sha256` through the scheduled extraction job. Compute Engine transfers the staged bytes over mutual TLS. AWS uses versioned S3 staging.

### Route inventory for migration

| Registered route or caller | Current path | First migration |
| --- | --- | --- |
| `agent_executor://agent/execute` | [Task planner](../../marie/query_planner/agent_tools.py) and scheduled [agent executor](../../marie/executor/agent/agent_executor.py) | Keep the exact scheduled application route. Limit to declared profiles. Keep durable Firecracker invoices on their own deployment. |
| `extract_t://document/extract` | [Development Flow](../../config/service/marie-dev.yml) with TextExtractionExecutor and existing plugin declarations | Keep `uses.with.plugins` and the name `binary_child`. Move executable capability checks and installation inside the guest before enabling this route. |
| `extract_executor://document/extract` | [OCR](../../marie/query_planner/ocr_planner.py), [schema](../../marie/query_planner/schema_extract_planner.py) and [indexing](../../marie/query_planner/kb_indexing_planner.py) planners | Resolve the exact deployed name. The [sample Flow](../../config/service/extract/marie-extract-4.0.0.yml) currently selects a mock. Only a migrated real worker can process these jobs. |
| Direct extraction and aliases | [Executor tool](../../marie/executor/agent/tools/executor.py), [REST example](../../examples/agents/document_agent.py) and extraction mock endpoints | Keep on separate legacy routes. Submit through the scheduler before moving to isolated deployment. No direct RPC or alias can mint a claim. |

The Gateway derives `organization_id` from verified credentials or event registration. The scheduler reserves an etcd slot and persists the job and attempt. One worker verifies the route, attempt owner, lease, dispatch epoch, input and binding before allocation. The worker passes an attempt-scoped authorization to the guest. Extra packages do not consume additional scheduler tickets. A separately scheduled DAG child does.

### Run the contract checks from the repository root

```bash
.venv/bin/python -m pytest -q tests/unit/executor/agent/test_sandbox_bindings.py
(cd packages/marie-plugin-daemon && go test -count=1 ./internal/core/io_tunnel -run '^TestOnePoolServesMultiplePackages$' -v)
```

The Go check requires `uv` and Python 3.12. It tests the existing daemon pool directly with two synthetic Python plugins. Verify the output reports PASS for the named test. This component check bypasses HTTP authentication and does not exercise Box or scheduler admission.

## Test the slim image on your own cluster

Use the [Kubernetes Job example](kubernetes/README.md) for a fixed, offline Python workload inside Box on Linux AMD64 or ARM64 nodes. It uses the image below with a one-shot command. Review the Pod security requirements before running it. The table above describes the currently implemented worker adapters. The Job is a standalone image test.

## How Marie starts a request and AgentCore scales

Publish one container **image** to ECR and configure one AgentCore **Runtime** with that image. Marie sends every attempt to the same runtime ARN. Four simultaneous attempts have four distinct session IDs, so AWS runs four isolated copies of the image, each in its own session microVM. Calls to the same active session address the same microVM. Separate runtime deployments can also reference the same ECR image when they need distinct roles or configurations. [AWS container configuration](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_ContainerConfiguration.html) · [AWS microVM sessions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)

1. A client submits a published workflow to the Marie Gateway. A workflow author configures an executor node like the one below. The planner copies the node parameters into the scheduled job. The scheduler dispatches it to a Marie `AgentExecutor` when its dependencies are ready and an executor slot is free. The scheduler supplies the job ID, owner and run-attempt UUID.
2. The worker checks the lease and claims the attempt in PostgreSQL. Its deployment configuration selects the adapter. For AgentCore, the worker signs an `InvokeAgentRuntime` request with the runtime ARN, endpoint qualifier and `runtimeSessionId=str(run_attempt_id)`. The JSON body carries `workload`, `task` and the worker's `system_message`. The ARN identifies the deployed service. The UUID identifies this attempt's session. [Scheduled adapter](../../marie/executor/agent/sandbox_agentcore.py)
3. The first invocation with a new session ID causes AgentCore to assign a dedicated microVM and deliver the body to `POST /invocations`. The scheduled AWS entry point accepts one invocation per session and keeps health checks available. Concurrent invocations with different session IDs create independent sessions up to AWS service quotas. Calls using the same active ID address the existing session. [AWS session lifecycle](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html) · [Runtime quotas](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)
4. Marie Sandbox starts Box, runs the workload and returns `{"text":"..."}`. The adapter reads the result and calls `StopRuntimeSession` during cleanup, including after errors or cancellation. Marie records the job outcome. A scheduler retry has a new attempt UUID and starts a fresh session. The runtime's idle and lifetime limits reclaim a session if its worker disappears.

```python
from marie.query_planner.base import ExecutorEndpointQueryDefinition

node = ExecutorEndpointQueryDefinition(
    endpoint="agent_executor://agent/execute",
    params={"workload": "python", "task": "print(6 * 7)", "store_response": True},
)
```

For example, after publishing that workflow under the name `sandbox-demo`, a client using `marie-mcp` can submit it to the authenticated Gateway. Supply the project's API key and URL through the client's deployment configuration. The returned `job_id` tracks the DAG. It is separate from the attempt UUID the worker sends to AWS.

```python
from uuid import uuid4
from marie.mcp.server.clients.marie_client import MarieClient

async def submit_demo(project_id: str) -> str:
    async with MarieClient() as client:
        accepted = await client.submit_job(
            queue_name="sandbox-demo",
            metadata={"project_id": project_id, "ref_type": "demo", "ref_id": str(uuid4())},
        )
        return accepted["job_id"]
```

On dispatch the AWS adapter issues the equivalent of this SDK call. The deployment supplies `runtime_arn` and `qualifier`; Marie supplies the attempt identity and validated payload.

```python
response = client.invoke_agent_runtime(
    agentRuntimeArn=runtime_arn,
    qualifier=qualifier,
    runtimeSessionId=str(run_attempt_id),
    contentType="application/json",
    accept="application/json",
    payload=json.dumps({
        "workload": "python", "task": "print(6 * 7)", "system_message": system_message,
    }).encode(),
)
```

**The deployment names the worker once.** Discovery publishes that name and the worker address in etcd. The Gateway counts distinct routable addresses under the name and writes their combined capacity to etcd. By default, each address contributes capacity for one running attempt. A deployment using this default can omit the entire `slots_per_node` block. [Discovery registration](../../marie/serve/discovery/__init__.py) · [Marie slot calculation](../../marie/state/slot_capacity_manager.py)

Use four replicas for four in-flight attempts. Two shards with four replicas each give eight slots only when all eight worker addresses are independently dialable. Each Gateway distributor rotates the first worker it tries for a deployment. Overlapping jobs can share a discovery call to the same address while that call is running. Once it completes, the next job probes that address again, even if other workers are still responding.

The dispatcher skips a leaf that is unreachable during discovery, before any job input is sent. A busy leaf can return `BUSY_UNCLAIMED` before adoption. An explicit refusal ends dispatch only after the scheduler confirms that the target is still unclaimed. A new target gets a new epoch under the original ticket. After a claim or an uncertain delivery the Gateway must reconcile before retry. Drain before switching a deployment between delivery protocols.

## Configure the sandbox executor in YAML

Start with [the Flow](flow-canary.yml) for separate application and extraction pools, or [one standalone worker](worker-deployment.yml). Keep `replicas` and `shards` on the executor. The name supplies the route prefix. Leave the default one ticket per address. The node supervisor enforces local guest capacity until cleanup. Cloud providers enforce their own quotas. Pending cloud cleanup is tracked separately from etcd slots. There is no additional SQL quota pool.

The worker borrows the existing job-store pool. For local guests, the node and worker must agree on the hostname and the manifest digest. See [Firecracker setup](../firecracker/README.md). The host control socket is private to the node. No shared application process handles these requests.

Use a verified organization credential or registered event source. Supply a stable S3 `uri` and `asset_sha256` on the extraction child metadata. The worker verifies bounded bytes against the digest before sending a document. Only an explicit OCR request or a validated `not_extractable` response can select host OCR. The latter requires confirmed disposal. Storage keys include the attempt generation. The scheduler publishes only the winning reference. Reconcile unacknowledged downstream writes before repeating them.

## Qualify, drain and roll back

1. Pause new submissions and drain existing work before switching versions. If the prototype schema (128/129) was installed, finish or cancel old jobs, reconcile unconfirmed writes, close all old routes (`accepting=false`) and confirm guest cleanup. Stop old Gateways before applying the migration. Revision 130 refuses an open prototype route, outstanding isolated job, pending allocation or unreconciled write. It preserves old tables for review.
2. Apply the **full** scheduler schema or matching Helm bundle, including [130](../../config/psql/schema/130_execution_resource.sql), [132](../../config/psql/schema/132_agent_conversations.sql) and the history trigger. Reapply 130 when upgrading the earlier `job.execution` prototype. It moves the verified owner to `organization_id` and renames the remaining JSON to `sandbox`. Fresh installs declare organization ownership in [job](../../config/psql/schema/005_job.sql) and [job history](../../config/psql/schema/006_job_history.sql). For an older database, verify both columns and reconcile missing or conflicting owners before restarting. The bootstrap does not backfill owners from DAG events or suspensions. Older binaries that read `job.execution` require a coordinated database rollback. Remove the obsolete `sandbox_flows` setting from `job_scheduler_kwargs` before restarting. Remove `uses.with.sandbox.organizations` from older worker configurations. Keep access control at ingress.
3. Install the generated release on the workers. Test each provider in isolation with synthetic data, including failure, retry and teardown. Confirm the expected leaf addresses in etcd. Resume submissions after worker discovery and cleanup are healthy.
4. To roll back a configuration, pause submissions, drain, restore the previous qualified YAML and images together, then restart. Keep the original worker release and cloud permissions until all resources have settled. A retry pinned to an earlier release needs its original approved deployment or cancellation and fresh submission.

Pending resources include active guests. Investigate overdue cleanup and reconcile reserved writes with the destination before retrying. The extraction marker only covers that handoff. External tools need their own deduplication.

```sql
SELECT claim->'handle'->>'provider' AS provider, count(*) AS pending,
       min(first_failure) AS oldest_failure,
       count(*) FILTER (WHERE settlement_bound < now()) AS overdue
FROM marie_scheduler.execution_resource
WHERE cleanup = 'pending' GROUP BY 1;

SELECT id, sandbox->>'published' AS attempt
FROM marie_scheduler.job
WHERE sandbox->>'materialization' = 'reserved';
```

## Run one Marie worker in a Deployment

After installing the generated release and qualifying the route, start the one-replica Deployment with `marie deployment --uses deploy/marie_sandbox/worker-deployment.yml`. Register its reachable gRPC address with the existing Flow. A Deployment with one leaf contributes one ticket. Keep broker-triggered execution disabled until the event source persists and deduplicates each authorized delivery.

## Install workloads

Build the CPU runtime from the repository root with `docker build -t marie-sandbox -f deploy/marie_sandbox/Dockerfile .`. It packages Python 3.12, the local `marie-agent` and `marie-instrumentation` wheels, Box Core 0.4.1 and the Marie Wasmtime host. The agent environment uses the OpenAI extra from the `marie-agent` lockfile. The final image runs as the unprivileged Ubuntu user. The Marie Gateway, PostgreSQL scheduler, model servers and GPU executors run on their own deployments.

For AgentCore's default architecture, build with `docker buildx build --platform linux/arm64 --load -t marie-sandbox:arm64 -f deploy/marie_sandbox/Dockerfile .` on a native or emulation-capable builder. Check the local uncompressed size in bytes with `docker image inspect --format '{{.Size}}' marie-sandbox:arm64`. The project budget is under 1,000,000,000 bytes. AWS measures compressed image size and sets separate limits of 2 GB for V1 and 10 GB for V2. [AgentCore quotas](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)

| Workload | Task | Result |
| --- | --- | --- |
| `python` | Python source such as `print(sum(range(11)))` | `55` followed by a newline |
| `echo` | Any text | The JSON envelope received by a native executable |
| `default` | A text prompt | A Marie agent reply using its remote model and configured tools |
| `invoice` | A verified PDF or a saved review decision | A pending note proposal or the final text and publication receipts |
| `wasm` | A JSON string containing Marie node `input`, `env` and `ctx` | JSON containing the component's output items |

For `default`, the job supplies the model ID. Configure the inference URL and egress destination in `profiles/default/box.toml` and the matching host, port, and path in `policy.dw`. Bind `OPENAI_API_KEY` to the Box **service** through the deployment's secret store. The Box gateway injects the credential for the approved destination. The example host is a placeholder. The Python and echo workloads run offline.

### Run the standalone default profile with filesystem skills and remote executors

The default entry point imports `Agent` and `openai_model` from `marie.agent`. To enable filesystem skills, place the approved `<skill-name>/SKILL.md` directories under `profiles/default/skills/`. Set `MARIE_SKILLS_DIR = "{{profile_dir}}/skills"` in the profile's `[agent.env]` table and add `"{{profile_dir}}/skills"` to its filesystem read list. The Strands `AgentSkills` plugin advertises these skills to the model.

To enable an MCP gateway, set `MCP_SERVER_URL` in the same table and list the exact remote tool names in the space-separated `MCP_ALLOWED_TOOLS`. A configured gateway requires at least one name. For example, an AgentCore Gateway target named `marie` might publish `marie___get_job_status`. Use the names returned by the deployed gateway. Permit the specific gateway host and MCP path in Dogwood, including the HTTP methods its streamable HTTP transport uses. For a gateway using bearer authentication, bind its scoped token at the Box service and have Box inject it for that destination.

```toml
[egress.jobs]
destinations = ["gateway.example.org/mcp"]
secret.ref = "env://MARIE_GATEWAY_TOKEN"
secret.inject = "always"
```

This binding gives every invocation of the profile the same gateway identity. Scope it to one project's tools and data. A shared cross-project deployment needs authenticated caller identity propagated to the gateway. The current Box request carries the workload, task and system message.

For document processing, expose a submission tool accepting an authorized S3 object reference and returning a durable DAG ID. Expose a status tool for subsequent calls. A gateway target must enforce project ownership of the object and DAG and deduplicate retried submissions. The existing Marie MCP OCR tool uploads a server-local file, so an S3-reference submission tool needs a corresponding gateway operation. The scheduler and GPU executors own the job after acceptance. Return its ID within the Box attempt's timeout (60 seconds by default, configurable up to 300 seconds). An AgentCore microVM can live for eight hours, while each Marie attempt has its own shorter deadline. [Marie MCP client](../../packages/marie-mcp/src/marie/mcp/server/clients/marie_client.py) · [AgentCore Gateway targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-core-concepts.html) · [Box credential binding](https://strandsagents.com/docs/user-guide/box/guides/network-and-credentials/)

### Add a third-party workload

Install the binary or agent and its dependencies on the runtime host or in the image. Add `profiles/<workload>/box.toml` and an optional Dogwood policy. Use the existing profiles as examples. Keep the directory containing every profile, its policy and its executable deployment-owned. A job selects an installed name. Only names matching `[a-z][a-z0-9_-]{0,63}` are accepted.

The program reads one UTF-8 JSON object containing `task` and `system_message` on stdin and writes its nonempty text result to stdout. Each text field has a 64 KiB limit. A VM workload configured for JSON output writes a JSON object and uses the admitted JSON byte limit. A wrapper inside Box can translate that contract to a toolkit's native API. Set `box_dir = "{{run_dir}}/state"` and `agent.workspace = "{{run_dir}}/workspace"`. Use `{{profile_dir}}` for absolute paths to packaged code or policy. The runner substitutes deployment paths before launch. Grant filesystem access in the profile and brokered shell, HTTP, or MCP operations in Dogwood. [Box Core configuration](https://strandsagents.com/docs/user-guide/box/core/quickstart/) · [Box enforcement model](https://strandsagents.com/docs/user-guide/box/security/)

## Run a Marie Wasm node

The `wasm` workload starts Wasmtime inside Box and calls the existing `marie.wasm.daemon_runner` component host. The host links the `marie:node@1.0.0` WIT imports and enforces the manifest's permission preset. Box governs the Python host's filesystem and network access. The worker passes only component input. The deployment selects the compiled component and permissions in `marie-extension.yaml`.

The image packages the repository's compiled Rust HTTP node as `profiles/wasm/node.wasm`. Configure a service hostname and path in `profiles/wasm/policy.dw`. The example admits a GET to `https://api.example.org/health`. The `task` field contains the same JSON payload that the existing component host accepts. For example, construct scheduler parameters in Python with:

```python
import json

op_params = {
    "workload": "wasm",
    "task": json.dumps({
        "input": [],
        "env": json.dumps({"method": "GET", "url": "https://api.example.org/health"}),
        "ctx": {},
    }),
    "store_response": True,
}
```

Install another compiled Marie component as its own named profile with its own manifest and Box policy. A standalone WASI CLI program can also be registered using a native Wasmtime executable and its own stdin/stdout contract. [Marie component host](../../packages/marie-wasm/src/marie/wasm/daemon_runner.py) · [Wasmtime CLI](https://docs.wasmtime.dev/cli-options.html)

## Legacy application socket service

Skip this section for scheduled attempts. Drain and remove the legacy worker before installing the isolated Flow.

Install the three matching Box Core release binaries side by side, the packages from `requirements.txt` in a service virtualenv, and the profiles on a Linux host that supports Box user namespaces, seccomp, and mount setup. The Python profiles target Ubuntu 24.04 paths. On a fresh host, install the agent from the checkout using the same Python and lockfile as the Dockerfile.

```sh
python3.12 -m venv --copies /opt/agent
UV_PROJECT_ENVIRONMENT=/opt/agent uv sync --project packages/marie-agent \
    --python /usr/bin/python3.12 --locked --no-dev --no-editable --extra openai
/opt/agent/bin/python -m ensurepip
sh deploy/marie_sandbox/install-wasm-runtime.sh /opt/agent/bin/python packages/marie-wasm
```

The Wasm installer requires curl and xz and pairs the 51.0.0 Python bindings with the 51.0.1 native C API. Copy `packages/marie-wasm/nodes/compiled/http-request.wasm` to `profiles/wasm/node.wasm`.

Run the service under a dedicated unprivileged account. For systemd, set `RuntimeDirectory=marie-sandbox`, `RuntimeDirectoryMode=0750` and a group shared with the worker. Only trusted scheduler workers should have access to the socket directory. Direct calls to the socket bypass scheduler admission. Set `KillMode=control-group`, `MemoryMax`, `TasksMax`, `CPUQuota` and a size-limited private `/tmp` for all workloads on this host. `MARIE_SANDBOX_TIMEOUT` sets the wall-clock limit for each invocation. [Linux host requirements](https://strandsagents.com/docs/user-guide/box/reference/linux-requirements/)

From the repository root with the service environment active, start the server and verify a contained workload.

```sh
export MARIE_SANDBOX_BINARY=/opt/box/box
export MARIE_SANDBOX_PROFILES="$PWD/deploy/marie_sandbox/profiles"
uvicorn deploy.marie_sandbox.service:self_hosted_app --factory --workers 1 --uds /run/marie-sandbox/runtime.sock --no-access-log
```

```sh
curl --fail --unix-socket /run/marie-sandbox/runtime.sock http://localhost/invocations \
  -H 'Content-Type: application/json' \
  -d '{"workload":"python","task":"print(sum(range(11)))","system_message":"Run the task."}'
```

In the self-hosted container, mount the private socket directory writable by the service user (UID 1000) and override the image command with `/opt/runtime/bin/uvicorn marie_sandbox.service:self_hosted_app --factory --workers 1 --uds /run/marie-sandbox/runtime.sock --no-access-log`. One HTTP server handles concurrent invocations. The image's default command runs the single-workload AgentCore entry point.

The socket service supports direct application probes. Scheduled jobs enter through the worker configured with a release.

## Legacy application service on AgentCore

For the scheduled image and mixed handler use the [AWS canary runbook](aws-canary.md). The following instructions apply only to the legacy text adapter.

In an existing AgentCore CLI project, register a bring-your-own-code HTTP runtime with `agentcore add runtime --name MarieSandbox --language python`. For each release, use a fresh staging checkout so that removed workloads and skills drop out of the image. From the Marie repository root, stage the image's inputs under the CLI project's `app/MarieSandbox/` directory.

```bash
RUNTIME_DIR=/path/to/agentcore-project/app/MarieSandbox
rsync -rR --exclude='__pycache__' --exclude='.env*' --exclude='secrets' \
    --exclude='*.pem' --exclude='*.key' \
    deploy/marie_sandbox/{*.py,requirements.txt,install-wasm-runtime.sh,profiles} \
    packages/marie-agent/{pyproject.toml,README.md,uv.lock,src} \
    packages/marie-instrumentation/{pyproject.toml,README.md,src} \
    packages/marie-wasm/{pyproject.toml,README.md,src,nodes/compiled/http-request.wasm} \
    "$RUNTIME_DIR/"
cp deploy/marie_sandbox/{Dockerfile,Dockerfile.dockerignore} "$RUNTIME_DIR/"
```

Configure model and tool credentials and policies for that environment. Run `agentcore build` and `agentcore deploy` from the AgentCore project. The image serves `GET /ping` and `POST /invocations` on port 8080 and starts Box Core for each invocation. [AWS AgentCore CLI](https://github.com/aws/agentcore-cli) · [Runtime HTTP contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html)

After the runtime reaches `READY`, send a direct smoke invocation to check the deployed image and Box containment before dispatching a scheduled job. Expect a JSON text result containing `42`. This call exercises AWS directly. The normal workflow submission and claim run through Marie.

```sh
agentcore status
agentcore invoke --runtime MarieSandbox \
  --payload '{"workload":"python","task":"print(6 * 7)","system_message":"Run the task."}'
```

Set the Marie worker's `sandbox.runtime` to the deployed ARN and endpoint. Grant its AWS identity `bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession` on the intended runtime resources. Configure the runtime's idle timeout and maximum lifetime to reclaim sessions after worker loss. Use the worker's AWS credential provider chain.

```yaml
runtime:
  provider: agentcore
  runtime_arn: arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/Example-Abcde12345
  qualifier: DEFAULT
```

Scheduled adapters implement the [provider lifecycle](../../marie/executor/agent/sandbox_provider.py) with independently repeatable cleanup.

## Verify a worker

Use disposable PostgreSQL and etcd servers for the [claim and dispatch suite](../../tests/integration/scheduler/test_sandbox_dispatch.py). Set `MARIE_SANDBOX_TEST_PG_PORT`, `MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT` (with pgvector), and `MARIE_SUSPENSION_HA_ETCD_PORT`. Run the [jailed canary](../firecracker/README.md) on a KVM-capable test host.

```sh
.venv/bin/python -m pytest -q tests/integration/scheduler/test_sandbox*.py \
  tests/integration/agent/test_sandbox_{extraction,flow,rollout}.py
```

### Legacy application checks

Run `MARIE_SANDBOX_TEST_IMAGE=marie-sandbox:arm64 python -m pytest -q tests/integration/agent/test_sandbox_workloads.py -k image_budget` to enforce the sub-1 GB image budget before publishing. The budget check can inspect an image built for another architecture.

Run the adapter and process lifecycle tests with `python -m pytest -q tests/unit/executor/agent/test_sandbox.py`. To exercise scheduling, set `MARIE_SANDBOX_TEST_PG_PORT` to a disposable local PostgreSQL port that accepts the postgres test role, then run `python -m pytest -q tests/integration/agent/test_sandbox_execution.py`. This covers the private socket, duplicate claims, altered input, and lease revocation.

On a Linux worker with the four profiles installed, export `MARIE_SANDBOX_BINARY` and `MARIE_SANDBOX_PROFILES` and run `python -m pytest -q tests/integration/agent/test_sandbox_workloads.py`. This executes real Python, checks a denied file read, and calls the compiled Wasm node against a local HTTP fixture. The test copies the Wasm profile and binds it to the fixture for that invocation.

To also exercise a Marie agent calling a remote MCP tool, start the repository's [agent MCP fixture](../../Dockerfiles/aimock/programmatic/agent-mcp.mjs) with `node Dockerfiles/aimock/programmatic/agent-mcp.mjs` after installing its npm dependencies. Set `MARIE_SANDBOX_AIMOCK_URL=http://127.0.0.1:4010` when running the same tests. The model and tool server use fixture data and require no production credentials.
