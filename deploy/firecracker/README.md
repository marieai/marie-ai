# Firecracker for Marie Sandbox

Scheduled agents run the workload selected from the installed sandbox release. Firecracker starts a VM, carries the invocation to the guest and returns its result. The workload opens its own model connection. The self-hosted image has loopback networking. The canary bundles a synthetic model server inside the VM. [Marie Sandbox deployment](../marie_sandbox/README.md)

Use the `default` workload for text and conversations. The `invoice` workload adds PDF input and durable human review on the same worker. [Invoice review and resume](durable-suspension.md)

## Match saved agent skills

Studio includes skill names and descriptions in each newly saved package. Resave an older agent to enable automatic matching. AgentExecutor ranks only that agent's assigned skills before the first model request. A leading `/skill-name` selects an assigned skill directly. With no match or a tie, Strands can load instructions on demand. Skill instructions grant no tools.

The worker uses in-memory BM25 by default. For the optional Zvec full-text backend, install `zvec==0.9.0` in the worker environment and set `MARIE_SKILL_SEARCH=zvec` before starting the worker. This creates a temporary index per lookup. With up to eight assigned skills, the default avoids index setup. Both backends use only names and descriptions for indexing.

Build the guest with Python 3.12 available on the build host. The image includes precompiled runtime dependencies. Studio supplies the agent package and its assignments when the task runs. Restart the gateway and agent worker when updating the manifest and guest protocol. Start a fresh session after changing the guest image to avoid reusing a checkpoint bound to the previous image.

In Studio, select the agent event to inspect startup time and individual model calls when using the local relay. Select the skill event to inspect the selection method and score. BM25 scores measure relevance within the assigned set of skills.

## Give a saved agent web access

The worker handles two independent tools over the existing tool channel. Firecracker stays isolated. Python in the guest cannot make direct requests to websites.

1. Install scheduler SQL through revision 146 and run Studio database setup with the matching tool catalog. Rebuild the guest with the SDK that accepts tool assignments for Python factories. Restart the gateway and AgentExecutor after updating their code and configuration.
2. In **Agents → Tool Library**, check that **Web Search** and **Web Fetch** are enabled. In **Infrastructure → Runtime Fabric → Default → Sandbox**, publish only the tools you want available on that runtime and save. These switches apply across organizations using the runtime. Neither tool is published by default on a new runtime.
3. In **Agent Repository**, edit the agent. Open **Composition → Library → Tools → Web & API**, add the tools, choose whether calls need approval, then save and start a new session. A Python factory must pass the supplied tools to a single Strands agent with `Agent(model=model, tools=tools)`. Remove any local tool registered under the same name before deploying.
4. Ask the agent to search for the Strands SDK documentation, read a public HTTPS documentation page and cite the URL. Verify both calls in the turn trace.

**Web Search** sends up to 512 characters to [Exa MCP](https://exa.ai/docs/get-started/exa-mcp) and returns up to five titles, links and excerpts. It never follows the links. Keyless access is rate limited. For authenticated usage, supply `EXA_API_KEY` to AgentExecutor through the worker environment. The credential stays on the worker.

**Web Fetch** sends a GET to a public HTTPS hostname on port 443. Each redirect (up to three) goes through the same destination checks. It rejects IP literals, URL credentials and non-public addresses. It reads up to 512 KiB of uncompressed HTML, text, Markdown or JSON and returns up to 10,000 characters. Each web call has a 15-second budget.

Keep secrets, personal data and private document content out of queries and URLs. Treat returned content as untrusted. Restrict worker egress at the network boundary, including internal services on publicly routed addresses. Use per-call review when requests need inspection.

If a tool is unavailable, check the catalog, runtime selection and assignment separately. A tunnel 403 from a package-local HTTP client means the request still came from the guest. A provider error on a managed call warrants checking worker HTTPS access and provider usage limits.

## Operate the supervisor

Use the [host configuration](../../infrastructure/firecracker/README.md) for the runtime and state directories. Provision Linux KVM, a cgroup-v2 subtree with cpu, memory and pids enabled, a root-owned private state directory and a protected Unix socket directory accessible to the worker group. Reserve a distinct non-root UID/GID per VM slot. See the [Firecracker jailer](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/jailer.md) and [production host setup](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/prod-host-setup.md).

Configure the service manager with the following settings.

| Variable | Value |
| --- | --- |
| `MARIE_FIRECRACKER_SUPERVISOR` | `/run/marie/sandbox.sock` |
| `MARIE_FIRECRACKER_PROFILE_DIR` | Absolute path to the installed guest assets |
| `MARIE_FIRECRACKER_PROFILE` | Optional SHA-256 pin for `profile.json`. |
| `MARIE_FIRECRACKER_DSN` | Scheduler database connection from the service credential store |
| `MARIE_FIRECRACKER_SCHEMA` | Scheduler schema, default `marie_scheduler` |

The service account needs database read access to `job` and `job_attempt` and permission to update `job_attempt.metadata`. Run the supervisor as root on the execution host.

```bash
python -m deploy.firecracker.service \
  --state /var/lib/marie-firecracker \
  --worker-uid 1001 --worker-gid 1001 \
  --base-uid 30000 --base-gid 30000 \
  --capacity 2 --cgroup-parent marie-firecracker
```

## Build a scheduled sandbox guest

Use a dedicated node supervisor and a separate persistent inventory for scheduled guests. Build the application or mixed linux/amd64 target in [Marie Sandbox](../marie_sandbox/README.md) and use the backend Python environment. Pass an approved local Docker tag or a pinned registry reference. The builder resolves a local tag once before export.

```bash
deploy/firecracker/build-image.sh /tmp/marie-sandbox-assets --sandbox marie-sandbox:amd64 signed-application-guest
```

The release name `signed-application-guest` stays the same for existing deployments.
The image needs no signing step. Plugin grants have their own verification.
For mixed images, provide the grant signer's base64 raw Ed25519 **public** key
in `MARIE_SANDBOX_PLUGIN_VERIFY_KEY` at build time. The private key stays on the
authorized worker. The resulting guest has no external network interface. It
can run local workloads and guest-local plugins. Production profiles requiring
remote model access remain disabled until a scoped egress broker is available.

Install the generated `profile.json`, `kernel`, `rootfs`, `firecracker` and `jailer` in the supervisor's root-owned asset directory. The supervisor checks each file against the manifest and keeps a private copy for the lifetime of the deployment. If configured, `MARIE_FIRECRACKER_PROFILE` must match the manifest's SHA-256 digest. The deployment process controls which artifacts are trusted. Checksums cannot identify the builder.

Deploy `/tmp/marie-sandbox-assets/releases/signed-application-guest.json` read-only at `/etc/marie/sandbox/releases/signed-application-guest.json` on each worker. The standard AgentExecutor picks up saved agent support from that release automatically. The [dedicated application deployment](../marie_sandbox/worker-deployment.yml) selects other workloads explicitly. Keep the release file under deployment control.

Set the service's `MARIE_FIRECRACKER_SUPERVISOR` to `/run/marie/sandbox.sock`.
The worker and supervisor use the system hostname for claim ownership and recovery.
Give them the same stable hostname on each node, unique across nodes.
Grant the supervisor access to revalidate the scheduler's existing
attempt and allocation, including the row locks taken by `SandboxStore`.

The supervisor verifies peer UID and the committed claim, attaches a private
read-only boot drive and passes one connected vsock descriptor. Each peer
proves possession of a fresh key bound to the full deployment decision and
attempt. The guest verifies the installed handler before accepting input.
The drive contains no task or document. Connection loss, revocation or the
absolute deadline ends the jail. A failed reaper leaves a slot quarantined.
Keep the inventory across restarts, drain admission before changing profiles
and leave cleanup active until all pending allocations have receipts.

### Run a saved agent on a single-user development host

Use the `local-repository-agent` build profile only for trusted local testing.
It runs one Firecracker VM under the worker's Unix account without the production
jailer. The guest still runs generated code in Strands Box. The worker verifies
the manifest and asset hashes and checks the scheduler claim before launch.
Keep the jailed supervisor for production and shared hosts.

From the Marie-AI checkout, run the installer once as the worker user. It needs
the project virtual environment, Docker, curl and mksquashfs (squashfs-tools).
The worker needs access to /dev/kvm.

```bash
.venv/bin/python -m deploy.firecracker.install_local /mnt/data/marie-ai/sandbox/local-repository-agent
```

The installer builds the sandbox image, downloads the pinned Firecracker
binaries and kernel, and verifies the guest before installing it. Running it
again verifies the existing installation without rebuilding it.

Set this in the **AgentExecutor** IDE run configuration and start the worker.

```text
MARIE_LOCAL_FIRECRACKER_DIR=/mnt/data/marie-ai/sandbox/local-repository-agent
```

If the variable is already exported in your shell, omit the path argument.
Use a dedicated directory owned by the worker. The installer creates it with
mode `0700` and keeps the guest assets under `assets/`.

### Troubleshoot a missing local release

Run the installer command printed by AgentExecutor. Use the same absolute
path in the IDE and leave `MARIE_SANDBOX_RELEASE_DIR` unset. Restart only
AgentExecutor. The worker checks the release and guest before registration.

The installer leaves a damaged or incomplete installation intact. For a new
build, choose a fresh directory and update the worker setting after the build
succeeds. Keep the original directory until all attempts have finished.

### Configure local inference

The relay uses the same `backend_config.base_url` as the ordinary executor.
Point it to an OpenAI-compatible HTTP loopback endpoint such as
`http://127.0.0.1:4000/v1`. The local endpoint must accept requests without
a credential. The worker forwards the model ID from each admitted package
unchanged. The guest cannot change it or choose its own host.

On the shared AgentExecutor, set `backend_config.timeout_seconds` to allow
enough time for the whole saved-agent turn, including model requests and
tool calls. The default is 60 seconds and the maximum is 300 seconds.
Restart the worker after changing this setting.

In Studio, choose the default model under **Settings → AI → Features → Chat assistant and agent execution**.
Save the agent to pick up a changed model. A gateway alias can stay the same
when its upstream deployment changes.

Keep the existing [AgentExecutor](../marie_sandbox/repository-agent-deployment.yml)
and its scheduler job store. With `MARIE_LOCAL_FIRECRACKER_DIR` set, the worker
loads `local-repository-agent.json` from the release directory and verifies the
manifest and guest asset hashes at startup. Without a local directory or an installed
production release, startup fails before the worker registers. Leave `uses.with.sandbox` unset to keep
chat, tools and ordinary workflow calls on the same worker. See the
[discovery checks](../marie_sandbox/README.md#run-a-saved-agent-repository-package).

The worker hosts a private supervisor at `control.sock`. The guest relays bounded
non-streaming requests over its authenticated VM channel. The host forwards requests only to the configured chat completions endpoint.
For graphs and swarms the host selects the model from each admitted member package.
The local relay serves one member at a time, including independent graph branches.
Each user turn has one scheduler job. Inspect member visits, skill matches, model
calls and tool calls under that job's trace. Swarm transfers appear on the
sending member. The session owner can inspect recent member inputs, outputs and
host tool results while they fit in the private checkpoint. The worker omits
conversation history from member details and strips inspection records before
restoring model context. Shared spans contain identifiers and timings only.

### Run a disposable canary

The reserved `sandbox-canary` build profile adds loopback-only synthetic
HTTP and model endpoints. Never promote that image to a production route.
Install `releases/sandbox-canary.json` for [the Flow](../marie_sandbox/flow-canary.yml). The extraction pool requires the mixed image with the document extraction plugin. The application-only build below tests the four application profiles.

```bash
deploy/firecracker/build-image.sh /tmp/marie-canary --sandbox marie-sandbox:amd64 sandbox-canary
MARIE_SANDBOX_TEST_KVM=/tmp/marie-canary .venv/bin/python -m pytest -q tests/integration/agent/firecracker/test_scheduled_apps.py
```

Set `MARIE_TEST_WORKER_KERNEL` to a readable Linux kernel matching the host
modules to exercise the jailer inside a disposable nested KVM worker. Without
that setting the test boots Firecracker directly. Both modes require KVM and
exercise a local build. The node service checks the manifest and asset hashes
before admission.

For the integrated claim test, also set `MARIE_SANDBOX_TEST_PG_PORT` and
`MARIE_SUSPENSION_HA_ETCD_PORT` to disposable local instances. Run
`.venv/bin/python -m pytest -q tests/integration/agent/firecracker/test_claimed_sandbox.py`.
This test checks the guest assets, creates four or eight
loopback workers and verifies one claim, one result and one confirmed disposal.
Its scheduler callbacks and route membership are test fixtures. Qualify the
deployed Flow and Gateway failover separately before enabling admission.

## Enable Python and file downloads for private agent sessions

Apply runtime schema revisions 149 and 150 and the Studio session tool seed. Build the repository agent guest from this checkout. The standard image supports Python. For document production, layer the matching shared skill directories, Python packages and LibreOffice onto the local sandbox base.

```bash
docker build --build-context skills=../marie-studio/seeds/skills \
  -f deploy/marie_sandbox/Dockerfile.skills -t marie-sandbox:skills deploy/marie_sandbox/profiles/python
deploy/firecracker/build-image.sh "$NEW_RELEASE/assets" --sandbox marie-sandbox:skills local-repository-agent
.venv/bin/python -m deploy.firecracker.install_local "$NEW_RELEASE"
```

Use a fresh, absolute directory owned by the worker with mode 0700 for `NEW_RELEASE`. Keep the previous release available for rollback. Drain active attempts, set `MARIE_LOCAL_FIRECRACKER_DIR` to the verified directory and start the shared worker. With S3 configured in both the Flow and executor, set `JINA_MP_START_METHOD=spawn` to avoid inheriting the parent storage registry. Check the image digest in the startup log and verify claim support on `/agent/execute`.

Enable `execute_python` and `publish_artifact` in the selected runtime's `agentSystemTools`. Assign them explicitly to a trusted single agent, save and open a new session. The workspace belongs to one attempt. A retry or review that requires another VM discards scratch files. Store durable results by publishing them with the completed reply. A later call can request a previous attachment in the same thread by passing its ID as `input_id`. No shell or external storage account is required.

Limit Python calls to 30 seconds with under 8 KiB of printed output. Allow up to four nonempty files of 4 MiB each per turn. The guest rejects links and directory paths. The host checks ownership and file integrity. Review generated content independently before use. Reply guardrails do not scan binary attachments.

### Skill resource folders

Use the same S3 bucket and endpoint for the agent worker and Studio. Rebuild the guest and restart the worker after updating the tool channel. For a private turn with a pinned skill and explicit `/brand-guidelines branding/customer/` request, the host checks the active organization membership and pending job. The first authorized Python call receives a read-only snapshot of the selected folder at `SKILL_RESOURCES`. The root only includes immediate files. A selected subdirectory includes its descendants. The host caps input at 64 files, 4 MiB each and 16 MiB total. The guest has no S3 credentials. Use the existing artifact tool to return generated files.
