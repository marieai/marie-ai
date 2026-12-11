# Firecracker execution for scheduled agents

A deployment can run `agent_executor://agent/execute` in a fresh x86_64 microVM for every scheduler attempt. The guest runs the native Strands agent. Its only model connection is a private virtio-vsock channel to the executor, which calls the signed profile’s fixed OpenAI-compatible endpoint. The generic image handles one text prompt, one completion, and the existing agent response document. It uses the ordinary scheduler job and attempt tables.

## Build and sign the text image

Build on x86_64 Linux with Docker, uv, curl, tar, unzip, sha256sum, and squashfs-tools. Supply an empty output directory.

```bash
deploy/firecracker/build-image.sh /tmp/marie-text-assets
```

The build verifies Firecracker and jailer 1.18.0 and kernel 6.1.188, pulls the pinned Python 3.12 runtime and installs the locked standalone Marie wheels and Strands 1.69.0. The VM has one vCPU, 512 MiB of RAM, a read-only root filesystem, 8 MiB of temporary storage and a 16 MiB work directory.

Create `profile.json` with the following fields. Use the corresponding values from the build’s `SHA256SUMS` for the four asset digests. Set `model_url` to the deployment’s complete chat-completions URL. The verifier accepts HTTPS and loopback HTTP.

```json
{
  "model": "deployment-model-name",
  "model_url": "https://model.example.org/v1/chat/completions",
  "sdk_version": "1.69.0",
  "firecracker_sha256": "<sha256 of firecracker>",
  "jailer_sha256": "<sha256 of jailer>",
  "kernel_sha256": "<sha256 of kernel>",
  "rootfs_sha256": "<sha256 of rootfs>"
}
```

Have the deployment signer sign the exact manifest bytes using Ed25519. Store the detached signature as standard base64 in `profile.sig`. Distribute the expected lowercase SHA-256 of `profile.json` and base64 raw 32-byte public key through the deployment’s trusted configuration. Install the four assets and two profile files in a root-owned directory. The supervisor verifies the digests and signature and pins the verified bytes in its private state directory. The worker needs read access to the manifest and signature.

## Configure the deployment

Select the backend when registering `agent_executor` in the existing flow. The ordinary registration runs locally. Add the `with.firecracker` block below to run the same scheduled tasks in microVMs. Use one registration mode across all replicas. The isolated registration advertises `/agent/execute` and the framework’s `/status` and `_jina_dry_run_` health probes.

```yaml
executors:
  - name: agent_executor
    uses:
      jtype: AgentExecutor
      py_modules:
        - marie.executor.agent.agent_executor
      with:
        system_message: "You are a helpful assistant."
        firecracker:
          supervisor_socket: /run/marie-firecracker/control
          profile_dir: /opt/marie/firecracker-profile
          profile_digest: ${{ ENV.MARIE_FIRECRACKER_PROFILE }}
          profile_public_key: ${{ ENV.MARIE_FIRECRACKER_PROFILE_PUBLIC_KEY }}
          timeout_seconds: 60
          max_tokens: 2048
```

The worker can obtain its model credential from `OPENAI_API_KEY` or deployment `backend_config.api_key`. For a task, use a query-plan executor node with endpoint `agent_executor://agent/execute` and `params: {task: "List the weekdays in order."}`. The mapper stores that text in `metadata.op_params.task`. The gateway supplies the job, scheduler owner and attempt identity. Isolation settings, credentials and provider URLs belong to deployment configuration.

The generic image accepts up to 64 KiB of UTF-8 task text and an optional deployment system message of the same maximum size. Its signed model must return a text completion. The host runs configured before/after guardrails and returns the normal status, text and execution metrics. Use this profile for standalone text tasks. Images, file inputs, tools, skills, memory and structured output require capabilities outside this profile. Startup rejects incompatible local tools, explicit skill routing, model overrides and dynamic batching. Each scheduled text task owns one guest.

## Operate the supervisor

Use the [host configuration](../../infrastructure/firecracker/README.md) for the runtime and state directories. Provision Linux KVM, a cgroup-v2 subtree with cpu, memory and pids enabled, a root-owned private state directory and a protected Unix socket directory accessible to the worker group. Reserve a distinct non-root UID/GID per VM slot. See the [Firecracker jailer](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/jailer.md) and [production host setup](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/prod-host-setup.md).

Configure the service manager with the following settings.

| Variable | Value |
| --- | --- |
| `MARIE_FIRECRACKER_SUPERVISOR` | Absolute worker socket path |
| `MARIE_FIRECRACKER_PROFILE_DIR` | Absolute path to the signed assets |
| `MARIE_FIRECRACKER_PROFILE` | Trusted manifest SHA-256 |
| `MARIE_FIRECRACKER_PROFILE_PUBLIC_KEY` | Trusted base64 raw Ed25519 public key |
| `MARIE_FIRECRACKER_NODE` | Stable unique execution-node identity |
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

The supervisor authenticates the worker by Unix peer UID. It checks the SHA-256 of the submitted text against the stored task and atomically claims the active job attempt in PostgreSQL, recording the node and signed profile in its audit metadata. Duplicate deliveries lose this claim, including on another node. A new scheduler attempt has its own claim. The supervisor rechecks authority after boot and during the turn, passes a connected descriptor to the worker and reaps the jailed VMM when the lease ends. A watchdog enforces the deadline and handles supervisor loss. Keep the local inventory on persistent storage so startup reconciliation can reap interrupted allocations.

A saturated supervisor, invalid lease or unavailable VM fails the attempt. Scheduler retries use the same ordinary endpoint and execute with the backend currently registered for that deployment. A job queued before the Firecracker registration can run through it with an active attempt and the supported text task.

## Verify the deployment

The route tests run the same scheduled prompt through the local and isolated executor registrations. They use the real gateway distributor with an in-process streamer adapter, native Strands, an OS socketpair, supervisor descriptor passing and fixture model responses. Setting `MARIE_FIRECRACKER_ASSETS` also runs this comparison against a cold-booted guest. Supply `MARIE_FIRECRACKER_TEST_PG_PORT` for the disposable PostgreSQL claim/replay test.

```bash
python -m pytest -q tests/unit/executor/agent/test_firecracker_execute.py tests/integration/agent/firecracker/test_execution_backend.py
MARIE_FIRECRACKER_ASSETS=/tmp/marie-text-assets \
  python -m pytest -q tests/integration/agent/firecracker/test_kvm.py -k 'not invoice'
```

Direct KVM tests require read/write access to `/dev/kvm`. They cold-boot the image, exercise native model traffic and check teardown. Release qualification on the intended host also includes the privileged supervisor, signed production assets, delegated cgroup, real model endpoint and normal scheduler dispatch.

For reviewed tool calls on the same job across fresh VMs, use the signed invoice
capability and [durable suspension guide](durable-suspension.md). The earlier
[invoice workflow guide](invoice-workflow.md) documents the separate producer and
publication example as well as standalone guest checks.
