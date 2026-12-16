# Firecracker for Marie Sandbox

Scheduled agents run the workload selected from the installed sandbox release. Firecracker starts a VM, carries the invocation to the guest and returns its result. The workload opens its own model connection. The self-hosted image has loopback networking. The canary bundles a synthetic model server inside the VM. [Marie Sandbox deployment](../marie_sandbox/README.md)

Use the `default` workload for text and conversations. The `invoice` workload adds PDF input and durable human review on the same worker. [Invoice review and resume](durable-suspension.md)

## Operate the supervisor

Use the [host configuration](../../infrastructure/firecracker/README.md) for the runtime and state directories. Provision Linux KVM, a cgroup-v2 subtree with cpu, memory and pids enabled, a root-owned private state directory and a protected Unix socket directory accessible to the worker group. Reserve a distinct non-root UID/GID per VM slot. See the [Firecracker jailer](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/jailer.md) and [production host setup](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/prod-host-setup.md).

Configure the service manager with the following settings.

| Variable | Value |
| --- | --- |
| `MARIE_FIRECRACKER_SUPERVISOR` | `/run/marie/sandbox.sock` |
| `MARIE_FIRECRACKER_PROFILE_DIR` | Absolute path to the signed assets |
| `MARIE_FIRECRACKER_PROFILE` | Optional pin for the signed release manifest. |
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

## Build a scheduled sandbox guest

Use a dedicated node supervisor and a separate persistent inventory for scheduled guests. Build the application or mixed linux/amd64 target in [Marie Sandbox](../marie_sandbox/README.md) and use the backend Python environment. Pass an approved local Docker tag or a pinned registry reference. The builder resolves a local tag once before export.

```bash
deploy/firecracker/build-image.sh /tmp/marie-sandbox-assets --sandbox marie-sandbox:amd64 signed-application-guest
```

For mixed images, provide the grant signer's base64 raw Ed25519 **public** key
in `MARIE_SANDBOX_PLUGIN_VERIFY_KEY` at build time. The private key stays on the
authorized worker. The resulting guest has no external network interface. It
can run local workloads and guest-local plugins. Production profiles requiring
remote model access remain disabled until a scoped egress broker is available.

Sign the generated `profile.json` and install the guest assets and detached signature on the supervisor as above. It derives the manifest identity from the trusted directory and verifies the signature and each asset. An existing explicit pin must still match. Deploy `/tmp/marie-sandbox-assets/releases/signed-application-guest.json` read-only at `/etc/marie/sandbox/releases/signed-application-guest.json` on each worker. Select `release: signed-application-guest` in the [Deployment](../marie_sandbox/worker-deployment.yml). Keep the release file under deployment control.

Set the service's
`MARIE_FIRECRACKER_SUPERVISOR` to `/run/marie/sandbox.sock` and provision
matching `MARIE_FIRECRACKER_NODE` on the worker, supervisor, and node recovery
service. Grant the supervisor access to revalidate the scheduler's existing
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
the signed profile and asset hashes and checks the scheduler claim before launch.
Keep the jailed supervisor for production and shared hosts.

Build and sign the image as above with the profile name `local-repository-agent`.
Use a private directory owned by the non-root worker account with mode `0700`.
Install the signed image under its `assets/` subdirectory. Set these variables on
the worker process only.

| Setting | Value |
| --- | --- |
| `MARIE_LOCAL_FIRECRACKER_DIR` | Absolute path to the private directory |
| `MARIE_SANDBOX_RELEASE_DIR` | Absolute path to its `assets/releases` directory |
| `MARIE_LOCAL_FIRECRACKER_VERIFY` | Base64 raw Ed25519 public key used to verify the profile |
| `MARIE_FIRECRACKER_NODE` | Stable node identity |
| `MARIE_LOCAL_MODEL_PORT` | Host loopback port of an OpenAI-compatible server |
| `MARIE_LOCAL_MODEL_ID` | Model the local server serves |
| `MARIE_LOCAL_MODEL_ALIAS` | Optional exact saved model ID mapping to the same model |

In the [AgentExecutor deployment](../marie_sandbox/repository-agent-deployment.yml)
set `uses.with.sandbox.release` to `local-repository-agent`. Keep only the
`repository-agent` workload. When several workers share an executor
name, jobs requiring a scheduler claim go only to claim-capable workers. The
gateway rejects contradictory registrations for one address and ordinary jobs
in mixed pools.

The worker hosts a private supervisor at `control.sock`. The guest relays bounded
non-streaming requests over its authenticated VM channel. Only the configured
model on the host loopback chat completions endpoint is reachable. Generated code
cannot select the host, port, or credentials. The worker keeps the package model
ID intact when a local alias is used.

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
exercise an unsigned local build. The node service always verifies the signed
profile before admission.

For the integrated claim test, also set `MARIE_SANDBOX_TEST_PG_PORT` and
`MARIE_SUSPENSION_HA_ETCD_PORT` to disposable local instances. Run
`.venv/bin/python -m pytest -q tests/integration/agent/firecracker/test_claimed_sandbox.py`.
This test signs the release with a temporary test key, creates four or eight
loopback workers and verifies one claim, one result and one confirmed disposal.
Its scheduler callbacks and route membership are test fixtures. Qualify the
deployed Flow and Gateway failover separately before enabling admission.
