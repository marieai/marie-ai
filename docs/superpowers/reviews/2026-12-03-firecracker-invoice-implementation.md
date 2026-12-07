# Firecracker invoice pilot implementation review

## Resume here · 2026-12-05

Reopen the existing worktree at `/home/greg/dev/marie/marie-ai-strands-agent` on branch `design/strands-agent-migration`. At handoff, HEAD was `524b970e`. The implementation, tests and this record are local working-tree changes, including untracked files.

The latest local qualification finished with **14 passed and one warning in 100.37 seconds**. Both direct and jailed approval and denial cases ran. Five jailed attempts confirmed teardown. The Claude CLI findings and fixes are recorded below. To reproduce that run, prepare the guest assets, disposable PostgreSQL and nested KVM kernel as described in the [local qualification guide](../../../deploy/firecracker/invoice-workflow.md#qualify-the-deployment), then run:

```bash
python -m pytest -q -rA --confcutdir=tests/integration/agent \
  tests/integration/agent/test_invoice_dag_kvm.py \
  tests/integration/agent/firecracker/test_supervisor.py
```

**Next step:** Obtain the two approved physical staging worker identities and the organization’s OIDC issuer and reviewer audience. Follow the overnight approval and denial procedure and record the origin and continuation hosts, elapsed wait, teardown acknowledgements, receipt counts and downstream consumption. [Two-host staging procedure](../../../deploy/firecracker/invoice-workflow.md#two-host-staging-run)

## Implementation scope

The opt-in invoice planner creates two ordinary scheduler job rows, a DAG row and the dependency between them. A dedicated scheduler process polls the invoice queue and dispatches through registered `AgentExecutor` endpoints. PostgreSQL owns suspension, continuation, cancellation and dependent completion. This bypasses the legacy worker callback that treats every successful RPC as terminal. Existing `agent_tool_review` submissions continue to use their configured in-process reviewer. Admission to the new profile uses the trusted, tenant-scoped operator CLI. The guest imports the standalone Marie agent wheel.

## Independent reviews

Two separate read-only Claude CLI runs reviewed the implementation. The first covered scheduler transactions, isolation, recovery and proxy behavior. The second concentrated on the revised worker and checkpoint paths. The implementation was changing during the first pass. Each finding below was checked against the code.

| Finding | Resolution |
| --- | --- |
| Refusal before launch could quarantine a healthy node forever. A supervisor crash during jailer privilege drop could orphan a VM. | The cleanup outbox authorizes the supervisor to seal an unlaunched attempt. A separate watchdog owns the jailer child, enforces the deadline, and observes supervisor disappearance. Dedicated tests cover the launch/seal race, parent death and teardown acknowledgements. |
| The ownership heartbeat took write locks on shared grant and job rows. | Current-claim verification uses a read-only PostgreSQL snapshot. Admission and publication still serialize mutations. The supervisor handles transient verification failures within a bounded grace and observes the hard deadline. |
| Key rotation could strand approved reviews and an earlier checkpoint could be restored under the wrong review identity. | Encrypt with a key identifier and bind tenant, job, generation, input and signed profile to the ciphertext. Candidate discovery and claim filter on retained keys and compatible images. Resume checks the digest, native interrupt ID, tool-use ID and note against the stored review. |
| Malformed guest requests and provider failures followed the same retry path. The short provider timeout could prematurely fail a valid segment. | The host supplies a fixed tool schema, validates text-only messages and tool calls, bounds provider response size and classifies malformed provider responses as infrastructure errors. The segment bounds the model call. Database policy conflicts use the terminal policy path while the attempt is authoritative. |
| Worker clock skew could spend the compute budget before the guest booted. | PostgreSQL calculates remaining lease time and the worker counts down using its monotonic clock. Publication rechecks authority and database time. |
| Claude proposed reporting a published note as successful whenever its receipt exists, even if the agent later fails. | Retained the reviewed business contract. An authorized replacement can recover the receipt after a transport failure. A policy failure or exhausted replacement budget fails the agent job, preserves its receipt for authorized audit and blocks its dependent. |

## What ran

The real-VM acceptance fixture uses an x86_64 KVM host, Firecracker, the native Strands OpenAI provider, AIMock, PostgreSQL, versioned MinIO and the authenticated reviewer ASGI route. It starts new worker objects and VMs for origin and continuation, passes the attempt connection over a Unix socket and confirms teardown. The tests vary the PDF totals. Approval is delivered with a signed reviewer JWT. A forced connection loss after PostgreSQL commits the note requires a replacement worker to replay the same receipt. Denial results in zero publications. Both dependent jobs reach durable completion. [End-to-end test](../../../tests/integration/agent/test_invoice_dag_kvm.py)

Separate tests exercise receipt/cancellation races with concurrent database transactions, archived workflow retention, role revocation, recovery limits, key rotation, signed asset verification, and supervisor failure. Two independent builds of the final guest assets produced matching checksums. The guest rootfs SHA-256 was `57555081a002c5f1b4ee40999c01945bb15778e80125d0b79f12554a428fbe5a`.

The final combined run of the KVM, DAG, repository, reviewer, gateway, and lease tests finished with **113 passed and 7 expected failures** in 76 seconds. The seven expected failures exercise existing legacy dispatch-confirmation contracts. A separate legacy repository assertion expects the schema installer to include the cron refresh job. It also fails on the unmodified base commit `524b970e91f4`, where cron initialization runs separately. All 17 queue-isolation regression cases passed against PostgreSQL with pg_cron enabled.

## Deployment qualification

On one AMD x86_64 host, the direct and jailed approval and denial cases, input garbage collection, and nine supervisor regressions passed together (14 tests). The jailed cases booted five disposable Linux workers running kernel `6.8.0-138-generic`. Each launched the production Firecracker jailer against a synthetic invoice. The live VMM ran in its assigned chroot and separate mount namespace as UID/GID 30000, with zero effective capabilities, `NoNewPrivs=1`, seccomp filter mode 2, a one-CPU quota, 768 MiB memory limit and 24-task limit. All five attempts confirmed jail and cgroup removal. Both DAGs completed with one downstream consumption. The approved job recovered one receipt after the injected lost acknowledgement. The denied job produced zero receipts. [Jailed DAG cases](../../../tests/integration/agent/test_invoice_dag_kvm.py) · [Live assertions](../../../tests/integration/agent/firecracker/jailed_worker.py)

Two additional read-only Claude CLI reviews covered the nested worker and the evidence used to qualify it. Changes from those reviews give each launcher a separate pytest ID, build the worker disk from the checkout for each run, retain worker consoles, bound boot and release waits, and keep release responsive if the data channel stalls. The supervisor client now allows the watchdog, inventory lock and cgroup drain to finish before timing out on the cleanup acknowledgement.

The local fixture uses a single-slot supervisor and test reviewer signing key. The database, reviewer route and supervisor control socket run on the physical host. The dedicated supervisor service, signed-profile deployment, cross-host restoration, overnight wait spanning service restarts, organization OIDC and entitlement synchronization still need qualification together on the target machines. Throughput and cost objectives also remain open. [Two-host staging procedure](../../../deploy/firecracker/invoice-workflow.md#two-host-staging-run)
