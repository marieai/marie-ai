# Firecracker invoice guest

The invoice profile runs the standalone Marie agent wheel and the native Strands OpenAI provider inside an x86_64 microVM. The guest has one vCPU, 512 MiB RAM, a read-only SquashFS root, 16 MiB of private work space, and a read-only invoice drive on durable attempts. The guest uses virtio-vsock for all model and tool traffic. The executor owns model credentials and publication authority.

The [invoice workflow guide](invoice-workflow.md) covers database setup, authenticated decisions, the worker, and the scheduled end-to-end test.

## Build and exercise the guest

Use a Linux x86_64 builder with Docker, uv, curl, tar, unzip, sha256sum, and squashfs-tools. The build pulls a digest-pinned Python runtime, verifies the Firecracker release and kernel, exports the package's hashed OpenAI dependencies, and builds both local Marie wheels. The guest imports the wheels without a server source checkout. The build writes to a new private directory.

```bash
deploy/firecracker/build-image.sh /tmp/marie-invoice-assets
cd Dockerfiles/aimock/programmatic
npm ci
cd ../../..
MARIE_FIRECRACKER_ASSETS=/tmp/marie-invoice-assets python -m pytest -q tests/integration/agent/firecracker
```

Run the tests with the server's Python environment, its test dependencies and readable/writable `/dev/kvm`. The KVM test starts a loopback AIMock server, boots separate origin and continuation VMs, and checks the next native model request after approval and denial. It also verifies deadline enforcement. The direct `FirecrackerRunner` is the local synthetic test launcher.

The guest image uses Python 3.12.13, Strands 1.69.0, pypdf 7.2.0, Firecracker/jailer 1.18.0, and Firecracker's CI Linux 6.1.188 kernel. Retain the build's `SHA256SUMS` together with the source revision, standalone package lock and builder tool versions. Two clean builds should produce the same digest before signing a release.

## Operate the node supervisor

Install the service and image assets in root-owned directories. Prepare the node using the upstream jailer and production host guidance. Provision a delegated cgroup-v2 subtree with the cpu, memory and pids controllers enabled, a private state directory, and a protected socket directory accessible to the worker group. Reserve a distinct UID and GID per VM slot, starting at the supplied bases. [Firecracker jailer](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/jailer.md) · [Production host setup](https://github.com/firecracker-microvm/firecracker/blob/v1.18.0/docs/prod-host-setup.md)

Supply a signed deployment profile and pinned Ed25519 verification key. The worker and supervisor use the same profile digest. Configure the service with `MARIE_INVOICE_PROFILE_DIR`, `MARIE_INVOICE_PROFILE`, `MARIE_INVOICE_PROFILE_PUBLIC_KEY`, `MARIE_INVOICE_SUPERVISOR`, `MARIE_INVOICE_NODE`, and `MARIE_INVOICE_DSN`. Set `MARIE_INVOICE_SCHEMA` and `MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS` to match the worker deployment. The service reads `profile.json` and its base64 `profile.sig`. The manifest binds model, endpoint, SDK version and the SHA-256 of each binary, kernel and rootfs. The supervisor installs verified bytes into its private digest-addressed profile directory before launching any jail.

```bash
python -m deploy.firecracker.service \
  --state /var/lib/marie-invoice \
  --worker-uid 1001 --worker-gid 1001 \
  --base-uid 30000 --base-gid 30000 \
  --capacity 2 --cgroup-parent marie-invoice
```

The supervisor authenticates the worker's Unix peer UID, validates the current scheduler claim, and takes the input drive by file descriptor. It copies the signed assets into a new jail, applies resource limits and passes only the connected data descriptor back. The guest loopback HTTP adapter forwards OpenAI chat completions directly over that descriptor. The executor closes the lease and waits for positive teardown confirmation. An independent watchdog owns the actual VMM child, enforces the hard deadline and reaps the child if the supervisor disappears.

Keep the inventory directory on persistent node storage. Each record deduplicates its job and attempt across process restarts. On startup the service waits for predecessor watchdogs and reaps unfinished allocations before accepting work. A cleanup query can seal a never-launched attempt when the scheduler's cleanup outbox authorizes that exact job, attempt and node. Unconfirmed cleanup leaves capacity quarantined. Retain deduplication records for the full scheduler replay window. A jailer launch on a provisioned node, a two-host failover, and the overnight soak are deployment qualification gates.
